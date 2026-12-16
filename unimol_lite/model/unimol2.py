"""Pure-PyTorch Uni-Mol2 model with official checkpoint compatibility.

The official implementation (``reference/Uni-Mol/unimol2/unimol2/models/unimol2.py``)
depends on Uni-Core. This module preserves the same module/parameter names and
forward semantics while using standard PyTorch and the lightweight layers under
``unimol_lite.model.unimol2_layers``.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import PreTrainedModel

from .layers.utils import LayerNorm, get_activation_fn
from .unimol2_config import UniMol2Config
from .unimol2_layers import (
    AtomFeature,
    EdgeFeature,
    MovementPredictionHead,
    SE3InvariantKernel,
    TransformerEncoderWithPair,
    init_bert_params,
)

logger = logging.getLogger(__name__)


class MaskLMHead(nn.Module):
    """Masked-atom prediction head (same parameter names/order as official)."""

    def __init__(self, embed_dim: int, output_dim: int, activation_fn: str, weight=None):
        super().__init__()
        self.dense = nn.Linear(embed_dim, embed_dim)
        self.activation_fn = get_activation_fn(activation_fn)
        self.layer_norm = LayerNorm(embed_dim)
        if weight is None:
            weight = nn.Linear(embed_dim, output_dim, bias=False).weight
        self.weight = weight
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, features: torch.Tensor, masked_tokens=None, **kwargs):
        if masked_tokens is not None:
            features = features[masked_tokens, :]
        x = self.layer_norm(features)
        x = self.dense(x)
        x = self.activation_fn(x)
        return F.linear(x, self.weight) + self.bias


class ClassificationHead(nn.Module):
    """Sentence-level classification/regression head (virtual node pooling)."""

    def __init__(
        self,
        input_dim: int,
        inner_dim: int,
        num_classes: int,
        activation_fn: str,
        pooler_dropout: float,
    ):
        super().__init__()
        self.dense = nn.Linear(input_dim, inner_dim)
        self.activation_fn = get_activation_fn(activation_fn)
        self.dropout = nn.Dropout(p=pooler_dropout)
        self.out_proj = nn.Linear(inner_dim, num_classes)

    def forward(self, features: torch.Tensor, **kwargs):
        x = features[:, 0, :]  # virtual graph token
        x = self.dropout(x)
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.dropout(x)
        return self.out_proj(x)


class UniMol2Model(PreTrainedModel):
    """Lightweight pure-PyTorch Uni-Mol2 model.

    The forward contract matches the official ``UniMol2Model``:
    ``model(batched_data)`` where ``batched_data`` contains the Uni-Mol2 keys
    (``src_token``, ``src_pos``, ``atom_feat``, ``atom_mask``, ``edge_feat``,
    ``shortest_path``, ``degree``, ``pair_type``, ``attn_bias``).

    In ``mode="infer"`` the return is ``(encoder_rep, pair_rep)``; in
    ``mode="train"`` it returns ``(logits, encoder_distance, encoder_coord)``.
    """

    config_class = UniMol2Config

    def __init__(self, configs: UniMol2Config):
        super().__init__(configs)
        self.configs = configs
        self.token_num = 128
        self.padding_idx = 0
        self.mask_idx = 127

        self.embed_tokens = nn.Embedding(
            self.token_num, configs.encoder_embed_dim, self.padding_idx
        )
        self.atom_feature = AtomFeature(
            num_atom=512,
            num_degree=128,
            hidden_dim=configs.encoder_embed_dim,
        )
        self.edge_feature = EdgeFeature(
            pair_dim=configs.pair_embed_dim,
            num_edge=64,
            num_spatial=512,
        )
        self._num_updates = None
        self.encoder = TransformerEncoderWithPair(
            num_encoder_layers=configs.encoder_layers,
            embedding_dim=configs.encoder_embed_dim,
            pair_dim=configs.pair_embed_dim,
            pair_hidden_dim=configs.pair_hidden_dim,
            ffn_embedding_dim=configs.encoder_ffn_embed_dim,
            num_attention_heads=configs.encoder_attention_heads,
            dropout=configs.dropout,
            attention_dropout=configs.attention_dropout,
            activation_dropout=configs.activation_dropout,
            activation_fn=configs.activation_fn,
            droppath_prob=configs.droppath_prob,
            pair_dropout=configs.pair_dropout,
        )
        if configs.masked_token_loss > 0:
            self.lm_head = MaskLMHead(
                embed_dim=configs.encoder_embed_dim,
                output_dim=self.token_num,
                activation_fn=configs.activation_fn,
                weight=None,
            )

        K = 128
        self.se3_invariant_kernel = SE3InvariantKernel(
            pair_dim=configs.pair_embed_dim,
            num_pair=512,
            num_kernel=K,
            std_width=configs.gaussian_std_width,
            start=configs.gaussian_mean_start,
            stop=configs.gaussian_mean_stop,
        )
        self.movement_pred_head = MovementPredictionHead(
            configs.encoder_embed_dim,
            configs.pair_embed_dim,
            configs.encoder_attention_heads,
        )
        self.classification_heads = nn.ModuleDict()
        self._unimol_dtype = torch.float32
        if self.embed_tokens.weight.device.type != "meta":
            self.apply(init_bert_params)

    def _init_weights(self, module):
        init_bert_params(module)

    def half(self):
        super().half()
        self.se3_invariant_kernel = self.se3_invariant_kernel.float()
        self.atom_feature = self.atom_feature.float()
        self.edge_feature = self.edge_feature.float()
        self._unimol_dtype = torch.float16
        return self

    def bfloat16(self):
        super().bfloat16()
        self.se3_invariant_kernel = self.se3_invariant_kernel.float()
        self.atom_feature = self.atom_feature.float()
        self.edge_feature = self.edge_feature.float()
        self._unimol_dtype = torch.bfloat16
        return self

    def float(self):
        super().float()
        self._unimol_dtype = torch.float32
        return self

    def forward(
        self,
        batched_data: Mapping[str, torch.Tensor],
        encoder_masked_tokens: Optional[torch.Tensor] = None,
        classification_head_name: Optional[str] = None,
        features_only: bool = False,
        **kwargs: Any,
    ):
        src_token = batched_data["src_token"]
        data_x = batched_data["atom_feat"]
        atom_mask = batched_data["atom_mask"]
        pair_type = batched_data["pair_type"]
        pos = batched_data["src_pos"]

        n_mol, _ = data_x.shape[:2]
        token_feat = self.embed_tokens(src_token)
        x = self.atom_feature(batched_data, token_feat)
        dtype = self._unimol_dtype
        x = x.type(dtype)

        attn_mask = batched_data["attn_bias"].clone()
        attn_bias = torch.zeros_like(attn_mask)
        attn_mask = attn_mask.unsqueeze(1).repeat(
            1, self.configs.encoder_attention_heads, 1, 1
        )
        attn_bias = attn_bias.unsqueeze(-1).repeat(
            1, 1, 1, self.configs.pair_embed_dim
        )
        attn_bias = self.edge_feature(batched_data, attn_bias)
        attn_mask = attn_mask.type(self._unimol_dtype)

        atom_mask_cls = torch.cat(
            [
                torch.ones(n_mol, 1, device=atom_mask.device, dtype=atom_mask.dtype),
                atom_mask,
            ],
            dim=1,
        ).type(self._unimol_dtype)
        pair_mask = atom_mask_cls.unsqueeze(-1) * atom_mask_cls.unsqueeze(-2)

        def one_block(x, pos, return_x=False):
            delta_pos = pos.unsqueeze(1) - pos.unsqueeze(2)
            dist = delta_pos.norm(dim=-1)
            attn_bias_3d = self.se3_invariant_kernel(dist.detach(), pair_type)
            new_attn_bias = attn_bias.clone()
            new_attn_bias[:, 1:, 1:, :] = new_attn_bias[:, 1:, 1:, :] + attn_bias_3d
            new_attn_bias = new_attn_bias.type(dtype)
            x, pair = self.encoder(
                x,
                new_attn_bias,
                atom_mask=atom_mask_cls,
                pair_mask=pair_mask,
                attn_mask=attn_mask,
            )
            node_output = self.movement_pred_head(
                x[:, 1:, :],
                pair[:, 1:, 1:, :],
                attn_mask[:, :, 1:, 1:],
                delta_pos.detach(),
            )
            if return_x:
                return x, pair, pos + node_output
            return pos + node_output

        x, pair, pos = one_block(x, pos, return_x=True)
        encoder_distance = None
        encoder_coord = None
        logits = None

        if not features_only:
            if self.configs.masked_token_loss > 0:
                logits = self.lm_head(x[:, 1:, :], encoder_masked_tokens)
            if self.configs.masked_coord_loss > 0:
                encoder_coord = pos
            if self.configs.masked_dist_loss > 0:
                encoder_distance = (
                    pos.unsqueeze(1) - pos.unsqueeze(2)
                ).norm(dim=-1)

        if classification_head_name is not None:
            logits = self.classification_heads[classification_head_name](x)

        if self.configs.mode == "infer":
            return x, pair
        return logits, encoder_distance, encoder_coord

    def register_classification_head(
        self,
        name: str,
        num_classes: Optional[int] = None,
        inner_dim: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        if name in self.classification_heads:
            prev = self.classification_heads[name]
            prev_num_classes = prev.out_proj.out_features
            prev_inner_dim = prev.dense.out_features
            if num_classes != prev_num_classes or inner_dim != prev_inner_dim:
                logger.warning(
                    're-registering head "%s" with num_classes %s (prev: %s) '
                    "and inner_dim %s (prev: %s)",
                    name,
                    num_classes,
                    prev_num_classes,
                    inner_dim,
                    prev_inner_dim,
                )
        self.classification_heads[name] = ClassificationHead(
            input_dim=self.configs.encoder_embed_dim,
            inner_dim=inner_dim or self.configs.encoder_embed_dim,
            num_classes=num_classes,
            activation_fn=self.configs.pooler_activation_fn,
            pooler_dropout=self.configs.pooler_dropout,
        )

    def set_num_updates(self, num_updates: int) -> None:
        self._num_updates = num_updates

    def get_num_updates(self):
        return self._num_updates

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    def unfreeze(self) -> None:
        for param in self.parameters():
            param.requires_grad = True
        self.train()

    def backbone_parameters(self):
        """Parameters of the pretrained backbone (excluding task heads)."""
        head_prefixes = ("classification_heads.",)
        for name, param in self.named_parameters():
            if not name.startswith(head_prefixes):
                yield name, param

    @classmethod
    def from_official_checkpoint(
        cls,
        path: str,
        *,
        strict: bool = True,
        map_location: Any = "cpu",
        config_overrides: Optional[Mapping[str, Any]] = None,
    ) -> "UniMol2Model":
        """Load an official Uni-Mol2 ``checkpoint["model"]`` state dict.

        The architecture is inferred from tensor shapes, so 84M/164M/310M/570M/
        1.1B checkpoints can all be loaded without hard-coding a preset.
        """
        payload = torch.load(str(path), map_location=map_location, weights_only=False)
        if isinstance(payload, Mapping):
            if "model" in payload and isinstance(payload["model"], Mapping):
                state = dict(payload["model"])
            elif "state_dict" in payload and isinstance(payload["state_dict"], Mapping):
                state = dict(payload["state_dict"])
            else:
                state = dict(payload)
        else:
            raise ValueError(f"unsupported checkpoint payload type: {type(payload).__name__}")
        state = _strip_common_prefixes(state)
        config = infer_unimol2_config(state)
        if config_overrides:
            for key, value in config_overrides.items():
                setattr(config, key, value)
        model = cls(config)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if strict and (missing or unexpected):
            raise ValueError(
                "official checkpoint does not match UniMol2Model strictly: "
                f"missing={missing[:10]} (n={len(missing)}), "
                f"unexpected={unexpected[:10]} (n={len(unexpected)})"
            )
        if missing:
            logger.warning("missing keys when loading UniMol2 checkpoint: %s", missing[:10])
        if unexpected:
            logger.warning("unexpected keys when loading UniMol2 checkpoint: %s", unexpected[:10])
        return model


def _strip_common_prefixes(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    prefixes = ("module.", "_orig_mod.")
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if state and all(k.startswith(prefix) for k in state):
                state = {k[len(prefix) :]: v for k, v in state.items()}
                changed = True
    return state


def infer_unimol2_config(state: Mapping[str, torch.Tensor], **overrides: Any) -> UniMol2Config:
    """Infer a :class:`UniMol2Config` from an official Uni-Mol2 state dict."""
    if "embed_tokens.weight" not in state:
        raise ValueError("not a Uni-Mol2 state dict: missing embed_tokens.weight")
    embed_dim = int(state["embed_tokens.weight"].shape[1])
    layer_ids = []
    for key in state:
        match = re.match(r"encoder\.layers\.(\d+)\.", key)
        if match:
            layer_ids.append(int(match.group(1)))
    if not layer_ids:
        raise ValueError("not a Uni-Mol2 state dict: no encoder.layers found")
    layers = max(layer_ids) + 1
    ffn_dim = int(state["encoder.layers.0.ffn.linear_1.weight"].shape[0])
    heads = int(state["encoder.layers.0.self_attn.linear_bias.weight"].shape[0])
    pair_dim = int(state["encoder.pair_layer_norm.weight"].shape[0])
    pair_hidden_dim = int(state["encoder.layers.0.opm.linear_in.weight"].shape[0]) // 2
    cfg = UniMol2Config(
        encoder_layers=layers,
        encoder_embed_dim=embed_dim,
        encoder_ffn_embed_dim=ffn_dim,
        encoder_attention_heads=heads,
        pair_embed_dim=pair_dim,
        pair_hidden_dim=pair_hidden_dim,
        masked_token_loss=1.0 if "lm_head.weight" in state else -1.0,
        masked_coord_loss=1.0 if "pair2coord_proj.linear1.weight" in state else -1.0,
        masked_dist_loss=1.0 if "dist_head.dense.weight" in state else -1.0,
        mode="infer",
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def convert_official_unimol2_checkpoint(
    source_path: str,
    output_dir: str,
    *,
    strict: bool = True,
    overwrite: bool = False,
    config_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Convert an official Uni-Mol2 checkpoint into a saved HF-style directory.

    The converted directory contains ``config.json`` + model weights (via
    ``save_pretrained``) plus ``conversion_meta.json``. Loading it back with
    ``UniMol2Model.from_pretrained(output_dir)`` reproduces the weights exactly.
    """
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    model = UniMol2Model.from_official_checkpoint(
        source_path,
        strict=strict,
        config_overrides=config_overrides,
    )
    model.save_pretrained(str(out))
    meta = {
        "source_path": str(source_path),
        "source_size_bytes": Path(source_path).stat().st_size,
        "model_type": "unimol2",
        "state_tensors": len(model.state_dict()),
        "config": model.configs.to_dict(),
        "note": "Pure-PyTorch conversion; parameter names/shapes preserved.",
    }
    (out / "conversion_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


__all__ = [
    "UniMol2Model",
    "UniMol2Config",
    "MaskLMHead",
    "ClassificationHead",
    "infer_unimol2_config",
    "convert_official_unimol2_checkpoint",
]
