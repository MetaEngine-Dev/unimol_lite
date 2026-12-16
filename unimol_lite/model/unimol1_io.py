"""Load and convert official Uni-Mol1 checkpoints without Uni-Core."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch

from .config import UniMolConfig

logger = logging.getLogger(__name__)


def _strip_common_prefixes(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    prefixes = ("module.", "_orig_mod.", "model.")
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if state and all(k.startswith(prefix) for k in state):
                state = {k[len(prefix) :]: v for k, v in state.items()}
                changed = True
    return state


def infer_unimol_config(
    state: Mapping[str, torch.Tensor], **overrides: Any
) -> UniMolConfig:
    """Infer a :class:`UniMolConfig` from an official Uni-Mol1 state dict."""
    if "embed_tokens.weight" not in state:
        raise ValueError("not a Uni-Mol1 state dict: missing embed_tokens.weight")
    embed_dim = int(state["embed_tokens.weight"].shape[1])
    layer_ids = []
    for key in state:
        match = re.match(r"encoder\.layers\.(\d+)\.", key)
        if match:
            layer_ids.append(int(match.group(1)))
    if not layer_ids:
        raise ValueError("not a Uni-Mol1 state dict: no encoder.layers found")
    layers = max(layer_ids) + 1
    ffn_dim = int(state["encoder.layers.0.fc1.weight"].shape[0])
    # gbf_proj is NonLinearHead(128, encoder_attention_heads); linear2 maps
    # 128 -> attention_heads.
    heads = int(state["gbf_proj.linear2.weight"].shape[0])
    cfg = UniMolConfig(
        encoder_layers=layers,
        encoder_embed_dim=embed_dim,
        encoder_ffn_embed_dim=ffn_dim,
        encoder_attention_heads=heads,
        masked_token_loss=1.0 if "lm_head.weight" in state else -1.0,
        masked_coord_loss=1.0 if "pair2coord_proj.linear1.weight" in state else -1.0,
        masked_dist_loss=1.0 if "dist_head.dense.weight" in state else -1.0,
        mode="infer",
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def load_official_unimol1(
    path: str,
    *,
    strict: bool = True,
    map_location: Any = "cpu",
    config_overrides: Optional[Mapping[str, Any]] = None,
):
    from .model import UniMolModel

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
    config = infer_unimol_config(state)
    if config_overrides:
        for key, value in config_overrides.items():
            setattr(config, key, value)
    model = UniMolModel(config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if strict and (missing or unexpected):
        raise ValueError(
            "official Uni-Mol1 checkpoint does not match UniMolModel strictly: "
            f"missing={missing[:10]} (n={len(missing)}), "
            f"unexpected={unexpected[:10]} (n={len(unexpected)})"
        )
    if missing:
        logger.warning("missing keys when loading Uni-Mol1 checkpoint: %s", missing[:10])
    if unexpected:
        logger.warning("unexpected keys when loading Uni-Mol1 checkpoint: %s", unexpected[:10])
    return model


def convert_official_unimol1_checkpoint(
    source_path: str,
    output_dir: str,
    *,
    strict: bool = True,
    overwrite: bool = False,
    config_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Convert an official Uni-Mol1 checkpoint into a saved HF-style directory."""
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    model = load_official_unimol1(
        source_path, strict=strict, config_overrides=config_overrides
    )
    model.save_pretrained(str(out))
    meta = {
        "source_path": str(source_path),
        "source_size_bytes": Path(source_path).stat().st_size,
        "model_type": "unimol",
        "state_tensors": len(model.state_dict()),
        "config": model.configs.to_dict(),
        "note": "Pure-PyTorch conversion of official Uni-Mol1 checkpoint; parameter names/shapes preserved.",
    }
    (out / "conversion_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


__all__ = [
    "infer_unimol_config",
    "load_official_unimol1",
    "convert_official_unimol1_checkpoint",
]
