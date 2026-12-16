"""PyTorch Lightning fine-tuning utilities for Uni-Mol2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch.utils.data import Dataset

from ..data.collate_unimol2 import unimol2_collate_fn
from ..model.unimol2 import UniMol2Model
from ..model.unimol2_config import UniMol2Config


class UniMol2FinetuneDataset(Dataset):
    """Small adapter dataset for pre-featurized Uni-Mol2 items + targets.

    Items are dicts produced by :func:`unimol_lite.data.smiles2unimol2item`.
    Targets can be class indices (classification) or scalar/vector labels
    (regression). Use :meth:`collater` as the DataLoader ``collate_fn``.
    """

    def __init__(self, items: Sequence[Dict[str, torch.Tensor]], targets: Sequence[Any]):
        if len(items) != len(targets):
            raise ValueError("items and targets must have the same length")
        if not items:
            raise ValueError("at least one item is required")
        self.items = list(items)
        self.targets = list(targets)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        target = self.targets[index]
        if isinstance(target, torch.Tensor):
            target_t = target.detach().clone()
        else:
            target_t = torch.as_tensor(target)
        return {"item": self.items[index], "target": target_t}

    @staticmethod
    def collater(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        model_inputs = unimol2_collate_fn([row["item"] for row in batch])
        targets = torch.stack([torch.as_tensor(row["target"]) for row in batch])
        return {"batched_data": model_inputs, "target": targets}


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(v, device) for v in value)
    return value


def load_unimol2_backbone(
    pretrained_checkpoint: Optional[str] = None,
    model_config: Optional[Any] = None,
) -> UniMol2Model:
    """Build a Uni-Mol2 backbone from a config and/or pretrained checkpoint.

    ``pretrained_checkpoint`` may be an official ``checkpoint.pt`` file or a
    converted HF-style directory (``config.json`` + weights).
    """
    if pretrained_checkpoint:
        path = Path(pretrained_checkpoint)
        if path.is_dir():
            model = UniMol2Model.from_pretrained(str(path))
        else:
            model = UniMol2Model.from_official_checkpoint(str(path), strict=True)
    elif model_config is None:
        model = UniMol2Model(UniMol2Config())
    elif isinstance(model_config, UniMol2Config):
        model = UniMol2Model(model_config)
    elif isinstance(model_config, dict):
        model = UniMol2Model(UniMol2Config(**model_config))
    else:
        raise ValueError(
            f"model_config must be UniMol2Config or dict, got {type(model_config).__name__}"
        )
    return model


class UniMol2FinetuneModule(LightningModule):
    """Lightning module for Uni-Mol2 classification / regression fine-tuning.

    Args:
        model_config: config dict or :class:`UniMol2Config` (used when no
            pretrained checkpoint is provided).
        pretrained_checkpoint: optional official checkpoint or converted
            directory; weights are loaded before registering the task head.
        head_name: name of the registered classification/regression head.
        num_classes: output dimension (classes for classification, outputs for
            regression).
        task: ``"classification"`` or ``"regression"``.
        freeze_backbone: if True, backbone parameters stay frozen and only the
            task head is optimized.
        inner_dim: hidden dimension of the task head (default embed dim).
    """

    def __init__(
        self,
        model_config: Optional[Any] = None,
        *,
        pretrained_checkpoint: Optional[str] = None,
        head_name: str = "classification",
        num_classes: int = 2,
        task: str = "classification",
        inner_dim: Optional[int] = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        adam_betas: tuple[float, float] = (0.9, 0.99),
        adam_eps: float = 1e-6,
        freeze_backbone: bool = False,
        warmup_ratio: float = 0.06,
        total_steps: Optional[int] = None,
    ) -> None:
        super().__init__()
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self.save_hyperparameters(
            ignore=["model_config", "pretrained_checkpoint", "adam_betas"]
        )
        self.task = task
        self.head_name = head_name
        self.num_classes = int(num_classes)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.adam_betas = tuple(adam_betas)
        self.adam_eps = float(adam_eps)
        self.warmup_ratio = float(warmup_ratio)
        self.total_steps = total_steps
        self.freeze_backbone = bool(freeze_backbone)

        self.model = load_unimol2_backbone(pretrained_checkpoint, model_config)
        # Fine-tuning runs in train-mode forward contract (returns logits head).
        self.model.configs.mode = "train"
        if hasattr(self.model, "config"):
            self.model.config.mode = "train"
        self.model.register_classification_head(
            self.head_name,
            num_classes=self.num_classes,
            inner_dim=inner_dim,
        )
        if freeze_backbone:
            for name, param in self.model.backbone_parameters():
                param.requires_grad = False

    def forward(self, batched_data: Dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.model(
            batched_data=batched_data,
            features_only=True,
            classification_head_name=self.head_name,
        )
        # mode="train" returns (logits, encoder_distance, encoder_coord)
        logits = out[0] if isinstance(out, tuple) else out
        return logits

    @staticmethod
    def _unpack_batch(batch: Dict[str, Any]):
        if "batched_data" in batch:
            inputs = batch["batched_data"]
        else:
            item_keys = {
                "src_token",
                "src_pos",
                "atom_feat",
                "atom_mask",
                "edge_feat",
                "shortest_path",
                "degree",
                "pair_type",
                "attn_bias",
            }
            inputs = {k: v for k, v in batch.items() if k in item_keys}
        for key in ("target", "targets", "finetune_target", "labels"):
            if key in batch:
                return inputs, batch[key]
        raise KeyError(
            "batch must contain a target tensor under one of "
            "'target'/'targets'/'finetune_target'/'labels'"
        )

    def _loss_and_metrics(self, batch: Dict[str, Any]):
        inputs, targets = self._unpack_batch(batch)
        device = self.device
        inputs = _move_to_device(inputs, device)
        targets = _move_to_device(targets, device)
        logits = self(inputs)
        if self.task == "classification":
            target = targets.long().view(-1)
            loss = F.cross_entropy(logits.float(), target, reduction="mean")
            pred = logits.argmax(dim=-1)
            acc = (pred == target).float().mean()
            return loss, {"acc": acc.detach()}
        target = targets.float().view_as(logits)
        loss = F.smooth_l1_loss(logits.float(), target, beta=1.0, reduction="mean")
        mae = (logits.float() - target).abs().mean()
        return loss, {"mae": mae.detach()}

    def training_step(self, batch: Dict[str, Any], batch_idx: int):
        loss, metrics = self._loss_and_metrics(batch)
        batch_size = self._batch_size(batch)
        self.log(
            "train_loss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        for key, value in metrics.items():
            self.log(
                f"train_{key}",
                value,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
        return loss

    def validation_step(self, batch: Dict[str, Any], batch_idx: int):
        loss, metrics = self._loss_and_metrics(batch)
        batch_size = self._batch_size(batch)
        self.log(
            "val_loss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        for key, value in metrics.items():
            self.log(
                f"val_{key}",
                value,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
        return loss

    @staticmethod
    def _batch_size(batch: Dict[str, Any]) -> int:
        inputs = batch.get("batched_data", batch)
        for value in inputs.values():
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                return int(value.size(0))
        for key in ("target", "targets", "finetune_target", "labels"):
            if key in batch and isinstance(batch[key], torch.Tensor):
                return int(batch[key].size(0))
        return 1

    def predict_step(self, batch: Dict[str, Any], batch_idx: int = 0) -> torch.Tensor:
        inputs, _ = self._unpack_batch(batch)
        inputs = _move_to_device(inputs, self.device)
        return self(inputs)

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        if not params:
            params = list(self.parameters())
        optimizer = torch.optim.AdamW(
            params,
            lr=self.learning_rate,
            betas=self.adam_betas,
            eps=self.adam_eps,
            weight_decay=self.weight_decay,
        )
        total_steps = self.total_steps
        if total_steps is None:
            try:
                total_steps = int(self.trainer.estimated_stepping_batches)
            except Exception:
                total_steps = 1
        total_steps = max(int(total_steps), 1)
        warmup_steps = max(int(total_steps * self.warmup_ratio), 1)

        def schedule(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(
                max(total_steps - warmup_steps, 1)
            )
            return max(0.0, 1.0 - progress)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


__all__ = [
    "UniMol2FinetuneDataset",
    "UniMol2FinetuneModule",
    "load_unimol2_backbone",
]
