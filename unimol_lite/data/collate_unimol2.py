"""Collation for Uni-Mol2 items (official padding conventions)."""

from __future__ import annotations

from typing import Dict, List

import torch
from torch import Tensor


def _pad_1d(samples: List[Tensor], pad_len: int, pad_value: int = 0) -> Tensor:
    out = torch.full((len(samples), pad_len), pad_value, dtype=samples[0].dtype)
    for i, value in enumerate(samples):
        out[i, : value.shape[0]] = value
    return out


def _pad_1d_feat(
    samples: List[Tensor], pad_len: int, pad_value: int = 0
) -> Tensor:
    feat_size = samples[0].shape[-1]
    out = torch.full(
        (len(samples), pad_len, feat_size), pad_value, dtype=samples[0].dtype
    )
    for i, value in enumerate(samples):
        out[i, : value.shape[0]] = value
    return out


def _pad_2d(
    samples: List[Tensor], pad_len: int, pad_value: int = 0
) -> Tensor:
    out = torch.full(
        (len(samples), pad_len, pad_len), pad_value, dtype=samples[0].dtype
    )
    for i, value in enumerate(samples):
        out[i, : value.shape[0], : value.shape[1]] = value
    return out


def _pad_2d_feat(
    samples: List[Tensor], pad_len: int, pad_value: int = 0
) -> Tensor:
    feat_size = samples[0].shape[-1]
    out = torch.full(
        (len(samples), pad_len, pad_len, feat_size),
        pad_value,
        dtype=samples[0].dtype,
    )
    for i, value in enumerate(samples):
        out[i, : value.shape[0], : value.shape[1]] = value
    return out


def _pad_attn_bias(samples: List[Tensor], pad_len: int) -> Tensor:
    batch_size = len(samples)
    pad_len = pad_len + 1
    out = torch.full(
        (batch_size, pad_len, pad_len), float("-inf"), dtype=samples[0].dtype
    )
    for i, value in enumerate(samples):
        out[i, : value.shape[0], : value.shape[1]] = value
        out[i, value.shape[0] :, : value.shape[1]] = 0
    return out


def unimol2_collate_fn(batch: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
    """Pad a list of Uni-Mol2 items exactly like official collaters."""
    if not batch:
        raise ValueError("cannot collate an empty batch")
    max_atoms = max(int(item["atom_mask"].shape[0]) for item in batch)
    # Official: max_node_num = (max_atoms + 1 + 3) // 4 * 4 - 1
    pad_atoms = (max_atoms + 1 + 3) // 4 * 4 - 1
    return {
        "src_token": _pad_1d(
            [x["src_token"] for x in batch], pad_atoms, pad_value=0
        ),
        "src_pos": _pad_1d_feat(
            [x["src_pos"] for x in batch], pad_atoms, pad_value=0
        ),
        "atom_feat": _pad_1d_feat(
            [x["atom_feat"] for x in batch], pad_atoms, pad_value=0
        ),
        "atom_mask": _pad_1d(
            [x["atom_mask"] for x in batch], pad_atoms, pad_value=0
        ),
        "edge_feat": _pad_2d_feat(
            [x["edge_feat"] for x in batch], pad_atoms, pad_value=0
        ),
        "shortest_path": _pad_2d(
            [x["shortest_path"] for x in batch], pad_atoms, pad_value=0
        ),
        "degree": _pad_1d(
            [x["degree"] for x in batch], pad_atoms, pad_value=0
        ),
        "pair_type": _pad_2d_feat(
            [x["pair_type"] for x in batch], pad_atoms, pad_value=0
        ),
        "attn_bias": _pad_attn_bias(
            [x["attn_bias"] for x in batch], pad_atoms
        ),
    }


__all__ = ["unimol2_collate_fn"]
