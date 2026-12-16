"""Uni-Mol2 adaptation acceptance tests: load, inference, fine-tune, conversion."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

import unimol_lite
from unimol_lite.data import collate_unimol2, smiles2unimol2item
from unimol_lite.model import (
    UniMol2Config,
    UniMol2Model,
    convert_official_unimol2_checkpoint,
    infer_unimol2_config,
)
from unimol_lite.training import UniMol2FinetuneDataset, UniMol2FinetuneModule

TINY_CONFIG = dict(
    encoder_layers=1,
    encoder_embed_dim=32,
    encoder_ffn_embed_dim=32,
    encoder_attention_heads=4,
    pair_embed_dim=8,
    pair_hidden_dim=4,
    dropout=0.0,
    emb_dropout=0.0,
    attention_dropout=0.0,
    mode="infer",
)

UNIMOL2_KEYS = {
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


def _item(smiles: str = "CCO") -> dict:
    return unimol_lite.featurize_unimol2(
        smiles, coord_mode="2d", timeout=10.0
    )


def test_featurize_unimol2_contract():
    item = _item("CCO")
    assert set(item) == UNIMOL2_KEYS
    n = 3
    assert item["src_token"].tolist() == [6, 6, 8]
    assert item["src_pos"].shape == (n, 3)
    assert item["atom_feat"].shape == (n, 8)
    assert item["atom_mask"].tolist() == [1, 1, 1]
    assert item["edge_feat"].shape == (n, n, 3)
    assert item["shortest_path"].shape == (n, n)
    assert item["degree"].shape == (n,)
    assert item["pair_type"].shape == (n, n, 2)
    assert item["attn_bias"].shape == (n + 1, n + 1)
    # centered coordinates
    assert torch.allclose(item["src_pos"].mean(dim=0), torch.zeros(3), atol=1e-6)

    bad, meta = unimol_lite.featurize_unimol2(
        "not-a-smiles", coord_mode="2d", timeout=10.0, return_meta=True
    )
    assert bad is None
    assert meta["status"] == "invalid"


def test_featurize_unimol2_batch_and_collate_shapes():
    items = [_item("CCO"), _item("c1ccccc1")]
    batch = collate_unimol2.unimol2_collate_fn(items)
    # max atoms=6 -> pad_atoms = (6+1+3)//4*4-1 = 7; attn_bias = 8
    assert batch["src_token"].shape == (2, 7)
    assert batch["atom_feat"].shape == (2, 7, 8)
    assert batch["edge_feat"].shape == (2, 7, 7, 3)
    assert batch["attn_bias"].shape == (2, 8, 8)
    assert torch.isinf(batch["attn_bias"][0, 0, 7])
    # padding tokens are masked
    assert batch["atom_mask"][0].tolist() == [1, 1, 1, 0, 0, 0, 0]


def test_tiny_model_inference_and_api():
    model = unimol_lite.load_unimol2_model  # exported
    assert callable(model)
    cfg = UniMol2Config(**TINY_CONFIG)
    m = UniMol2Model(cfg)
    m.eval()
    item = _item("CCO")
    x, pair = unimol_lite.forward_unimol2_features(m, item)
    assert x.shape == (1, 4, 32)
    assert pair.shape == (1, 4, 4, 8)
    assert torch.isfinite(x).all() and torch.isfinite(pair).all()

    # list input uses collate/padding
    items = [_item("CCO"), _item("c1ccccc1")]
    xb, pb = unimol_lite.forward_unimol2_features(m, items)
    assert xb.shape == (2, 8, 32)
    assert pb.shape == (2, 8, 8, 8)

    # train-mode model refuses feature-only inference entry
    m_train = UniMol2Model(UniMol2Config(**{**TINY_CONFIG, "mode": "train"}))
    with pytest.raises(ValueError):
        unimol_lite.forward_unimol2_features(m_train, item)


def test_model_train_mode_head_and_gradients():
    m = UniMol2Model(UniMol2Config(**{**TINY_CONFIG, "mode": "train"}))
    m.register_classification_head("cls", num_classes=3)
    batch = collate_unimol2.unimol2_collate_fn([_item("CCO"), _item("CCN")])
    logits, dist, coord = m(
        batched_data=batch, features_only=True, classification_head_name="cls"
    )
    assert logits.shape == (2, 3)
    assert dist is None and coord is None
    loss = logits.sum()
    loss.backward()
    assert any(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_config_inference_and_conversion_roundtrip(tmp_path: Path):
    cfg = UniMol2Config(**{**TINY_CONFIG, "masked_token_loss": 1.0})
    m = UniMol2Model(cfg)
    official = tmp_path / "tiny_official.pt"
    torch.save({"model": m.state_dict()}, official)
    inferred = infer_unimol2_config(m.state_dict())
    assert inferred.encoder_layers == 1
    assert inferred.encoder_embed_dim == 32
    assert inferred.pair_embed_dim == 8
    assert inferred.pair_hidden_dim == 4
    assert inferred.encoder_attention_heads == 4
    assert inferred.masked_token_loss == 1.0

    converted = tmp_path / "converted"
    meta = convert_official_unimol2_checkpoint(str(official), str(converted))
    assert meta["state_tensors"] == len(m.state_dict())
    assert (converted / "config.json").is_file()
    assert (converted / "conversion_meta.json").is_file()
    loaded = UniMol2Model.from_pretrained(str(converted))
    item = _item("CCO")
    m.eval()
    x1, p1 = unimol_lite.forward_unimol2_features(m, item)
    x2, p2 = unimol_lite.forward_unimol2_features(loaded, item)
    assert torch.allclose(x1, x2) and torch.allclose(p1, p2)


def _make_loader(task: str = "classification"):
    items = [_item(s) for s in ["CCO", "CCN", "c1ccccc1", "CC(=O)O"]]
    targets = [0, 1, 0, 1] if task == "classification" else [0.1, 0.2, 0.3, 0.4]
    ds = UniMol2FinetuneDataset(items, targets)
    return DataLoader(ds, batch_size=2, collate_fn=ds.collater)


@pytest.mark.parametrize(
    "task,num_classes,expected_loss",
    [("classification", 2, None), ("regression", 1, None)],
)
def test_lightning_finetune_smoke(task, num_classes, expected_loss):
    import pytorch_lightning as pl

    loader = _make_loader(task)
    module = UniMol2FinetuneModule(
        model_config=TINY_CONFIG,
        task=task,
        num_classes=num_classes,
        learning_rate=1e-4,
        total_steps=2,
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_progress_bar=False,
    )
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)
    loss = trainer.callback_metrics.get("train_loss")
    assert loss is not None and torch.isfinite(loss)


def test_lightning_freeze_backbone_trains_head_only():
    loader = _make_loader("classification")
    module = UniMol2FinetuneModule(
        model_config=TINY_CONFIG,
        task="classification",
        num_classes=2,
        freeze_backbone=True,
        total_steps=1,
    )
    head_params = list(module.model.classification_heads.parameters())
    assert all(not p.requires_grad for _, p in module.model.backbone_parameters())
    assert all(p.requires_grad for p in head_params)
    batch = next(iter(loader))
    loss, _ = module._loss_and_metrics(batch)
    loss.backward()
    assert all(p.grad is None for _, p in module.model.backbone_parameters())
    assert any(p.grad is not None for p in head_params)


OFFICIAL_84M = os.environ.get(
    "UNIMOL2_84M_CKPT", "/home/tmp/opencode/unimol2_84m/checkpoint.pt"
)


@pytest.mark.skipif(
    not Path(OFFICIAL_84M).is_file(),
    reason="official Uni-Mol2 84M checkpoint not available locally",
)
def test_official_84m_checkpoint_load_and_inference(tmp_path: Path):
    model = unimol_lite.load_unimol2_model(OFFICIAL_84M, device="cpu")
    assert len(model.state_dict()) == 502
    assert model.configs.encoder_layers == 12
    assert model.configs.encoder_embed_dim == 768
    assert model.configs.encoder_attention_heads == 48
    item = _item("CCO")
    x, pair = unimol_lite.forward_unimol2_features(model, item)
    assert x.shape == (1, 4, 768)
    assert pair.shape == (1, 4, 4, 512)
    assert torch.isfinite(x).all() and torch.isfinite(pair).all()

    source = torch.load(OFFICIAL_84M, map_location="cpu", weights_only=False)["model"]
    state = model.state_dict()
    assert set(state) == set(source)
    assert all(torch.equal(state[k], source[k]) for k in source)


def test_unimol1_official_raw_checkpoint_and_conversion(tmp_path: Path):
    from unimol_lite.model import UniMolConfig, UniMolModel, convert_official_unimol1_checkpoint
    from unimol_lite.data import smiles2unimolitem, unimol_collate_fn

    cfg = UniMolConfig(
        encoder_layers=1,
        encoder_embed_dim=32,
        encoder_ffn_embed_dim=64,
        encoder_attention_heads=4,
        mode="infer",
    )
    model = UniMolModel(cfg)
    model.eval()
    raw = tmp_path / "official_style.pt"
    torch.save({"model": model.state_dict()}, raw)

    loaded = unimol_lite.load_model(str(raw), device="cpu")
    item1 = smiles2unimolitem("CCO", coord_mode="2d", timeout=10)
    batch1 = unimol_collate_fn([item1])
    out1 = loaded(**batch1)
    out0 = model(**batch1)
    assert torch.allclose(out0[0], out1[0]) and torch.allclose(out0[1], out1[1])

    converted = tmp_path / "unimol1_converted"
    meta = convert_official_unimol1_checkpoint(str(raw), str(converted))
    assert meta["state_tensors"] == len(model.state_dict())
    loaded2 = unimol_lite.load_model(str(converted), device="cpu")
    out2 = loaded2(**batch1)
    assert torch.allclose(out1[0], out2[0]) and torch.allclose(out1[1], out2[1])
