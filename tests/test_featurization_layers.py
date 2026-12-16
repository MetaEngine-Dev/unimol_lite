"""Tests for the three-layer featurization pipeline (L1/L2/L3 + timeout fallback)."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch

from unimol_lite.data import (
    ConformerPolicy,
    FeaturizationTimeout,
    MoleculeRecord,
    UNIMOL2_POLICY,
    build_unimol1_item,
    build_unimol2_item,
    generate_conformer_set,
    smiles2unimol2item,
    smiles2unimolitem,
)
from unimol_lite.data.prepare_unimol2_item import UniMol2InputPolicy
from unimol_lite.data.prepare_unimol_item import UniMol1InputPolicy

conformer_mod = importlib.import_module("unimol_lite.data.conformer")


def test_layer1_molecule_record_atom_views():
    rec = MoleculeRecord.from_smiles("CCO")
    # C2H6O: 9 atoms with H; 3 heavy; O-H is the only polar H.
    assert rec.n_atoms_all_h == 9
    assert rec.n_atoms_heavy == 3
    assert rec.indices_for("no_h").tolist() == rec.heavy_indices.tolist()
    assert rec.indices_for("all_h").tolist() == list(range(9))
    assert len(rec.indices_for("polar_h")) == 4
    assert rec.symbols_for("no_h").tolist() == ["C", "C", "O"]
    assert rec.symbols_for("all_h").tolist().count("H") == 6
    assert set(rec.mol_heavy.GetNumAtoms() for _ in [0]) == {3}
    with pytest.raises(ValueError):
        MoleculeRecord.from_smiles("not-a-smiles")


def test_layer2_conformer_set_multi_and_2d():
    rec = MoleculeRecord.from_smiles("CCO")
    policy = ConformerPolicy(
        coord_mode="3d",
        n_conformers=2,
        include_2d=True,
        timeout=30.0,
        optimize="none",
        seed=0,
    )
    cset = generate_conformer_set(rec, policy)
    assert cset.status == "ok"
    assert cset.coord_mode == "3d"
    assert len(cset.coords_3d) == 2
    assert cset.coords_2d is not None
    for coords in cset.coords_3d:
        assert coords.shape == (rec.n_atoms_all_h, 3)
        assert np.isfinite(coords).all()
    assert cset.coords_2d.shape == (rec.n_atoms_all_h, 3)

    policy_2d = ConformerPolicy(coord_mode="2d", n_conformers=1)
    cset2 = generate_conformer_set(rec, policy_2d)
    assert cset2.status == "ok" and cset2.coord_mode == "2d"
    assert len(cset2.coords_3d) == 0
    assert cset2.coords_2d.shape == (rec.n_atoms_all_h, 3)
    coords, mode = cset2.get_coords()
    assert mode == "2d" and coords.shape == (rec.n_atoms_all_h, 3)


def test_layer2_timeout_fallback_2d_and_error_toggle():
    rec = MoleculeRecord.from_smiles("CCO")
    fallback_policy = ConformerPolicy(
        coord_mode="3d",
        n_conformers=1,
        timeout=1e-6,
        on_timeout="fallback_2d",
        enable_fallback=True,
    )
    cset = generate_conformer_set(rec, fallback_policy)
    assert cset.status == "degraded_2d"
    assert cset.coord_mode == "2d"
    assert cset.reason == "timeout"
    assert cset.coords_2d is not None
    assert np.allclose(cset.coords_2d[:, 2], 0.0)

    error_policy = ConformerPolicy(
        coord_mode="3d",
        n_conformers=1,
        timeout=1e-6,
        on_timeout="error",
    )
    with pytest.raises(FeaturizationTimeout) as exc_info:
        generate_conformer_set(rec, error_policy)
    assert exc_info.value.reason == "timeout"

    disabled_policy = ConformerPolicy(
        coord_mode="3d",
        n_conformers=1,
        timeout=1e-6,
        on_timeout="fallback_2d",
        enable_fallback=False,
    )
    with pytest.raises(FeaturizationTimeout):
        generate_conformer_set(rec, disabled_policy)

    skip_policy = ConformerPolicy(
        coord_mode="3d",
        n_conformers=1,
        timeout=1e-6,
        on_timeout="skip",
    )
    skipped = generate_conformer_set(rec, skip_policy)
    assert skipped.status == "skipped"
    assert skipped.coords_3d == [] and skipped.coords_2d is None


def test_layer2_partial_failure_keep_success(monkeypatch):
    rec = MoleculeRecord.from_smiles("CCO")
    n = rec.n_atoms_all_h
    good = np.ones((n, 3), dtype=np.float32)

    def fake_embed(mol, seed, timeout, policy):
        if seed == 0:
            return good, None
        return None, "timeout"

    monkeypatch.setattr(conformer_mod, "_embed_one_policy", fake_embed)
    policy = ConformerPolicy(
        coord_mode="3d",
        n_conformers=2,
        include_2d=False,
        timeout=10.0,
        partial_failure="keep_success",
        optimize="none",
    )
    cset = generate_conformer_set(rec, policy)
    assert cset.status == "partial"
    assert len(cset.coords_3d) == 1
    assert np.allclose(cset.coords_3d[0], good)
    assert cset.reason == "timeout"


def test_layer3_unimol1_hydrogen_modes():
    base = smiles2unimolitem("CCO", coord_mode="2d", hydrogen_mode="no_h")
    all_h = smiles2unimolitem("CCO", coord_mode="2d", hydrogen_mode="all_h")
    polar_h = smiles2unimolitem("CCO", coord_mode="2d", hydrogen_mode="polar_h")
    # CLS + atoms + SEP
    assert base["src_tokens"].shape[0] == 3 + 2
    assert all_h["src_tokens"].shape[0] == 9 + 2
    assert polar_h["src_tokens"].shape[0] == 4 + 2
    assert base["src_coord"].shape[0] == base["src_tokens"].shape[0]
    assert torch.isfinite(all_h["src_distance"]).all()


def test_layer3_unimol2_policy_crop_drop_and_multi_conformer():
    # drop_feat=1.0
    ip = UniMol2InputPolicy(drop_feat_prob=1.0)
    item = smiles2unimol2item("CCO", coord_mode="2d", input_policy=ip)
    assert (item["atom_feat"] == 1).all()
    assert (item["edge_feat"] == 1).all()
    assert (item["degree"] == 1).all()
    assert (item["shortest_path"] == 511).all()

    # cropping keeps graph and coords aligned
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    rec = MoleculeRecord.from_smiles(smiles)
    coords = np.zeros((rec.n_atoms_all_h, 3), dtype=np.float32)
    item_crop = build_unimol2_item(
        rec,
        coords,
        UniMol2InputPolicy(max_atoms=5),
        drop_feat=False,
    )
    assert item_crop["atom_mask"].shape == (5,)
    assert item_crop["edge_feat"].shape == (5, 5, 3)

    # multi-conformer policy + explicit conformer index
    rec2 = MoleculeRecord.from_smiles("CCO")
    policy = ConformerPolicy(
        coord_mode="3d",
        n_conformers=2,
        include_2d=False,
        timeout=30.0,
        optimize="none",
    )
    item_multi, meta = smiles2unimol2item(
        "CCO",
        conformer_policy=policy,
        conformer_index=1,
        return_meta=True,
    )
    assert meta["status"] == "ok"
    assert meta["n_conformers_available"] == 2
    assert meta["conformer_mode"] == "3d"
    assert item_multi["src_pos"].shape == (3, 3)

    with pytest.raises(ValueError):
        UniMol2InputPolicy(hydrogen_mode="all_h")


def test_wrapper_timeout_fallback_and_error():
    item, meta = smiles2unimol2item(
        "CCO",
        coord_mode="3d",
        timeout=1e-6,
        on_timeout="fallback_2d",
        return_meta=True,
    )
    assert item is not None
    assert meta["status"] == "degraded_2d"
    assert meta["coord_mode"] == "2d"

    with pytest.raises(FeaturizationTimeout):
        smiles2unimol2item(
            "CCO",
            coord_mode="3d",
            timeout=1e-6,
            on_timeout="error",
        )
    with pytest.raises(FeaturizationTimeout):
        smiles2unimolitem(
            "CCO",
            coord_mode="3d",
            timeout=1e-6,
            enable_fallback=False,
        )


def test_unimol2_preset_multi_conformer_config():
    assert UNIMOL2_POLICY.n_conformers == 10
    assert UNIMOL2_POLICY.include_2d is True
    assert UNIMOL2_POLICY.timeout == 10.0
    assert UNIMOL2_POLICY.total_timeout == 60.0
    assert UNIMOL2_POLICY.partial_failure == "keep_success"
