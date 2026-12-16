"""Featurization for Uni-Mol2 (pure PyTorch, no Uni-Core).

Implements the official ``Unimol2FeatureDataset`` / ``Unimol2FinetuneFeatureDataset``
feature contract from ``reference/Uni-Mol/unimol2``:

    src_token, src_pos, atom_feat, atom_mask, edge_feat,
    shortest_path, degree, pair_type, attn_bias

Coordinates reuse :func:`unimol_lite.data.smiles2coords` (RDKit 3D/2D conformer
generation with timeout/fallback support).
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from .smiles2coords import smiles2coords

# Feature vocabularies copied from official unimol2/data/molecule_dataset.py.
ALLOWABLE_FEATURES = {
    "possible_atomic_num_list": list(range(1, 119)) + ["misc"],
    "possible_chirality_list": [
        "CHI_UNSPECIFIED",
        "CHI_TETRAHEDRAL_CW",
        "CHI_TETRAHEDRAL_CCW",
        "CHI_TRIGONALBIPYRAMIDAL",
        "CHI_OCTAHEDRAL",
        "CHI_SQUAREPLANAR",
        "CHI_OTHER",
    ],
    "possible_degree_list": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "misc"],
    "possible_formal_charge_list": [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, "misc"],
    "possible_numH_list": [0, 1, 2, 3, 4, 5, 6, 7, 8, "misc"],
    "possible_number_radical_e_list": [0, 1, 2, 3, 4, "misc"],
    "possible_hybridization_list": ["SP", "SP2", "SP3", "SP3D", "SP3D2", "misc"],
    "possible_is_aromatic_list": [False, True],
    "possible_is_in_ring_list": [False, True],
    "possible_bond_type_list": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "misc"],
    "possible_bond_stereo_list": [
        "STEREONONE",
        "STEREOZ",
        "STEREOE",
        "STEREOCIS",
        "STEREOTRANS",
        "STEREOANY",
    ],
    "possible_is_conjugated_list": [False, True],
}


def _safe_index(values, item):
    try:
        return values.index(item)
    except ValueError:
        return len(values) - 1


def atom_to_feature_vector(atom) -> list:
    return [
        _safe_index(ALLOWABLE_FEATURES["possible_atomic_num_list"], atom.GetAtomicNum()),
        ALLOWABLE_FEATURES["possible_chirality_list"].index(str(atom.GetChiralTag())),
        _safe_index(ALLOWABLE_FEATURES["possible_degree_list"], atom.GetTotalDegree()),
        _safe_index(ALLOWABLE_FEATURES["possible_formal_charge_list"], atom.GetFormalCharge()),
        _safe_index(ALLOWABLE_FEATURES["possible_numH_list"], atom.GetTotalNumHs()),
        _safe_index(
            ALLOWABLE_FEATURES["possible_number_radical_e_list"],
            atom.GetNumRadicalElectrons(),
        ),
        _safe_index(
            ALLOWABLE_FEATURES["possible_hybridization_list"],
            str(atom.GetHybridization()),
        ),
        ALLOWABLE_FEATURES["possible_is_aromatic_list"].index(atom.GetIsAromatic()),
        ALLOWABLE_FEATURES["possible_is_in_ring_list"].index(atom.IsInRing()),
    ]


def bond_to_feature_vector(bond) -> list:
    return [
        _safe_index(ALLOWABLE_FEATURES["possible_bond_type_list"], str(bond.GetBondType())),
        ALLOWABLE_FEATURES["possible_bond_stereo_list"].index(str(bond.GetStereo())),
        ALLOWABLE_FEATURES["possible_is_conjugated_list"].index(bond.GetIsConjugated()),
    ]


def get_graph(mol):
    """Return ``(node_attr, edge_index, edge_attr)`` exactly like official."""
    atom_features_list = [atom_to_feature_vector(atom) for atom in mol.GetAtoms()]
    x = np.array(atom_features_list, dtype=np.int32)
    if len(mol.GetBonds()) > 0:
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_feature = bond_to_feature_vector(bond)
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)
        edge_index = np.array(edges_list, dtype=np.int32).T
        edge_attr = np.array(edge_features_list, dtype=np.int32)
    else:
        edge_index = np.empty((2, 0), dtype=np.int32)
        edge_attr = np.empty((0, 3), dtype=np.int32)
    return x, edge_index, edge_attr


def floyd_warshall(M: np.ndarray) -> np.ndarray:
    """Reference shortest-path matrix semantics (unreachable -> 509)."""
    M = M.astype(np.int64).copy()
    n = M.shape[0]
    M[M == 0] = 509
    for i in range(n):
        M[i, i] = 0
    for k in range(n):
        M = np.minimum(M, M[:, k : k + 1] + M[k : k + 1, :])
    M[M >= 509] = 509
    return M


def convert_to_single_emb(x: np.ndarray, sizes) -> np.ndarray:
    assert x.shape[-1] == len(sizes)
    out = x.astype(np.int64).copy()
    offset = 1
    for i in range(len(sizes)):
        assert (out[..., i] < sizes[i]).all()
        out[..., i] = out[..., i] + offset
        offset += sizes[i]
    return out


def get_graph_features(
    edge_attr: np.ndarray,
    edge_index: np.ndarray,
    x: np.ndarray,
    drop_feat: bool = False,
) -> Dict[str, torch.Tensor]:
    """Build official Uni-Mol2 graph feature tensors from a heavy-atom graph."""
    atom_feat_sizes = [16 for _ in range(8)]
    edge_feat_sizes = [16, 16, 16]
    edge_attr, edge_index, x = edge_attr, edge_index, x
    N = x.shape[0]
    atom_feat = convert_to_single_emb(x[:, 1:], atom_feat_sizes)

    adj = np.zeros([N, N], dtype=np.int32)
    if edge_index.shape[1] > 0:
        adj[edge_index[0, :], edge_index[1, :]] = 1
    degree = adj.sum(axis=-1)

    if len(edge_attr.shape) == 1:
        edge_attr = edge_attr[:, None]
    edge_feat = np.zeros([N, N, edge_attr.shape[-1]], dtype=np.int32)
    if edge_index.shape[1] > 0:
        edge_feat[edge_index[0, :], edge_index[1, :]] = (
            convert_to_single_emb(edge_attr, edge_feat_sizes) + 1
        )
    shortest_path_result = floyd_warshall(adj)
    if drop_feat:
        atom_feat[...] = 1
        edge_feat[...] = 1
        degree[...] = 1
        shortest_path_result[...] = 511
    else:
        atom_feat = atom_feat + 2
        edge_feat = edge_feat + 2
        degree = degree + 2
        shortest_path_result = shortest_path_result + 1

    feat: Dict[str, torch.Tensor] = {}
    feat["atom_feat"] = torch.from_numpy(atom_feat).long()
    feat["atom_mask"] = torch.ones(N).long()
    feat["edge_feat"] = torch.from_numpy(edge_feat).long()
    feat["shortest_path"] = torch.from_numpy(shortest_path_result).long()
    feat["degree"] = torch.from_numpy(degree).long().view(-1)
    atoms = feat["atom_feat"][..., 0]
    pair_type = torch.cat(
        [
            atoms.view(-1, 1, 1).expand(-1, N, -1),
            atoms.view(1, -1, 1).expand(N, -1, -1),
        ],
        dim=-1,
    )
    feat["pair_type"] = torch.from_numpy(
        convert_to_single_emb(pair_type.numpy(), [128, 128])
    ).long()
    feat["attn_bias"] = torch.zeros((N + 1, N + 1), dtype=torch.float32)
    return feat


def generate_unimol2item(
    mol_no_h,
    heavy_coords: np.ndarray,
    *,
    normalize_coord: bool = True,
) -> Dict[str, torch.Tensor]:
    """Generate a Uni-Mol2 item from a heavy-atom RDKit molecule + coords."""
    coords = np.asarray(heavy_coords, dtype=np.float32)
    if len(mol_no_h.GetAtoms()) != len(coords):
        raise ValueError(
            f"heavy atom count ({len(mol_no_h.GetAtoms())}) != coord count ({len(coords)})"
        )
    if normalize_coord and len(coords) > 0:
        coords = coords - coords.mean(axis=0)
    x, edge_index, edge_attr = get_graph(mol_no_h)
    feat = get_graph_features(edge_attr, edge_index, x, drop_feat=False)
    atomic_nums = [atom.GetAtomicNum() for atom in mol_no_h.GetAtoms()]
    feat["src_token"] = torch.tensor(atomic_nums, dtype=torch.long)
    feat["src_pos"] = torch.from_numpy(coords.astype(np.float32))
    return feat


def smiles2unimol2item(
    smiles: str,
    *,
    coord_mode: str = "auto",
    timeout: Optional[float] = 30.0,
    on_timeout: str = "fallback_2d",
    rng_seed: int = 42,
    max_atoms: int = 256,
    normalize_coord: bool = True,
    return_meta: bool = False,
):
    """Featurize one SMILES into a Uni-Mol2 item (official feature contract).

    Returns a dict with keys ``src_token``, ``src_pos``, ``atom_feat``,
    ``atom_mask``, ``edge_feat``, ``shortest_path``, ``degree``, ``pair_type``,
    ``attn_bias``. With ``return_meta=True`` returns ``(item | None, meta)``.
    """
    start = time.perf_counter()
    if not isinstance(smiles, str) or Chem.MolFromSmiles(smiles) is None:
        meta = dict(
            status="invalid",
            coord_mode=None,
            reason="parse_failed",
            elapsed_s=time.perf_counter() - start,
        )
        return (None, meta) if return_meta else None

    coords_result, coord_meta = smiles2coords(
        smiles,
        count=1,
        coord_mode=coord_mode,
        timeout=timeout,
        on_timeout=on_timeout,
        return_meta=True,
    )
    if coords_result is None:
        meta = dict(coord_meta)
        meta["elapsed_s"] = time.perf_counter() - start
        if return_meta:
            return None, meta
        if meta.get("status") == "timeout_error":
            raise TimeoutError(f"featurization of {smiles!r} failed: {meta.get('reason')}")
        return None
    atoms_all, coords_list = coords_result
    coords_all = np.asarray(coords_list[0], dtype=np.float32)
    heavy_mask = np.asarray(atoms_all) != "H"
    heavy_coords = coords_all[heavy_mask]
    if len(heavy_coords) > max_atoms:
        rng = np.random.RandomState(int(rng_seed))
        keep = np.sort(rng.choice(len(heavy_coords), max_atoms, replace=False))
        # Keep the heavy graph consistent with cropped coordinates is only
        # needed for very large molecules; official pipeline crops graph too.
        # Rebuild a molecule for the kept subgraph is expensive; reject instead
        # to avoid silently mismatched atom/graph ordering.
        raise ValueError(
            f"molecule has {len(heavy_coords)} heavy atoms > max_atoms={max_atoms}; "
            "increase max_atoms (Uni-Mol2 max_seq_len is 512)"
        )

    mol = Chem.MolFromSmiles(smiles)
    mol = AllChem.AddHs(mol)
    mol_no_h = AllChem.RemoveAllHs(mol)
    item = generate_unimol2item(mol_no_h, heavy_coords, normalize_coord=normalize_coord)
    meta = dict(coord_meta)
    meta["elapsed_s"] = time.perf_counter() - start
    if return_meta:
        return item, meta
    return item


__all__ = [
    "ALLOWABLE_FEATURES",
    "atom_to_feature_vector",
    "bond_to_feature_vector",
    "get_graph",
    "get_graph_features",
    "floyd_warshall",
    "convert_to_single_emb",
    "generate_unimol2item",
    "smiles2unimol2item",
]
