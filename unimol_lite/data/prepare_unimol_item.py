import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from scipy.spatial.distance import squareform
from torch.nn.functional import pdist
from .conformer import ConformerPolicy, ConformerSet, generate_conformer_set
from .molecule import MoleculeRecord
from .smiles2coords import (
    FeaturizationTimeout,
    OnTimeout,
    smiles2coords,
    _resolve_coord_mode,
    _warn_use_3d_deprecated,
)
from .utils import make_rng, _UNSET
from ..model.tokenizer import UniMolTokenizer

@dataclass(frozen=True)
class UniMol1InputPolicy:
    """Layer 3 model-input policy for Uni-Mol1."""

    hydrogen_mode: str = "no_h"  # no_h / all_h / polar_h
    max_atoms: Optional[int] = 256
    normalize_coords: bool = True


def generate_unimolitem(
    atoms: np.ndarray,
    coordinates: np.ndarray,
    tokenizer: UniMolTokenizer = UniMolTokenizer(),
    random_seed: int = 42,
    max_atoms: int = 256,
    normalize_coord: bool = True,
    *addl_seeds
) -> dict[str, torch.Tensor]:
    """Generate input dictionary for UniMol model.

    Args:
        atoms (np.ndarray): np.ndarray of atom symbols, shape (n_atoms,)
        coordinates (np.ndarray): np.ndarray of coordinates, shape (n_atoms, 3)
        tokenizer (UniMolTokenizer, optional): tokenizer object. Defaults to UniMolTokenizer().
        random_seed (int, optional): random seed effecting the random selection of atoms when atoms exceed max_atoms. Defaults to 42.
        max_atoms (int, optional): maximum number of atoms to consider. Defaults to 256.
        normalize_coord (bool, optional): whether to normalize the coordinates. Defaults to True.

    Returns:
        dict: dictionary containing the following keys:
            - src_tokens: tokenized atoms with cls and sep tokens
            - src_distance: distance matrix of atoms
            - src_coord: coordinates of atoms
            - src_edge_type: edge types of atoms
    """    
    assert len(atoms) == len(coordinates), "Atoms and coordinates shape mismatch"
    mask_hydrogen = atoms != "H"
    atoms = atoms[mask_hydrogen]
    coordinates = coordinates[mask_hydrogen]
    if max_atoms and len(atoms) > max_atoms:
        # local RNG: never touches the global numpy state (thread-safe)
        rng = make_rng(random_seed, *addl_seeds)
        index = rng.choice(len(atoms), max_atoms, replace=False)
        atoms = np.array(atoms)[index]
        coordinates = coordinates[index]
    if normalize_coord:
        coordinates = coordinates - coordinates.mean(axis=0)
    src_tokens = torch.tensor(tokenizer.encode(atoms.tolist()), dtype=torch.long)
    src_tokens = torch.cat(
        [
            torch.tensor([tokenizer.cls_token_id]), 
            src_tokens,
            torch.tensor([tokenizer.sep_token_id])
        ], 
        dim=0
    )
    coordinates = torch.tensor(coordinates, dtype=torch.float32)
    coordinates = torch.cat(
        [
            torch.full_like(coordinates[0], 0.0).unsqueeze(0), 
            coordinates,
            torch.full_like(coordinates[0], 0.0).unsqueeze(0)
        ], 
        dim=0
    )
    num_types = len(tokenizer)
    node_input = src_tokens.clone()
    src_edges = node_input.view(-1, 1) * num_types + node_input.view(1, -1)
    distances = torch.from_numpy(squareform(pdist(coordinates.view(-1, 3))).astype(np.float32))
    return dict(
        src_tokens  = src_tokens,
        src_distance = distances,
        src_coord = coordinates,
        src_edge_type = src_edges,
    )

def _select_unimol1_atoms_at_coords(
    record: MoleculeRecord,
    coords_all_h: np.ndarray,
    policy: UniMol1InputPolicy,
):
    indices = record.indices_for(policy.hydrogen_mode)
    atoms = np.asarray(record.atoms_all_h, dtype=object)[indices]
    coords = np.asarray(coords_all_h, dtype=np.float32)[indices]
    return atoms, coords


def build_unimol1_item(
    record: MoleculeRecord,
    coords_all_h: np.ndarray,
    policy: Optional[UniMol1InputPolicy] = None,
    tokenizer: Optional[UniMolTokenizer] = None,
    *,
    random_seed: int = 42,
    addl_seeds=(),
) -> dict[str, torch.Tensor]:
    """Layer 3 builder: MoleculeRecord + selected full-H coords -> Uni-Mol1 item."""
    policy = policy or UniMol1InputPolicy()
    tokenizer = tokenizer or UniMolTokenizer()
    atoms, coords = _select_unimol1_atoms_at_coords(record, coords_all_h, policy)
    if policy.max_atoms is not None and len(atoms) > policy.max_atoms:
        rng = make_rng(random_seed, *addl_seeds)
        index = rng.choice(len(atoms), int(policy.max_atoms), replace=False)
        atoms = atoms[index]
        coords = coords[index]
    if policy.normalize_coords:
        coords = coords - coords.mean(axis=0)
    src_tokens = torch.tensor(tokenizer.encode(atoms.tolist()), dtype=torch.long)
    src_tokens = torch.cat(
        [
            torch.tensor([tokenizer.cls_token_id]),
            src_tokens,
            torch.tensor([tokenizer.sep_token_id]),
        ],
        dim=0,
    )
    coordinates = torch.tensor(coords, dtype=torch.float32)
    coordinates = torch.cat(
        [
            torch.full_like(coordinates[0], 0.0).unsqueeze(0),
            coordinates,
            torch.full_like(coordinates[0], 0.0).unsqueeze(0),
        ],
        dim=0,
    )
    num_types = len(tokenizer)
    node_input = src_tokens.clone()
    src_edges = node_input.view(-1, 1) * num_types + node_input.view(1, -1)
    distances = torch.from_numpy(
        squareform(pdist(coordinates.view(-1, 3))).astype(np.float32)
    )
    return dict(
        src_tokens=src_tokens,
        src_distance=distances,
        src_coord=coordinates,
        src_edge_type=src_edges,
    )


def smiles2unimolitem(
    smiles: str,
    tokenizer: UniMolTokenizer = UniMolTokenizer(),
    coord_pool_count: int = 1,
    random_seed: int = 42,
    max_atoms: int = 256,
    normalize_coord: bool = True,
    use_3d=_UNSET,
    *addl_seeds,
    coord_mode=_UNSET,
    rng_seed: int = None,
    return_meta: bool = False,
    timeout: Optional[float] = None,
    on_timeout: OnTimeout = "fallback_2d",
    hydrogen_mode: str = "no_h",
    enable_fallback: bool = True,
    conformer_policy: Optional[ConformerPolicy] = None,
    input_policy: Optional[UniMol1InputPolicy] = None,
) -> dict[str, torch.Tensor]:
    """Generate a Uni-Mol1 input item through the L1/L2/L3 pipeline.

    Defaults preserve the legacy no-H behavior; pass ``hydrogen_mode="all_h"`` /
    ``"polar_h"`` or an explicit ``input_policy`` for the corresponding
    pretrained weight variant.
    """
    start = time.perf_counter()
    seed = random_seed if rng_seed is None else rng_seed

    if use_3d is not _UNSET or isinstance(coord_mode, bool):
        _warn_use_3d_deprecated()
    mode = _resolve_coord_mode(coord_mode, use_3d)

    record = MoleculeRecord.try_from_smiles(smiles)
    if record is None:
        meta = dict(
            status="invalid",
            coord_mode=mode if mode in ("3d", "2d") else None,
            reason="parse_failed",
            elapsed_s=time.perf_counter() - start,
        )
        if return_meta:
            return None, meta
        if isinstance(smiles, str):
            raise TypeError(f"cannot featurize SMILES {smiles!r}: status=invalid")
        raise TypeError(f"invalid SMILES: {smiles!r}")

    if conformer_policy is None:
        conformer_policy = ConformerPolicy(
            coord_mode=mode,
            n_conformers=coord_pool_count,
            include_2d=True,
            timeout=timeout,
            on_timeout=on_timeout,
            enable_fallback=enable_fallback,
            partial_failure="all_or_nothing",
            optimize="mmff",
            optimize_max_iters=200,
            embed_method="etkdg",
            seed=0,
        )
    try:
        cset = generate_conformer_set(record, conformer_policy)
    except FeaturizationTimeout as exc:
        meta = dict(
            status="timeout_error",
            coord_mode=getattr(exc, "coord_mode", None) or mode,
            reason=getattr(exc, "reason", "timeout") or "timeout",
            elapsed_s=time.perf_counter() - start,
        )
        if return_meta:
            return None, meta
        raise FeaturizationTimeout(
            f"featurization of {smiles!r} exceeded timeout: {meta.get('reason')}"
        )

    if cset.status == "skipped":
        meta = dict(cset.meta)
        meta["elapsed_s"] = time.perf_counter() - start
        if return_meta:
            return None, meta
        return None

    coordinates_list = cset.legacy_coordinates_list(coord_pool_count)
    if coordinates_list is None or len(coordinates_list) == 0:
        meta = dict(cset.meta)
        meta["elapsed_s"] = time.perf_counter() - start
        if return_meta:
            return None, meta
        return None
    rng = make_rng(seed, *addl_seeds)
    sample_idx = rng.randint(len(coordinates_list))
    selected_coords = coordinates_list[sample_idx]

    ip = input_policy or UniMol1InputPolicy(
        hydrogen_mode=hydrogen_mode,
        max_atoms=max_atoms,
        normalize_coords=normalize_coord,
    )
    item = build_unimol1_item(
        record,
        selected_coords,
        ip,
        tokenizer=tokenizer,
        random_seed=seed,
        addl_seeds=addl_seeds,
    )
    meta = dict(cset.meta)
    meta["elapsed_s"] = time.perf_counter() - start
    if return_meta:
        return item, meta
    return item


__all__ = [
    "UniMolTokenizer",
    "UniMol1InputPolicy",
    "generate_unimolitem",
    "build_unimol1_item",
    "smiles2unimolitem",
    "smiles2coords",
    "FeaturizationTimeout",
]
