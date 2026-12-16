"""Layer 2: conformer generation (molecular descriptors -> coordinate sets).

The conformer layer is model-agnostic: it always generates coordinates for the
full explicit-H molecule in :class:`~unimol_lite.data.molecule.MoleculeRecord`
and returns a :class:`ConformerSet`. Hydrogen view selection and coordinate
normalisation belong to the model-input layer.
"""

from __future__ import annotations

import math
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit.Chem import rdDistGeom

from . import smiles2coords as _s2c
from .molecule import MoleculeRecord
from .smiles2coords import (
    COORD_MODES,
    ON_TIMEOUT_ACTIONS,
    FeaturizationTimeout,
    _resolve_coord_mode,
    _validate_on_timeout,
    _validate_timeout,
)

EMBED_METHODS = ("etkdg", "etkdg_v3")
OPTIMIZE_METHODS = ("mmff", "uff", "none")
PARTIAL_FAILURE_MODES = ("all_or_nothing", "keep_success")


@dataclass(frozen=True)
class ConformerPolicy:
    """Parameters for the 2D/3D conformer generation layer.

    ``timeout`` is the per-conformer budget (seconds) for embedding + optional
    force-field optimisation. ``total_timeout`` caps the entire conformer pool
    stage; when omitted and ``timeout`` is set, the legacy total budget
    ``n_conformers * timeout`` is used. On timeout/failure:

    - ``enable_fallback=False`` or ``on_timeout="error"`` raises
      :class:`FeaturizationTimeout`;
    - ``on_timeout="skip"`` returns a skipped :class:`ConformerSet`;
    - ``on_timeout="fallback_2d"`` degrades to 2D coordinates.
    """

    coord_mode: str = "auto"
    n_conformers: int = 1
    include_2d: bool = True
    auto_3d_max_atoms: int = 400

    embed_method: str = "etkdg"
    optimize: str = "mmff"
    optimize_max_iters: int = 200
    seed: int = 0

    timeout: Optional[float] = 30.0
    total_timeout: Optional[float] = None
    on_timeout: str = "fallback_2d"
    enable_fallback: bool = True
    partial_failure: str = "all_or_nothing"

    def __post_init__(self):
        if self.coord_mode not in COORD_MODES:
            raise ValueError(f"coord_mode must be one of {COORD_MODES}, got {self.coord_mode!r}")
        if not isinstance(self.n_conformers, int) or self.n_conformers < 1:
            raise ValueError(f"n_conformers must be a positive int, got {self.n_conformers!r}")
        if self.auto_3d_max_atoms is not None and int(self.auto_3d_max_atoms) < 1:
            raise ValueError("auto_3d_max_atoms must be positive or None")
        if self.embed_method not in EMBED_METHODS:
            raise ValueError(f"embed_method must be one of {EMBED_METHODS}, got {self.embed_method!r}")
        if self.optimize not in OPTIMIZE_METHODS:
            raise ValueError(f"optimize must be one of {OPTIMIZE_METHODS}, got {self.optimize!r}")
        if not isinstance(self.optimize_max_iters, int) or self.optimize_max_iters < 1:
            raise ValueError("optimize_max_iters must be a positive int")
        _validate_timeout(self.timeout)
        _validate_timeout(self.total_timeout)
        _validate_on_timeout(self.on_timeout)
        if self.partial_failure not in PARTIAL_FAILURE_MODES:
            raise ValueError(
                f"partial_failure must be one of {PARTIAL_FAILURE_MODES}, "
                f"got {self.partial_failure!r}"
            )


@dataclass
class ConformerSet:
    """Raw conformer coordinates aligned to ``record.atoms_all_h``."""

    record: MoleculeRecord
    coords_3d: List[np.ndarray] = field(default_factory=list)
    coords_2d: Optional[np.ndarray] = None
    status: str = "ok"
    coord_mode: str = "3d"
    reason: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_3d(self) -> int:
        return len(self.coords_3d)

    @property
    def has_3d(self) -> bool:
        return len(self.coords_3d) > 0

    def get_coords(self, index: Optional[int] = None, *, allow_2d: bool = True) -> Tuple[np.ndarray, str]:
        """Return ``(coords, mode)`` for one conformer.

        If no 3D conformer exists (pure-2D or degraded_2d), returns the 2D
        conformer when ``allow_2d=True``.
        """
        if self.coords_3d:
            if index is None:
                index = 0
            idx = int(index) % len(self.coords_3d)
            return np.asarray(self.coords_3d[idx], dtype=np.float32), "3d"
        if allow_2d and self.coords_2d is not None:
            return np.asarray(self.coords_2d, dtype=np.float32), "2d"
        raise ValueError(
            f"no usable coordinates in ConformerSet (status={self.status!r})"
        )

    def all_coords(self, *, include_2d: bool = False) -> List[Tuple[np.ndarray, str]]:
        out = [(np.asarray(c, dtype=np.float32), "3d") for c in self.coords_3d]
        if include_2d and self.coords_2d is not None:
            out.append((np.asarray(self.coords_2d, dtype=np.float32), "2d"))
        return out

    def legacy_coordinates_list(self, count: int) -> Optional[List[np.ndarray]]:
        """Build the legacy ``smiles2coords`` list (count+1 arrays)."""
        if self.status == "skipped":
            return None
        if self.coords_3d:
            result = [np.asarray(c, dtype=np.float32) for c in self.coords_3d]
            if self.coords_2d is not None:
                result.append(np.asarray(self.coords_2d, dtype=np.float32))
            return result
        if self.coords_2d is not None:
            return [np.asarray(self.coords_2d, dtype=np.float32).copy() for _ in range(count + 1)]
        return None


# Model / use-case presets -------------------------------------------------
UNIMOL1_NO_H_POLICY = ConformerPolicy(
    coord_mode="auto",
    n_conformers=1,
    include_2d=True,
    optimize="mmff",
    timeout=None,
    on_timeout="fallback_2d",
)
UNIMOL1_ALL_H_POLICY = UNIMOL1_NO_H_POLICY
UNIMOL1_POLAR_H_POLICY = UNIMOL1_NO_H_POLICY
UNIMOL2_POLICY = ConformerPolicy(
    coord_mode="auto",
    n_conformers=10,
    include_2d=True,
    optimize="mmff",
    timeout=10.0,
    total_timeout=60.0,
    on_timeout="fallback_2d",
    partial_failure="keep_success",
)


def _embed_params(policy: ConformerPolicy, timeout_seconds: Optional[float]):
    if policy.embed_method == "etkdg_v3":
        params = _s2c.AllChem.ETKDGv3()
    else:
        params = rdDistGeom.EmbedParameters()
        for name, value in _s2c._LEGACY_ETKDG_FLAGS.items():
            setattr(params, name, value)
    params.maxIterations = 0
    params.trackFailures = True
    if timeout_seconds is not None:
        params.timeout = max(1, int(math.ceil(timeout_seconds)))
    else:
        params.timeout = 0
    return params


def _embed_one_policy(
    mol,
    seed: int,
    timeout_seconds: Optional[float],
    policy: ConformerPolicy,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    start = time.perf_counter()
    try:
        work = deepcopy(mol)
        if (
            policy.embed_method == "etkdg"
            and timeout_seconds is None
        ):
            res = _s2c.AllChem.EmbedMolecule(work, randomSeed=seed)
        else:
            params = _embed_params(policy, timeout_seconds)
            params.randomSeed = seed
            res = _s2c.AllChem.EmbedMolecule(work, params)
    except Exception:
        return None, "embed_failed"
    if res != 0:
        if timeout_seconds is not None and (time.perf_counter() - start) >= timeout_seconds:
            return None, "timeout"
        return None, "embed_failed"
    if timeout_seconds is not None and (time.perf_counter() - start) >= timeout_seconds:
        return None, "timeout"

    if policy.optimize == "mmff":
        try:
            _s2c.AllChem.MMFFOptimizeMolecule(work, maxIters=policy.optimize_max_iters)
        except Exception:
            return None, "mmff_failed"
    elif policy.optimize == "uff":
        try:
            _s2c.AllChem.UFFOptimizeMolecule(work, maxIters=policy.optimize_max_iters)
        except Exception:
            return None, "uff_failed"
    elif policy.optimize == "none":
        pass
    if timeout_seconds is not None and (time.perf_counter() - start) >= timeout_seconds:
        return None, "timeout"
    try:
        coords = work.GetConformer().GetPositions().astype(np.float32)
    except Exception:
        return None, "embed_failed"
    if len(coords) != len(mol.GetAtoms()):
        return None, "embed_failed"
    return coords, None


def _two_d_coords(mol) -> np.ndarray:
    return _s2c.mol2coords_2d(deepcopy(mol)).astype(np.float32)


def _skipped_set(record, policy, reason, start, status="skipped"):
    return ConformerSet(
        record=record,
        coords_3d=[],
        coords_2d=None,
        status=status,
        coord_mode=policy.coord_mode if policy.coord_mode != "auto" else "2d",
        reason=reason,
        meta=dict(
            status=status,
            coord_mode=policy.coord_mode if policy.coord_mode != "auto" else "2d",
            reason=reason,
            elapsed_s=time.perf_counter() - start,
        ),
    )


def _fail_or_fallback(record, policy, reason, start):
    if not policy.enable_fallback or policy.on_timeout == "error":
        err = FeaturizationTimeout(
            f"conformer generation failed for {record.smiles!r}: {reason}"
        )
        err.reason = reason
        err.coord_mode = policy.coord_mode if policy.coord_mode != "auto" else "3d"
        err.elapsed_s = time.perf_counter() - start
        raise err
    if policy.on_timeout == "skip":
        return _skipped_set(record, policy, reason, start)
    coords_2d = _two_d_coords(record.mol_all_h)
    status = "degraded_2d"
    return ConformerSet(
        record=record,
        coords_3d=[],
        coords_2d=coords_2d,
        status=status,
        coord_mode="2d",
        reason=reason,
        meta=dict(
            status=status,
            coord_mode="2d",
            reason=reason,
            elapsed_s=time.perf_counter() - start,
        ),
    )


def generate_conformer_set(
    record: MoleculeRecord,
    policy: Optional[ConformerPolicy] = None,
) -> ConformerSet:
    """Generate a :class:`ConformerSet` according to ``policy``.

    Raises:
        FeaturizationTimeout: timeout/failure when fallback is disabled
            (``enable_fallback=False`` or ``on_timeout="error"``).
    """
    policy = policy or ConformerPolicy()
    start = time.perf_counter()
    mol = record.mol_all_h
    resolved_mode = _resolve_coord_mode(policy.coord_mode, _s2c._UNSET)
    if resolved_mode == "auto":
        n_atoms_all_h = len(mol.GetAtoms())
        used_mode = (
            "2d"
            if policy.auto_3d_max_atoms is not None
            and n_atoms_all_h > policy.auto_3d_max_atoms
            else "3d"
        )
    else:
        used_mode = resolved_mode

    if used_mode == "2d":
        coords_2d = _two_d_coords(mol)
        return ConformerSet(
            record=record,
            coords_3d=[],
            coords_2d=coords_2d,
            status="ok",
            coord_mode="2d",
            reason=None,
            meta=dict(
                status="ok",
                coord_mode="2d",
                reason=None,
                elapsed_s=time.perf_counter() - start,
            ),
        )

    n_conf = policy.n_conformers
    deadline = None
    if policy.total_timeout is not None:
        deadline = start + float(policy.total_timeout)
    elif policy.timeout is not None:
        deadline = start + float(policy.timeout) * n_conf

    # Legacy exact path: no timeout, default optimization/embed and seed=0.
    if (
        policy.timeout is None
        and policy.total_timeout is None
        and policy.optimize == "mmff"
        and policy.optimize_max_iters == 200
        and policy.embed_method == "etkdg"
        and policy.seed == 0
        and policy.partial_failure == "all_or_nothing"
    ):
        coord_list, reason = _s2c._mol2coords_3d_legacy(mol, n_conf)
        if coord_list is None:
            return _fail_or_fallback(record, policy, reason or "embed_failed", start)
        coords_3d = [np.asarray(c, dtype=np.float32) for c in coord_list]
    else:
        coords_3d: List[np.ndarray] = []
        failure_reason: Optional[str] = None
        for idx in range(n_conf):
            if deadline is not None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    failure_reason = "timeout"
                    break
                attempt_timeout = remaining
                if policy.timeout is not None:
                    attempt_timeout = min(attempt_timeout, float(policy.timeout))
            else:
                attempt_timeout = policy.timeout
            coords, reason = _embed_one_policy(
                mol,
                policy.seed + idx,
                attempt_timeout,
                policy,
            )
            if deadline is not None and time.perf_counter() >= deadline:
                failure_reason = "timeout"
                break
            if coords is None:
                failure_reason = reason or "embed_failed"
                break
            coords_3d.append(coords)
        if failure_reason is not None:
            if policy.partial_failure == "keep_success" and coords_3d:
                coords_2d = _two_d_coords(mol) if policy.include_2d else None
                status = "partial"
                return ConformerSet(
                    record=record,
                    coords_3d=coords_3d,
                    coords_2d=coords_2d,
                    status=status,
                    coord_mode="3d",
                    reason=failure_reason,
                    meta=dict(
                        status=status,
                        coord_mode="3d",
                        reason=failure_reason,
                        elapsed_s=time.perf_counter() - start,
                        n_conformers=len(coords_3d),
                    ),
                )
            return _fail_or_fallback(record, policy, failure_reason, start)

    coords_2d = _two_d_coords(mol) if policy.include_2d else None
    return ConformerSet(
        record=record,
        coords_3d=coords_3d,
        coords_2d=coords_2d,
        status="ok",
        coord_mode="3d",
        reason=None,
        meta=dict(
            status="ok",
            coord_mode="3d",
            reason=None,
            elapsed_s=time.perf_counter() - start,
            n_conformers=len(coords_3d),
        ),
    )


__all__ = [
    "ConformerPolicy",
    "ConformerSet",
    "generate_conformer_set",
    "UNIMOL1_NO_H_POLICY",
    "UNIMOL1_ALL_H_POLICY",
    "UNIMOL1_POLAR_H_POLICY",
    "UNIMOL2_POLICY",
    "EMBED_METHODS",
    "OPTIMIZE_METHODS",
    "PARTIAL_FAILURE_MODES",
]
