"""Layer 1: molecular descriptor / atom-index record shared by all featurizers.

A ``MoleculeRecord`` is the single source of truth for a parsed molecule. It
keeps an explicit-hydrogen working molecule whose atom order defines all
coordinate arrays, together with index maps for heavy / polar-H / all-H views.
Conformer generation and model-specific feature encoding both consume this
record instead of re-parsing SMILES independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

#: Neighbour elements whose explicit H is treated as polar H (N/O/P/S).
POLAR_H_NEIGHBOR_ATOMIC_NUMS = frozenset({7, 8, 15, 16})

HYDROGEN_MODES = ("no_h", "all_h", "polar_h")


@dataclass
class MoleculeRecord:
    """Unified molecule descriptor with atom-order views."""

    smiles: str
    mol_implicit: Chem.Mol
    mol_all_h: Chem.Mol
    atoms_all_h: np.ndarray
    atomic_nums_all_h: np.ndarray
    heavy_indices: np.ndarray
    polar_h_indices: np.ndarray
    all_h_indices: np.ndarray
    mol_heavy: Chem.Mol
    heavy_symbols: np.ndarray

    @classmethod
    def from_smiles(cls, smiles: str) -> "MoleculeRecord":
        if not isinstance(smiles, str):
            raise ValueError("SMILES must be a string")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"invalid SMILES: {smiles!r}")
        mol_all_h = AllChem.AddHs(Chem.Mol(mol))
        atoms_all_h = np.array([a.GetSymbol() for a in mol_all_h.GetAtoms()], dtype=object)
        atomic_nums_all_h = np.array(
            [a.GetAtomicNum() for a in mol_all_h.GetAtoms()], dtype=np.int64
        )
        heavy_indices = np.array(
            [i for i, sym in enumerate(atoms_all_h) if sym != "H"], dtype=np.int64
        )
        polar_h_indices = []
        for idx, atom in enumerate(mol_all_h.GetAtoms()):
            if atom.GetAtomicNum() != 1:
                continue
            nbrs = atom.GetNeighbors()
            if any(n.GetAtomicNum() in POLAR_H_NEIGHBOR_ATOMIC_NUMS for n in nbrs):
                polar_h_indices.append(idx)
        polar_h_indices = np.array(polar_h_indices, dtype=np.int64)
        all_h_indices = np.arange(len(atoms_all_h), dtype=np.int64)

        mol_heavy = Chem.RemoveAllHs(Chem.Mol(mol_all_h))
        heavy_symbols = np.array(
            [a.GetSymbol() for a in mol_heavy.GetAtoms()], dtype=object
        )
        expected_heavy_symbols = atoms_all_h[heavy_indices]
        if len(heavy_symbols) != len(expected_heavy_symbols) or not np.array_equal(
            heavy_symbols, expected_heavy_symbols
        ):
            raise ValueError(
                "heavy-atom order from RemoveAllHs does not match AddHs heavy view"
            )
        return cls(
            smiles=smiles,
            mol_implicit=mol,
            mol_all_h=mol_all_h,
            atoms_all_h=atoms_all_h,
            atomic_nums_all_h=atomic_nums_all_h,
            heavy_indices=heavy_indices,
            polar_h_indices=polar_h_indices,
            all_h_indices=all_h_indices,
            mol_heavy=mol_heavy,
            heavy_symbols=heavy_symbols,
        )

    @classmethod
    def try_from_smiles(cls, smiles: str) -> Optional["MoleculeRecord"]:
        try:
            return cls.from_smiles(smiles)
        except Exception:
            return None

    @property
    def n_atoms_all_h(self) -> int:
        return int(len(self.atoms_all_h))

    @property
    def n_atoms_heavy(self) -> int:
        return int(len(self.heavy_indices))

    def indices_for(self, hydrogen_mode: str) -> np.ndarray:
        """Return atom indices (in full-H ordering) for a hydrogen view."""
        if hydrogen_mode == "no_h":
            return self.heavy_indices.copy()
        if hydrogen_mode == "all_h":
            return self.all_h_indices.copy()
        if hydrogen_mode == "polar_h":
            return np.union1d(self.heavy_indices, self.polar_h_indices)
        raise ValueError(
            f"unknown hydrogen_mode {hydrogen_mode!r}; expected one of {HYDROGEN_MODES}"
        )

    def symbols_for(self, hydrogen_mode: str) -> np.ndarray:
        return self.atoms_all_h[self.indices_for(hydrogen_mode)]

    def summary(self) -> Dict[str, int]:
        return {
            "n_atoms_all_h": self.n_atoms_all_h,
            "n_atoms_heavy": self.n_atoms_heavy,
            "n_polar_h": int(len(self.polar_h_indices)),
        }


__all__ = [
    "MoleculeRecord",
    "HYDROGEN_MODES",
    "POLAR_H_NEIGHBOR_ATOMIC_NUMS",
]
