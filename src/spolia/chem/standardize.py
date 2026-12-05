"""Molecule standardization.

Desalt, neutralize and canonicalize so that the same compound from two sources
collapses to one fragment id. RDKit is imported lazily by the caller's command
body, never at CLI import time.

Determinism note: the canonical SMILES produced here *is* a fragment's
identity, and ``rdMolStandardize`` rules change between RDKit releases, so the
producing version is recorded in the manifest and hashed into ``ligand_key``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from spolia.core.errors import DependencyMissing


def require_rdkit() -> Any:
    """Import RDKit or raise a structured, actionable error."""
    try:
        from rdkit import (
            Chem,
            RDLogger,
        )
    except ImportError as exc:  # pragma: no cover - exercised by hand
        raise DependencyMissing(
            "RDKit is required for chemistry operations but is not installed.",
            details={"package": "rdkit", "extra": "chem"},
        ) from exc
    RDLogger.DisableLog("rdApp.*")
    return Chem


@dataclass(frozen=True, slots=True)
class Standardized:
    """One standardized molecule."""

    smiles: str
    inchikey: str
    mol: Any

    @property
    def skeleton_inchikey(self) -> str:
        """First block only: same skeleton, ignoring protonation and isotopes."""
        return self.inchikey.split("-")[0]


@lru_cache(maxsize=1)
def _tools() -> dict[str, Any]:
    Chem = require_rdkit()
    from rdkit.Chem import SaltRemover
    from rdkit.Chem.MolStandardize import rdMolStandardize

    return {
        "Chem": Chem,
        "remover": SaltRemover.SaltRemover(),
        "uncharger": rdMolStandardize.Uncharger(),
        "normalizer": rdMolStandardize.Normalizer(),
        "chooser": rdMolStandardize.LargestFragmentChooser(),
    }


def standardize(
    smiles: str,
    *,
    desalt: bool = True,
    neutralize: bool = True,
    normalize: bool = True,
    remove_stereo: bool = False,
) -> Standardized | None:
    """Standardize one SMILES. Returns ``None`` if it cannot be parsed."""
    t = _tools()
    Chem = t["Chem"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _standardize_mol(
        mol,
        desalt=desalt,
        neutralize=neutralize,
        normalize=normalize,
        remove_stereo=remove_stereo,
    )


def _standardize_mol(
    mol: Any,
    *,
    desalt: bool,
    neutralize: bool,
    normalize: bool,
    remove_stereo: bool,
) -> Standardized | None:
    t = _tools()
    Chem = t["Chem"]
    try:
        # Suppress explicit hydrogens first. An SD file carries them for its 3D
        # coordinates, and leaving them in both pollutes the canonical SMILES
        # and stops Uncharger from neutralizing (it cannot drop a proton that
        # is present as its own atom). Identity is a 2D question; 3D geometry is
        # regenerated later by `library prepare`.
        mol = Chem.RemoveHs(mol, sanitize=False)
        if normalize:
            mol = t["normalizer"].normalize(mol)
        if desalt:
            # Strip known salts, then keep the largest remaining fragment so a
            # co-former that is not in the salt list cannot survive.
            mol = t["remover"].StripMol(mol, dontRemoveEverything=True)
            if mol.GetNumAtoms() and "." in Chem.MolToSmiles(mol):
                mol = t["chooser"].choose(mol)
        if neutralize:
            mol = t["uncharger"].uncharge(mol)
        if remove_stereo:
            Chem.RemoveStereochemistry(mol)
        Chem.SanitizeMol(mol)
    except Exception:
        # RDKit raises a variety of C++-backed exceptions here; any of them
        # means "this input is not usable", which is a per-record skip.
        return None
    if mol.GetNumAtoms() == 0:
        return None
    smiles = Chem.MolToSmiles(mol, isomericSmiles=not remove_stereo, canonical=True)
    inchikey = Chem.MolToInchiKey(mol)
    if not inchikey:
        return None
    return Standardized(smiles=smiles, inchikey=inchikey, mol=mol)


def standardize_mol(
    mol: Any,
    *,
    desalt: bool = True,
    neutralize: bool = True,
    normalize: bool = True,
    remove_stereo: bool = False,
) -> Standardized | None:
    """Standardize an already-parsed RDKit molecule (the SDF path)."""
    if mol is None:
        return None
    return _standardize_mol(
        mol,
        desalt=desalt,
        neutralize=neutralize,
        normalize=normalize,
        remove_stereo=remove_stereo,
    )
