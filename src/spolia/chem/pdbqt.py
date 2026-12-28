"""Ligand PDBQT generation via Meeko.

Meeko operates on RDKit molecules, so the path is
SMILES -> RDKit 3D -> ``MoleculePreparation`` -> ``PDBQTWriterLegacy``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from spolia.core.errors import DependencyMissing

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True, slots=True)
class PdbqtParams:
    rigid_macrocycles: bool = False
    merge_nonpolar_hydrogens: bool = True
    rigidify_bonds_smarts: tuple[str, ...] = ()
    charge_model: str = "gasteiger"


class PdbqtError(RuntimeError):
    """Meeko refused to parameterize this molecule."""


_AUTODOCK_ELEMENTS = {
    "A": "C",
    "NA": "N",
    "NS": "N",
    "OA": "O",
    "OS": "O",
    "SA": "S",
    "HD": "H",
    "HS": "H",
}


def element_for_atom_type(atom_type: str) -> str:
    """Convert PDBQT atom types to element symbols for SDF and complex PDB."""
    kind = atom_type.strip()
    if kind in _AUTODOCK_ELEMENTS:
        return _AUTODOCK_ELEMENTS[kind]
    if kind.startswith("CG"):
        return "C"
    if kind.isalpha() and len(kind) <= 2:
        return kind.capitalize()
    return "X"


@lru_cache(maxsize=1)
def _meeko() -> tuple[Any, Any]:
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy
    except ImportError as exc:  # pragma: no cover
        raise DependencyMissing(
            "Meeko is required to write ligand PDBQT files but is not installed.",
            details={"package": "meeko", "extra": "chem"},
        ) from exc
    return MoleculePreparation, PDBQTWriterLegacy


def to_pdbqt(
    mol: Any,
    *,
    params: PdbqtParams | None = None,
    conformer_id: int = -1,
) -> str:
    """Parameterize a 3D molecule and return its PDBQT text."""
    params = params or PdbqtParams()
    MoleculePreparation, PDBQTWriterLegacy = _meeko()
    prep = MoleculePreparation(
        # An empty tuple disables non-polar hydrogen merging.
        merge_these_atom_types=("H",) if params.merge_nonpolar_hydrogens else (),
        rigid_macrocycles=params.rigid_macrocycles,
        rigidify_bonds_smarts=list(params.rigidify_bonds_smarts),
        charge_model=params.charge_model,
    )
    try:
        setups = prep.prepare(mol, conformer_id=conformer_id)
    except Exception as exc:
        raise PdbqtError(f"Meeko preparation failed: {exc}") from exc
    if not setups:
        raise PdbqtError("Meeko produced no molecule setup")

    # write_string returns (text, ok, error_message).
    text, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok or not text:
        raise PdbqtError(f"Meeko could not write PDBQT: {err or 'unknown reason'}")
    return text


def count_torsions(pdbqt_text: str) -> int:
    """Rotatable-bond count as Vina will see it."""
    for line in pdbqt_text.splitlines():
        if line.startswith("TORSDOF"):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return 0
    return sum(1 for line in pdbqt_text.splitlines() if line.startswith("BRANCH"))


def heavy_atom_count(pdbqt_text: str) -> int:
    """Heavy atoms in the PDBQT, i.e. excluding Vina's H and HD types."""
    count = 0
    for line in pdbqt_text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            atom_type = line[77:79].strip() or line[76:78].strip()
            if atom_type not in {"H", "HD", "HS"}:
                count += 1
    return count


def substitute_coordinates(ligand_pdbqt: str, coords: np.ndarray) -> str:
    """Write ``coords`` into a PDBQT's ATOM records, in order.

    Raises if the counts disagree, rather than writing a molecule whose atoms
    sit in the wrong places -- a silently scrambled structure is worse than no
    structure.
    """
    lines = ligand_pdbqt.splitlines()
    atom_rows = [i for i, line in enumerate(lines) if line.startswith(("ATOM", "HETATM"))]
    if len(atom_rows) != coords.shape[0]:
        raise ValueError(
            f"the cached ligand has {len(atom_rows)} atoms but the pose has "
            f"{coords.shape[0]}; refusing to write a scrambled structure"
        )
    for row, (x, y, z) in zip(atom_rows, coords, strict=True):
        line = lines[row]
        lines[row] = f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}"
    return "\n".join(lines) + "\n"
