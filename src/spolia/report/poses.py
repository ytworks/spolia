"""Reconstructing a docked pose as a real molecule.

Pose coordinates are stored without the PDBQT text, because the text is bulky
and regenerable -- but an SDF of bare coordinates has no bonds, which makes it
nearly useless to a chemist. So the pose is rebuilt by substituting its stored
coordinates into the cached ligand PDBQT (Vina preserves PDBQT atom order, so
the mapping is positional) and handing that to Meeko, which recovers full
connectivity from the ``REMARK SMILES`` line it wrote at preparation time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class RebuiltPose:
    fragment_id: str
    pdbqt: str
    mol: Any | None
    inter: float | None
    ligand_efficiency: float | None
    subpocket: int | None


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


def to_rdkit(pose_pdbqt: str) -> Any | None:
    """Recover a bonded RDKit molecule from a pose PDBQT via Meeko."""
    try:
        from meeko import PDBQTMolecule, RDKitMolCreate
    except ImportError:
        return None
    try:
        pdbqt_mol = PDBQTMolecule(pose_pdbqt, is_dlg=False, skip_typing=True)
        mols = RDKitMolCreate.from_pdbqt_mol(pdbqt_mol)
    except Exception:
        return None
    return next((m for m in mols if m is not None), None)


def rebuild(
    *,
    fragment: dict[str, Any],
    ligand_pdbqt_path: Path,
    coords: np.ndarray,
) -> RebuiltPose | None:
    """Rebuild one pose, returning ``None`` when it cannot be done faithfully."""
    if not ligand_pdbqt_path.is_file():
        return None
    try:
        pose_pdbqt = substitute_coordinates(ligand_pdbqt_path.read_text(), coords)
    except ValueError:
        return None
    return RebuiltPose(
        fragment_id=str(fragment.get("fragment_id")),
        pdbqt=pose_pdbqt,
        mol=to_rdkit(pose_pdbqt),
        inter=fragment.get("inter"),
        ligand_efficiency=fragment.get("ligand_efficiency"),
        subpocket=fragment.get("subpocket"),
    )


def write_sdf(path: Path, poses: list[RebuiltPose]) -> int:
    """Write rebuilt poses as a bonded multi-molecule SDF."""
    from rdkit import Chem

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".sdf.tmp")
    written = 0
    writer = Chem.SDWriter(str(tmp))
    try:
        for pose in poses:
            if pose.mol is None:
                continue
            mol = Chem.Mol(pose.mol)
            mol.SetProp("_Name", pose.fragment_id)
            if pose.inter is not None:
                mol.SetProp("inter_kcal_per_mol", str(pose.inter))
            if pose.ligand_efficiency is not None:
                mol.SetProp("ligand_efficiency", str(pose.ligand_efficiency))
            if pose.subpocket is not None:
                mol.SetProp("subpocket", str(pose.subpocket))
            mol.SetProp(
                "note",
                "Docked pose. The set score is a ranking signal, not a "
                "predicted affinity.",
            )
            writer.write(mol)
            written += 1
    finally:
        writer.close()
    if written:
        tmp.replace(path)
    else:
        tmp.unlink(missing_ok=True)
    return written
