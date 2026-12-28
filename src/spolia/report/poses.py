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

from spolia.chem.pdbqt import substitute_coordinates
from spolia.core.atomic import atomic_path


@dataclass(slots=True)
class RebuiltPose:
    fragment_id: str
    pdbqt: str
    mol: Any | None
    properties: dict[str, str]


def sdf_properties(fragment: dict[str, Any]) -> dict[str, str]:
    """Use identical scoring tags for bonded and coordinates-only exports."""
    fields = {
        "score_fn": fragment.get("score_fn"),
        "quality_method": fragment.get("quality_method"),
        "quality": fragment.get("quality"),
        "inter_kcal_per_mol": fragment.get("inter"),
        "vinardo_kcal_per_mol": fragment.get("vinardo"),
        "ligand_efficiency": fragment.get("ligand_efficiency"),
        "vina_ligand_efficiency": fragment.get("vina_ligand_efficiency"),
        "vinardo_ligand_efficiency": fragment.get("vinardo_ligand_efficiency"),
        "subpocket": fragment.get("subpocket"),
    }
    return {key: str(value) for key, value in fields.items() if value is not None}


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
        properties=sdf_properties(fragment),
    )


def write_sdf(path: Path, poses: list[RebuiltPose]) -> int:
    """Write rebuilt poses as a bonded multi-molecule SDF."""
    from rdkit import Chem

    if not any(pose.mol is not None for pose in poses):
        return 0
    written = 0
    with atomic_path(path) as tmp, Chem.SDWriter(str(tmp)) as writer:
        for pose in poses:
            if pose.mol is None:
                continue
            mol = Chem.Mol(pose.mol)
            mol.SetProp("_Name", pose.fragment_id)
            for key, value in pose.properties.items():
                mol.SetProp(key, value)
            mol.SetProp(
                "note",
                "Docked pose. The set score is a ranking signal, not a "
                "predicted affinity.",
            )
            writer.write(mol)
            written += 1
    return written
