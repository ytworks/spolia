"""Docking worker.

Runs in a child process with a long-lived engine: maps are loaded once per
worker, then many ligands are docked through ``set_ligand_from_string``.

``cpu=1`` is not negotiable. Vina with ``cpu > 1`` distributes independent Monte
Carlo runs across threads and merges them in completion order, so it is **not**
bit-reproducible even with a fixed seed. Parallelism therefore lives at the
process level, which is also the faster arrangement.

Each ligand's seed is derived from its own content hash rather than from its
position in the library, so partial re-runs, resharding and reordering all
reproduce exactly.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from spolia.core.hashing import derive_seed

#: Vina atom types that are hydrogen, excluded from heavy-atom geometry.
HYDROGEN_TYPES = frozenset({"H", "HD", "HS"})


@dataclass(slots=True)
class DockTask:
    fragment_id: str
    ligand_key: str
    dock_key: str
    pdbqt_path: str
    run_salt: str


@dataclass(slots=True)
class WorkerConfig:
    maps_prefix: str
    scoring: str = "vina"
    exhaustiveness: int = 16
    num_modes: int = 20
    energy_range: float = 5.0
    min_rmsd: float = 1.0
    rescore_vinardo: bool = False
    box_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    box_size: tuple[float, float, float] = (0.0, 0.0, 0.0)
    receptor_pdbqt: str = ""


@dataclass(slots=True)
class DockResult:
    fragment_id: str
    dock_key: str
    status: str
    wall_s: float
    seed: int
    n_modes: int = 0
    best_inter: float | None = None
    best_total: float | None = None
    best_vinardo: float | None = None
    heavy_atoms: int | None = None
    torsdof: int | None = None
    poses: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def parse_atom_types(pdbqt_text: str) -> list[str]:
    """Vina atom types in PDBQT atom order.

    ``poses(coordinates_only=True)`` returns one row per PDBQT atom, which
    includes polar hydrogens -- Meeko merges non-polar hydrogens but keeps
    polar ones. Clash counting and ligand efficiency must therefore filter by
    type rather than trust the array length.
    """
    types: list[str] = []
    for line in pdbqt_text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            types.append(line[77:79].strip() or line[76:78].strip() or "C")
    return types


def heavy_mask(atom_types: list[str]) -> np.ndarray:
    return np.array([t not in HYDROGEN_TYPES for t in atom_types], dtype=bool)


def in_box_fraction(
    coords: np.ndarray,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> float:
    """Fraction of heavy atoms inside the docking box.

    Vina will happily return a pose skimming the box edge or the protein
    surface, and those often score well, so this is the quantity the
    in-pocket hard filter uses.
    """
    if coords.size == 0 or size[0] <= 0:
        return 0.0
    lo = np.asarray(center) - np.asarray(size) / 2.0
    hi = np.asarray(center) + np.asarray(size) / 2.0
    inside = np.all((coords >= lo) & (coords <= hi), axis=1)
    return float(inside.mean())


def torsdof(pdbqt_text: str) -> int | None:
    for line in pdbqt_text.splitlines():
        if line.startswith("TORSDOF"):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def decode_coords(blob: bytes, n_atoms: int) -> np.ndarray:
    """Inverse of the stored coordinate blob."""
    return np.frombuffer(blob, dtype=np.float32).reshape(n_atoms, 3)


class Docker:
    """A reusable engine bound to one receptor and box."""

    def __init__(self, cfg: WorkerConfig) -> None:
        from vina import Vina

        self.cfg = cfg
        self._vina_cls = Vina
        self._vinardo: Any = None
        if cfg.rescore_vinardo:
            self._vinardo = Vina(sf_name="vinardo", cpu=1, seed=0, verbosity=0)
            self._vinardo.set_receptor(cfg.receptor_pdbqt)
            self._vinardo.compute_vina_maps(
                center=list(cfg.box_center), box_size=list(cfg.box_size)
            )
        else:
            # Touch the maps once so a bad prefix fails at worker start rather
            # than on the first ligand.
            probe = Vina(sf_name=cfg.scoring, cpu=1, seed=0, verbosity=0)
            probe.load_maps(cfg.maps_prefix)

    def dock(self, task: DockTask) -> DockResult:
        cfg = self.cfg
        seed = derive_seed("dock.v1", task.run_salt, task.ligand_key)
        start = time.perf_counter()
        try:
            text = Path(task.pdbqt_path).read_text()
            atom_types = parse_atom_types(text)
            mask = heavy_mask(atom_types)

            # A fresh engine per ligand, so a fixed seed gives a fixed result
            # regardless of what this worker docked before it.
            v = self._vina_cls(sf_name=cfg.scoring, cpu=1, seed=seed, verbosity=0)
            v.load_maps(cfg.maps_prefix)
            v.set_ligand_from_string(text)
            v.dock(
                exhaustiveness=cfg.exhaustiveness,
                n_poses=cfg.num_modes,
                min_rmsd=cfg.min_rmsd,
            )
            energies = v.energies(n_poses=cfg.num_modes, energy_range=cfg.energy_range)
            coords = v.poses(
                n_poses=cfg.num_modes,
                energy_range=cfg.energy_range,
                coordinates_only=True,
            )
        except Exception as exc:
            return DockResult(
                fragment_id=task.fragment_id,
                dock_key=task.dock_key,
                status="fail_dock",
                wall_s=round(time.perf_counter() - start, 3),
                seed=seed,
                error=f"{type(exc).__name__}: {exc}",
            )

        poses = self._build_poses(energies, coords, atom_types, mask, text)
        wall = round(time.perf_counter() - start, 3)
        if not poses:
            return DockResult(
                fragment_id=task.fragment_id,
                dock_key=task.dock_key,
                status="fail_dock",
                wall_s=wall,
                seed=seed,
                error="Vina returned no poses",
            )
        return DockResult(
            fragment_id=task.fragment_id,
            dock_key=task.dock_key,
            status="ok",
            wall_s=wall,
            seed=seed,
            n_modes=len(poses),
            best_inter=poses[0]["inter"],
            best_total=poses[0]["total"],
            best_vinardo=poses[0].get("vinardo"),
            heavy_atoms=int(mask.sum()),
            torsdof=torsdof(text),
            poses=poses,
        )

    def _build_poses(
        self,
        energies: np.ndarray,
        coords: np.ndarray,
        atom_types: list[str],
        mask: np.ndarray,
        pdbqt_text: str,
    ) -> list[dict[str, Any]]:
        cfg = self.cfg
        out: list[dict[str, Any]] = []
        types_csv = ",".join(atom_types)
        n = min(len(energies), len(coords))
        for i in range(n):
            xyz = np.asarray(coords[i], dtype=np.float32)
            # Defensive: if the type list and coordinate rows ever disagree,
            # treat every atom as heavy rather than mis-index.
            heavy = xyz[mask] if mask.shape[0] == xyz.shape[0] else xyz
            if heavy.size == 0:
                continue
            centroid = heavy.mean(axis=0)
            radius = float(np.linalg.norm(heavy - centroid, axis=1).max())
            row = energies[i]
            out.append(
                {
                    "mode_index": i,
                    "total": float(row[0]),
                    # Column 1 is the intermolecular term: the only one that is
                    # meaningful to add across separate ligands.
                    "inter": float(row[1]),
                    "intra": float(row[2]) if len(row) > 2 else None,
                    "torsions": float(row[3]) if len(row) > 3 else None,
                    "n_atoms": int(xyz.shape[0]),
                    "heavy_atoms": int(heavy.shape[0]),
                    "centroid": (
                        float(centroid[0]),
                        float(centroid[1]),
                        float(centroid[2]),
                    ),
                    "radius_max": radius,
                    "in_pocket": in_box_fraction(heavy, cfg.box_center, cfg.box_size),
                    "coords": xyz.tobytes(),
                    "atom_types": types_csv,
                }
            )
        if self._vinardo is not None and out:
            self._rescore_vinardo(out, pdbqt_text)
        return out

    def _rescore_vinardo(self, poses: list[dict[str, Any]], pdbqt_text: str) -> None:
        """Vinardo score for the best pose: milliseconds, and the cheapest
        available hedge against Vina's weakness below MW 300.

        The score must be taken at the pose Vina found, not at the input
        conformer the ligand file holds: scoring the input measured a position
        the search had already left, and returned nothing at all when that
        start position lay outside the box.
        """
        from spolia.chem.pdbqt import substitute_coordinates

        best = poses[0]
        try:
            coords = np.frombuffer(best["coords"], dtype=np.float32).reshape(
                int(best["n_atoms"]), 3
            )
            posed = substitute_coordinates(pdbqt_text, coords)
        except Exception:
            best["vinardo"] = None
            return
        try:
            self._vinardo.set_ligand_from_string(posed)
            scores = self._vinardo.score()
            best["vinardo"] = float(scores[1]) if len(scores) > 1 else None
        except Exception:
            best["vinardo"] = None


def worker_main(cfg_dict: dict[str, Any], task_q: Any, result_q: Any) -> None:
    """Child-process entry point.

    Announces each task before starting it so the parent knows what a worker
    was doing if it dies -- Vina's C++ layer can abort a process outright,
    which no Python exception handler can intercept.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = WorkerConfig(**cfg_dict)
    try:
        docker = Docker(cfg)
    except Exception as exc:
        result_q.put(("init_failed", f"{type(exc).__name__}: {exc}"))
        return
    result_q.put(("ready", None))
    while True:
        item = task_q.get()
        if item is None:
            return
        task = DockTask(**item)
        result_q.put(("started", task.dock_key))
        result_q.put(("result", docker.dock(task)))
