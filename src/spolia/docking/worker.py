"""Docking worker.

The parent builds the maps once. A worker validates the primary maps on startup
and loads them again for each ligand because Vina accepts a seed only at
construction. The optional Vinardo engine only scores fixed coordinates, so
one instance can serve the entire worker.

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
from multiprocessing.connection import Connection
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

    @property
    def seed(self) -> int:
        # Zero tells Vina to choose a random seed.
        return derive_seed("dock.v1", self.run_salt, self.ligand_key) or 1


@dataclass(slots=True)
class WorkerConfig:
    maps_prefix: str
    scoring: str = "vina"
    exhaustiveness: int = 16
    num_modes: int = 20
    energy_range: float = 5.0
    min_rmsd: float = 1.0
    vinardo_maps_prefix: str | None = None
    box_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    box_size: tuple[float, float, float] = (0.0, 0.0, 0.0)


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
    """A worker bound to one receptor and box."""

    def __init__(self, cfg: WorkerConfig) -> None:
        from vina import Vina

        self.cfg = cfg
        self._vina_cls = Vina
        # A bad prefix is an initialization error even in consensus mode.
        probe = Vina(sf_name=cfg.scoring, cpu=1, seed=1, verbosity=0)
        probe.load_maps(cfg.maps_prefix)
        self._vinardo: Any = None
        if cfg.vinardo_maps_prefix is not None:
            self._vinardo = Vina(sf_name="vinardo", cpu=1, seed=1, verbosity=0)
            self._vinardo.load_maps(cfg.vinardo_maps_prefix)

    def dock(self, task: DockTask) -> DockResult:
        cfg = self.cfg
        seed = task.seed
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
            poses = self._build_poses(energies, coords, atom_types, mask, text)
        except Exception as exc:
            return DockResult(
                fragment_id=task.fragment_id,
                dock_key=task.dock_key,
                status="fail_dock",
                wall_s=round(time.perf_counter() - start, 3),
                seed=seed,
                error=f"{type(exc).__name__}: {exc}",
            )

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
            best_vinardo=(
                min(p["vinardo"] for p in poses) if self._vinardo is not None else None
            ),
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
        """Score all docked coordinates. A partial consensus is not cacheable."""
        from spolia.chem.pdbqt import substitute_coordinates

        for index, pose in enumerate(poses):
            try:
                coords = decode_coords(pose["coords"], pose["n_atoms"])
                posed = substitute_coordinates(pdbqt_text, coords)
                self._vinardo.set_ligand_from_string(posed)
                # score()[1] is the intermolecular term, as in energies().
                value = float(self._vinardo.score()[1])
                if not np.isfinite(value):
                    raise ValueError("non-finite intermolecular score")
                pose["vinardo"] = value
            except Exception as exc:
                raise ValueError(
                    f"Vinardo rescoring failed for mode {pose.get('mode_index', index)}: {exc}"
                ) from exc


def worker_main(cfg: WorkerConfig, channel: Connection) -> None:
    """A private connection identifies this worker, even after a respawn."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with channel:
        try:
            docker = Docker(cfg)
        except Exception as exc:
            channel.send(("init_failed", 0, f"{type(exc).__name__}: {exc}"))
            return
        channel.send(("ready", 0, None))
        while True:
            try:
                attempt, task = channel.recv()
            except EOFError:
                return
            channel.send(("result", attempt, docker.dock(task)))
