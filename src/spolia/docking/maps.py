"""Affinity map precomputation.

Vina maps depend only on the receptor and the box, not on ligand atom types, so
they are computed once in the parent and loaded by every worker. Measured on
the fixture box: 2.9s to compute and write 20 files / 29 MiB, 0.57s to load.

The saving is per *worker*, but the real value is that every pose is then
scored against byte-identical maps, which is a reproducibility property.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from spolia.core.errors import DependencyMissing, ExternalToolFailed


@dataclass(frozen=True, slots=True)
class MapSet:
    prefix: str
    files: int
    bytes: int

    @property
    def bytes_per_worker(self) -> int:
        """Maps are resident per worker, so memory scales with --jobs."""
        return self.bytes


def require_vina() -> type:
    try:
        from vina import Vina
    except ImportError as exc:
        raise DependencyMissing(
            "The AutoDock Vina python bindings are required for --engine bindings.",
            details={"package": "vina", "extra": "vina"},
            hint=(
                "Install with: pip install 'spolia[vina]'  (or use the spolia "
                "container, which bundles it). Diagnose with: spolia doctor --json"
            ),
        ) from exc
    return Vina


def existing(prefix: Path) -> MapSet | None:
    parent = prefix.parent
    if not parent.is_dir():
        return None
    files = sorted(parent.glob(f"{prefix.name}.*.map"))
    if not files:
        return None
    return MapSet(
        prefix=str(prefix),
        files=len(files),
        bytes=sum(f.stat().st_size for f in files),
    )


def build(
    *,
    receptor_pdbqt: Path,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    prefix: Path,
    spacing: float = 0.375,
    scoring: str = "vina",
    force: bool = False,
) -> MapSet:
    """Compute and write affinity maps, reusing them when already present."""
    if not force and (found := existing(prefix)) is not None:
        return found

    Vina = require_vina()
    # write_maps raises an uncaught C++ file_error that aborts the whole
    # process if the directory is missing, so create it first.
    prefix.parent.mkdir(parents=True, exist_ok=True)

    v = Vina(sf_name=scoring, cpu=1, seed=0, verbosity=0)
    v.set_receptor(str(receptor_pdbqt))
    # force_even_voxels is required: write_maps refuses an odd voxel count.
    v.compute_vina_maps(
        center=list(center),
        box_size=list(size),
        spacing=spacing,
        force_even_voxels=True,
    )
    try:
        v.write_maps(map_prefix_filename=str(prefix), overwrite=True)
    except Exception as exc:
        raise ExternalToolFailed(
            f"Vina could not write affinity maps to {prefix}: {exc}",
            details={"prefix": str(prefix), "center": list(center), "size": list(size)},
            hint=(
                "Check that the workdir is writable and has room for ~30 MiB of "
                "maps. Verify with: spolia doctor --json"
            ),
        ) from exc

    found = existing(prefix)
    if found is None:
        raise ExternalToolFailed(
            f"Vina reported success but wrote no maps to {prefix}.",
            details={"prefix": str(prefix)},
            hint="Run spolia doctor --json; this usually means a full disk.",
        )
    return found
