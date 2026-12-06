"""Affinity map precomputation.

Vina maps depend only on the receptor and the box, not on ligand atom types, so
they are computed once in the parent and loaded by every worker. Measured on
the fixture box: 2.9s to compute and write 20 files / 29 MiB, 0.57s to load.

The saving is per *worker*, but the real value is that every pose is then
scored against byte-identical maps, which is a reproducibility property.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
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


def _marker(prefix: Path) -> Path:
    return prefix.parent / f"{prefix.name}.complete.json"


def existing(prefix: Path) -> MapSet | None:
    """A reusable map set, or None.

    A set counts as reusable only once a completion marker names every file
    that belongs to it. One ``.map`` file on disk is not evidence of a usable
    grid: a process killed mid-write, or a second shard generating into the
    same directory, leaves a partial set behind, and Vina will happily load it
    and dock against a grid with holes in it.
    """
    parent = prefix.parent
    if not parent.is_dir():
        return None
    marker = _marker(prefix)
    if not marker.is_file():
        return None
    try:
        recorded = json.loads(marker.read_text())
        names = [str(n) for n in recorded["files"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    files = [parent / name for name in names]
    if not files or not all(f.is_file() for f in files):
        return None
    return MapSet(
        prefix=str(prefix),
        files=len(files),
        bytes=sum(f.stat().st_size for f in files),
    )


@contextmanager
def _publication_lock(prefix: Path) -> Iterator[None]:
    """Serialize publication of one prefix across processes.

    Two rebuilds of the same grids interleave otherwise: one would retract the
    marker between the other publishing it and reading it back, so a process
    whose own write had succeeded reported failure. The whole
    retract-move-publish-verify sequence happens under this lock.
    """
    prefix.parent.mkdir(parents=True, exist_ok=True)
    lock_path = prefix.parent / f"{prefix.name}.publish.lock"
    handle = lock_path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _publish(prefix: Path) -> MapSet | None:
    """Record which files make up a finished set, then return it.

    The caller holds the publication lock.
    """
    parent = prefix.parent
    files = sorted(f.name for f in parent.glob(f"{prefix.name}.*.map"))
    if not files:
        return None
    marker = _marker(prefix)
    # Per process: two rebuilds publishing the same prefix shared this name,
    # and one replaced the file the other was about to move.
    tmp = marker.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps({"files": files}, separators=(",", ":")))
    tmp.replace(marker)
    return existing(prefix)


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
    # Generate into a staging directory and publish by moving the finished
    # files into place. Writing over the live set and republishing afterwards
    # left the old completion marker standing over half-written maps, so an
    # interrupted --force rebuild handed the next run a set containing a
    # zero-byte grid. While staging is in progress a reader sees either the
    # previous complete set or none at all.
    staging = prefix.parent / f".staging-{os.getpid()}"
    # write_maps raises an uncaught C++ file_error that aborts the whole
    # process if the directory is missing, so create it first.
    staging.mkdir(parents=True, exist_ok=True)
    staged_prefix = staging / prefix.name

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
        v.write_maps(map_prefix_filename=str(staged_prefix), overwrite=True)
    except Exception as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise ExternalToolFailed(
            f"Vina could not write affinity maps to {prefix}: {exc}",
            details={"prefix": str(prefix), "center": list(center), "size": list(size)},
            hint=(
                "Check that the workdir is writable and has room for ~30 MiB of "
                "maps. Verify with: spolia doctor --json"
            ),
        ) from exc

    staged = sorted(staging.glob(f"{prefix.name}.*.map"))
    if not staged:
        shutil.rmtree(staging, ignore_errors=True)
        raise ExternalToolFailed(
            f"Vina reported success but wrote no maps to {prefix}.",
            details={"prefix": str(prefix)},
            hint="Run spolia doctor --json; this usually means a full disk.",
        )
    try:
        # Under the lock, and as one sequence: the marker is removed first so
        # no reader can pair it with a partly replaced set, goes back last
        # after every file is in place, and is read back before another
        # publisher can retract it.
        with _publication_lock(prefix):
            marker = _marker(prefix)
            marker.unlink(missing_ok=True)
            for src in staged:
                src.replace(prefix.parent / src.name)
            found = _publish(prefix)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if found is None:
        raise ExternalToolFailed(
            f"Maps were written to {prefix} but could not be published.",
            details={"prefix": str(prefix)},
            hint="Run spolia doctor --json; this usually means a full disk.",
        )
    return found
