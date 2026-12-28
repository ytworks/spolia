"""Workdir layout.

This is the *only* module that constructs paths inside a workdir. Every other
module asks it, so the on-disk layout can change in one place.

Layout::

    <workdir>/spolia.toml
      .spolia/{version, lock, runs/<run_id>/{params.json, envelope.json, pid}}
      db/{spolia.sqlite, optuna.sqlite}
      library/<name>/{manifest.csv, manifest.json, rejects.csv}
      cache/ligands/<lk0:2>/<ligand_key>.pdbqt
      cache/receptors/<receptor_key>/{clean.pdb, receptor.pdbqt, flex.pdbqt, maps/, meta.json}
      derived/<shortlist_key>/{coords.f32.npy, offsets.u32.npy, conflict.bits, masks.npz}
      results/select/<select_key>/{study.json, sets.json}
      reports/<run_id>/{report.json, report.md, report.html, best_sets.sdf, poses/}
      logs/<run_id>.log

The durable store is the single SQLite file; ``derived/`` holds throwaway
numeric views, so Stage B parameters never couple to the durable cache.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spolia.core.hashing import short

#: Bumped when the on-disk layout changes incompatibly.
WORKDIR_FORMAT_VERSION = "1"

_SHORT_KEY = re.compile(r"[0-9a-f]{16}")
_FULL_KEY = re.compile(r"blake2b:[0-9a-f]{32}")


@dataclass(frozen=True, slots=True)
class Workdir:
    """Resolved paths for one project directory."""

    root: Path

    @classmethod
    def resolve(cls, root: str | Path) -> Workdir:
        return cls(root=Path(root).expanduser().resolve())

    # --- top level ---
    @property
    def config_file(self) -> Path:
        return self.root / "spolia.toml"

    @property
    def meta_dir(self) -> Path:
        return self.root / ".spolia"

    @property
    def version_file(self) -> Path:
        return self.meta_dir / "version"

    @property
    def lock_file(self) -> Path:
        return self.meta_dir / "lock"

    @property
    def runs_dir(self) -> Path:
        return self.meta_dir / "runs"

    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    # --- database ---
    @property
    def db_dir(self) -> Path:
        return self.root / "db"

    @property
    def db(self) -> Path:
        return self.db_dir / "spolia.sqlite"

    @property
    def optuna_db(self) -> Path:
        return self.db_dir / "optuna.sqlite"

    # --- library ---
    def library_dir(self, name: str) -> Path:
        return self.root / "library" / name

    def library_manifest(self, name: str) -> Path:
        return self.library_dir(name) / "manifest.csv"

    def library_meta(self, name: str) -> Path:
        return self.library_dir(name) / "manifest.json"

    def library_rejects(self, name: str) -> Path:
        return self.library_dir(name) / "rejects.csv"

    # --- caches ---
    @property
    def ligand_cache(self) -> Path:
        return self.root / "cache" / "ligands"

    def ligand_pdbqt(self, ligand_key: str) -> Path:
        """Sharded two levels deep to keep directory sizes sane."""
        h = short(ligand_key)
        return self.ligand_cache / h[:2] / f"{h}.pdbqt"

    @property
    def receptor_cache(self) -> Path:
        return self.root / "cache" / "receptors"

    def receptor_dir(self, receptor_key: str, box_key: str) -> Path:
        """Keyed by receptor *and* box.

        The PDBQT can genuinely depend on the box -- Meeko's
        ``--delete_bad_res_from_box_radius`` decides what to drop relative to
        it -- and keying on the receptor alone would let one box's output
        silently overwrite another's.
        """
        return self.receptor_cache / short(receptor_key) / short(box_key)

    def receptor_pdbqt(self, receptor_key: str, box_key: str) -> Path:
        return self.receptor_dir(receptor_key, box_key) / "receptor.pdbqt"

    def receptor_clean_pdb(self, receptor_key: str, box_key: str) -> Path:
        return self.receptor_dir(receptor_key, box_key) / "clean.pdb"

    def receptor_flex_pdbqt(self, receptor_key: str, box_key: str) -> Path:
        return self.receptor_dir(receptor_key, box_key) / "receptor_flex.pdbqt"

    def receptor_meta(self, receptor_key: str, box_key: str) -> Path:
        return self.receptor_dir(receptor_key, box_key) / "meta.json"

    def maps_dir(self, receptor_key: str, box_key: str, score_fn: str = "vina") -> Path:
        """Grids are per scoring function.

        Vina and Vinardo grids are different numbers in identically named
        files. Sharing one directory meant a Vinardo run found the Vina grids
        already present, skipped generation, and scored with the wrong ones.
        """
        return self.receptor_dir(receptor_key, box_key) / "maps" / score_fn

    def maps_prefix(
        self, receptor_key: str, box_key: str, score_fn: str = "vina"
    ) -> Path:
        return self.maps_dir(receptor_key, box_key, score_fn) / "receptor"

    def iter_prepared_receptors(self) -> list[Path]:
        """Every prepared (receptor, box) directory holding a PDBQT."""
        if not self.receptor_cache.is_dir():
            return []
        return sorted(
            d
            for rec in self.receptor_cache.iterdir()
            if rec.is_dir()
            for d in rec.iterdir()
            if d.is_dir() and (d / "receptor.pdbqt").is_file()
        )

    # --- derived numeric views (throwaway) ---
    def derived_dir(self, shortlist_key: str) -> Path:
        return self.root / "derived" / short(shortlist_key)

    # --- results ---
    def subpockets_file(self, key: str) -> Path:
        return self.root / "results" / "subpockets" / f"{short(key)}.json"

    def select_dir(self, select_key: str) -> Path:
        return self.root / "results" / "select" / short(select_key)

    def selection_files(self, name: str) -> list[Path]:
        """Saved selection artifacts, newest first with a deterministic tie break."""
        root = self.root / "results" / "select"
        return sorted(
            (
                p
                for p in root.glob(f"*/{name}")
                if _SHORT_KEY.fullmatch(p.parent.name) and p.is_file()
            ),
            key=lambda p: (p.stat().st_mtime_ns, p.parent.name),
            reverse=True,
        )

    def read_selection(
        self, key: str, *, allow_legacy: bool = False
    ) -> dict[str, Any] | None:
        """Read and validate the selection in its abbreviated cache directory.

        Older files can be reused for the computed current key. A caller
        explicitly providing a full key requires proof of all its digits.
        """
        from spolia.core.errors import StageNotReady

        full = _FULL_KEY.fullmatch(key) is not None
        if not full and not _SHORT_KEY.fullmatch(key):
            return None
        path = self.select_dir(key) / "sets.json"
        try:
            payload = json.loads(path.read_text())
            if not isinstance(payload, dict) or not isinstance(payload.get("sets"), list):
                raise ValueError("missing selection sets")
        except FileNotFoundError:
            return None
        except (OSError, ValueError, RecursionError) as exc:
            raise StageNotReady(
                "The saved selection is unreadable.",
                details={"select_key": key, "sets_file": str(path)},
                hint="Inspect spolia status --json and restore the saved selection.",
            ) from exc

        if "select_key" not in payload:
            if full and not allow_legacy:
                raise StageNotReady(
                    "This older selection has no recorded full key.",
                    details={"select_key": key, "sets_file": str(path)},
                    hint=f"Use --select-key {path.parent.name} to identify this selection by its directory.",
                )
            return payload

        recorded = payload["select_key"]
        if (
            not isinstance(recorded, str)
            or not _FULL_KEY.fullmatch(recorded)
            or short(recorded) != path.parent.name
            or (full and recorded != key)
        ):
            raise StageNotReady(
                "The stored selection key does not match the requested key or directory.",
                details={
                    "select_key": key,
                    "stored_key": recorded,
                    "sets_file": str(path),
                },
                hint="Use spolia select ls --json to find a saved selection key.",
            )
        return payload

    def report_dir(self, run_id: str) -> Path:
        return self.root / "reports" / run_id

    # --- logs ---
    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    def log_file(self, run_id: str) -> Path:
        return self.logs_dir / f"{run_id}.log"

    # --- helpers ---
    @property
    def is_initialized(self) -> bool:
        return self.version_file.is_file()

    def all_dirs(self) -> tuple[Path, ...]:
        """Directories created by ``ensure``; nothing outside this tuple."""
        return (
            self.meta_dir,
            self.runs_dir,
            self.db_dir,
            self.root / "library",
            self.ligand_cache,
            self.receptor_cache,
            self.root / "derived",
            self.root / "results",
            self.root / "reports",
            self.logs_dir,
        )

    def ensure(self) -> Workdir:
        """Create the layout. Never called under ``--dry-run``."""
        for d in self.all_dirs():
            d.mkdir(parents=True, exist_ok=True)
        if not self.version_file.exists():
            self.version_file.write_text(WORKDIR_FORMAT_VERSION + "\n")
        return self

    def read_format_version(self) -> str | None:
        if not self.version_file.is_file():
            return None
        return self.version_file.read_text().strip() or None
