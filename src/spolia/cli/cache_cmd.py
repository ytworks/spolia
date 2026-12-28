"""``spolia cache`` -- inspect and reclaim the workdir's caches.

``clear`` is the dangerous one, so it is the most guarded: it names exactly
what would go, refuses without ``--yes``, and refuses outright to touch the
docking cache unless that stage is named, because a pose cache can represent
hours of compute that cannot be recovered by re-running quickly.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import Counts, Envelope, Status

#: Stage name -> the directories and files it owns.
STAGE_PATHS: dict[str, tuple[str, ...]] = {
    "library": ("library",),
    "ligands": ("cache/ligands",),
    "receptors": ("cache/receptors",),
    "poses": ("db/spolia.sqlite",),
    "derived": ("derived",),
    "results": ("results",),
    "reports": ("reports",),
    "logs": ("logs", ".spolia/runs"),
}
#: Clearing these throws away expensive work, so they need to be named.
EXPENSIVE = frozenset({"poses", "receptors", "ligands"})


def _size(path: Path) -> tuple[int, int]:
    """``(bytes, files)`` for a file or a directory tree."""
    if path.is_file():
        return path.stat().st_size, 1
    if not path.is_dir():
        return 0, 0
    total = count = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
            count += 1
    return total, count


def _survey(ctx: Ctx) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for stage, rels in STAGE_PATHS.items():
        total = files = 0
        present: list[str] = []
        for rel in rels:
            path = ctx.workdir.root / rel
            size, n = _size(path)
            total += size
            files += n
            if n:
                present.append(str(path))
        out[stage] = {
            "bytes": total,
            "mib": round(total / 2**20, 2),
            "files": files,
            "paths": present,
            "expensive_to_rebuild": stage in EXPENSIVE,
        }
    return out


def ls_body(ctx: Ctx) -> Envelope:
    env = ctx.envelope()
    survey = _survey(ctx)
    env.result = {
        "workdir": str(ctx.workdir.root),
        "initialized": ctx.workdir.is_initialized,
        "stages": survey,
        "total_bytes": sum(v["bytes"] for v in survey.values()),
        "total_mib": round(sum(v["bytes"] for v in survey.values()) / 2**20, 2),
    }
    return env


def stats_body(ctx: Ctx) -> Envelope:
    from spolia.core import db

    env = ctx.envelope()
    survey = _survey(ctx)
    counts: dict[str, Any] = {}
    path = ctx.workdir.db
    con = db.reader(path, snapshot=ctx.dry_run)
    if con is not None:
        try:
            for table in ("docks", "poses", "runs"):
                counts[table] = int(
                    con.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
                )
            by_status = {
                r["status"]: r["n"]
                for r in con.execute(
                    "SELECT status, COUNT(*) AS n FROM docks GROUP BY status"
                )
            }
            counts["docks_by_status"] = by_status
            wall = con.execute(
                "SELECT SUM(wall_s) AS s FROM docks WHERE wall_s IS NOT NULL"
            ).fetchone()["s"]
            counts["docking_seconds_cached"] = round(float(wall or 0.0), 1)
        finally:
            con.close()
    env.result = {
        "workdir": str(ctx.workdir.root),
        "stages": survey,
        "database": counts,
        # The number that makes "should I clear this?" answerable.
        "note": (
            "docking_seconds_cached is the single-core compute the pose cache "
            "represents; clearing it means spending that again."
        ),
    }
    return env


def gc_body(ctx: Ctx, *, older_than_days: float) -> Envelope:
    """Remove derived views, reports and logs older than a cutoff.

    Only ever touches regenerable artifacts: derived numeric views, reports and
    logs. The pose cache is never a garbage-collection target, because losing
    it costs real compute.
    """
    import time

    env = ctx.envelope()
    cutoff = time.time() - older_than_days * 86400
    candidates: list[tuple[Path, int]] = []
    for stage in ("derived", "reports", "logs"):
        for rel in STAGE_PATHS[stage]:
            root = ctx.workdir.root / rel
            if not root.is_dir():
                continue
            for child in sorted(root.iterdir()):
                if child.stat().st_mtime < cutoff:
                    size, _ = _size(child)
                    candidates.append((child, size))

    reclaim = sum(size for _, size in candidates)
    payload = {
        "older_than_days": older_than_days,
        "candidates": [
            {"path": str(p), "mib": round(size / 2**20, 2)} for p, size in candidates
        ],
        "reclaimable_mib": round(reclaim / 2**20, 2),
        "never_collected": ["poses", "ligands", "receptors", "library", "results"],
    }
    if ctx.dry_run or not candidates:
        env.result = {**payload, "removed": 0, "dry_run": ctx.dry_run}
        if not candidates:
            env.status = Status.NOOP
        return env

    removed = 0
    for path, _ in candidates:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
        removed += 1
    env.counts = Counts(total=len(candidates), done=removed)
    env.result = {**payload, "removed": removed, "dry_run": False}
    return env


def clear_body(ctx: Ctx, *, stages: list[str]) -> Envelope:
    from spolia.core.errors import DestructiveConfirmationRequired, InvalidArgument

    env = ctx.envelope()
    if not stages:
        raise InvalidArgument(
            "cache clear needs at least one --stage.",
            details={"stages": sorted(STAGE_PATHS)},
            hint=(
                "Name what to clear, e.g. `--stage reports --stage derived`. "
                "See what exists first with: spolia cache ls --json"
            ),
        )
    unknown = [s for s in stages if s not in STAGE_PATHS]
    if unknown:
        raise InvalidArgument(
            f"Unknown cache stage(s): {', '.join(unknown)}.",
            details={"unknown": unknown, "stages": sorted(STAGE_PATHS)},
        )

    survey = _survey(ctx)
    targets = [s for s in stages if survey[s]["files"]]
    expensive = [s for s in targets if s in EXPENSIVE]
    reclaim = sum(survey[s]["bytes"] for s in targets)

    payload = {
        "stages": stages,
        "would_remove": {s: survey[s] for s in targets},
        "reclaimable_mib": round(reclaim / 2**20, 2),
    }
    if ctx.dry_run:
        env.result = {**payload, "dry_run": True, "removed": []}
        return env
    if not targets:
        env.status = Status.NOOP
        env.result = {**payload, "removed": []}
        return env

    if expensive and not ctx.yes:
        hours = 0.0
        if "poses" in expensive:
            stats = stats_body(ctx).result or {}
            hours = (stats.get("database", {}).get("docking_seconds_cached") or 0) / 3600
        raise DestructiveConfirmationRequired(
            f"Clearing {', '.join(expensive)} discards work that must be "
            f"recomputed"
            + (f" (about {hours:.2f} core-hours of docking)" if hours else "")
            + ".",
            details={
                "expensive_stages": expensive,
                "reclaimable_mib": payload["reclaimable_mib"],
                "docking_core_hours": round(hours, 3),
            },
            hint=(
                "Re-run with --yes if that is genuinely intended. To preview "
                "without deleting, add --dry-run. Reports and derived views are "
                "cheap to rebuild and can be cleared without --yes."
            ),
        )

    removed: list[str] = []
    for stage in targets:
        for rel in STAGE_PATHS[stage]:
            path = ctx.workdir.root / rel
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
                removed.append(str(path))
            elif path.is_file():
                path.unlink(missing_ok=True)
                removed.append(str(path))
    env.counts = Counts(total=len(targets), done=len(removed))
    env.result = {**payload, "removed": removed}
    env.suggest("spolia status --json", "See which stages now need re-running.")
    return env


def migrate_body(ctx: Ctx) -> Envelope:
    """Bring a workdir up to the current format.

    Exists because the SCHEMA_MISMATCH hint names it, and a hint that points at
    a command which does not exist is worse than no hint.
    """
    from spolia.core import db
    from spolia.core.paths import WORKDIR_FORMAT_VERSION

    env = ctx.envelope()
    found = ctx.workdir.read_format_version()
    actions: list[str] = []

    if found is None:
        env.status = Status.NOOP
        env.result = {
            "workdir": str(ctx.workdir.root),
            "workdir_format": None,
            "expected": WORKDIR_FORMAT_VERSION,
            "actions": [],
            "note": "This directory is not a spolia workdir; nothing to migrate.",
        }
        return env

    db_version: int | None = None
    upgrade_db = False
    con = db.reader(ctx.workdir.db, snapshot=ctx.dry_run)
    if con is not None:
        # Reading, under --dry-run and otherwise: a writable connection
        # applies the schema and checkpoints on close, which is a change to
        # the workdir. Either way the read refuses a database written by a
        # newer spolia, so the preview and the real run agree.
        try:
            row = con.execute(
                "SELECT value FROM meta WHERE key='schema_version'"
            ).fetchone()
            db_version = int(row["value"]) if row else None
            upgrade_db = db_version != db.SCHEMA_VERSION
        finally:
            con.close()
        if upgrade_db:
            actions.append(f"database schema {db_version} -> {db.SCHEMA_VERSION}")
            if not ctx.dry_run:
                db.connect(ctx.workdir.db).close()
                db_version = db.SCHEMA_VERSION
        else:
            actions.append(f"database schema verified at version {db_version}")
    elif ctx.workdir.db.exists():
        upgrade_db = True
        # A file that is not a database yet -- what an interrupted first write
        # leaves behind. The real run initializes it; the preview says so and
        # leaves the file exactly as it found it.
        if ctx.dry_run:
            actions.append(
                f"database schema would be initialized at version {db.SCHEMA_VERSION}"
            )
        else:
            db.connect(ctx.workdir.db).close()
            db_version = db.SCHEMA_VERSION
            actions.append(f"database schema initialized at version {db_version}")

    if found != WORKDIR_FORMAT_VERSION:
        # Under --dry-run the migration is described, not performed: writing
        # the new version here made the *next*, real run believe the workdir
        # had already been migrated.
        if not ctx.dry_run:
            ctx.workdir.version_file.write_text(WORKDIR_FORMAT_VERSION + "\n")
        actions.append(f"workdir format {found} -> {WORKDIR_FORMAT_VERSION}")
    elif not upgrade_db:
        env.status = Status.NOOP

    env.result = {
        "workdir": str(ctx.workdir.root),
        "workdir_format": WORKDIR_FORMAT_VERSION,
        "previous_format": found,
        "database_schema": db_version,
        "actions": actions,
    }
    return env
