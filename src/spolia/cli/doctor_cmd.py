"""``spolia doctor`` -- the canonical "is my setup right" call.

Checks everything that otherwise fails late and confusingly: a missing vina
binary, bindings that will not import, oversubscription against a cgroup quota,
unpinned OpenMP threads, an unwritable workdir, and -- importantly -- whether
SQLite WAL works on this filesystem, since NFS does not and that is worth
catching before hour nine of a docking run.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import Envelope, Status
from spolia.core.exitcodes import Exit
from spolia.core.parallel import THREAD_PINS, affinity_cpus, cgroup_quota, resolve_jobs
from spolia.core.provenance import (
    INFO_PACKAGES,
    KEY_PACKAGES,
    bindings_available,
    package_version,
    vina_binary,
    vina_binary_version,
)


def _wal_works(directory: Path) -> tuple[bool, str | None]:
    """Probe whether SQLite WAL works on the workdir's filesystem.

    WAL silently degrades on some network filesystems, which would surface as a
    corrupt pose cache hours into a docking run. Probes an ephemeral directory
    inside the target and leaves nothing behind: ``doctor`` is a diagnostic and
    must never initialize a project.
    """
    target = directory if directory.is_dir() else directory.parent
    if not target.is_dir():
        return False, f"neither {directory} nor its parent exists"
    try:
        with tempfile.TemporaryDirectory(dir=target, prefix=".spolia-probe-") as tmp:
            db = Path(tmp) / "probe.sqlite"
            con = sqlite3.connect(db)
            try:
                mode = con.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                con.execute("CREATE TABLE t (x INTEGER)")
                con.execute("INSERT INTO t VALUES (1)")
                con.commit()
            finally:
                con.close()
            if str(mode).lower() != "wal":
                return False, f"journal_mode came back as {mode!r}, not 'wal'"
        return True, None
    except (OSError, sqlite3.Error) as exc:
        return False, str(exc)


def body(ctx: Ctx) -> Envelope:
    env = ctx.envelope()
    checks: dict[str, Any] = {}
    problems: list[str] = []

    # --- docking backends ---
    exe = vina_binary(ctx.config.dock.vina_bin)
    checks["vina"] = {
        "ok": bool(exe) or bindings_available(),
        "binary_path": exe,
        "binary_version": vina_binary_version(ctx.config.dock.vina_bin) if exe else None,
        "bindings_importable": bindings_available(),
        "package_version": package_version("vina"),
        "configured_engine": ctx.config.dock.engine,
    }
    if not checks["vina"]["ok"]:
        problems.append("no usable vina backend (neither binary nor python bindings)")
    elif ctx.config.dock.engine == "bindings" and not bindings_available():
        problems.append("engine=bindings but the vina python bindings do not import")
    elif ctx.config.dock.engine == "binary" and not exe:
        problems.append("engine=binary but no vina executable is on PATH")

    # --- python packages ---
    pkgs = {}
    for name in KEY_PACKAGES + INFO_PACKAGES:
        pkgs[name] = package_version(name)
    checks["packages"] = pkgs
    missing_chem = [n for n in ("rdkit", "meeko") if not pkgs.get(n)]
    if missing_chem:
        problems.append(
            f"missing chemistry dependencies: {', '.join(missing_chem)} "
            f"(pip install 'spolia[chem]')"
        )

    # --- cpu / threading ---
    quota = cgroup_quota()
    jobs = resolve_jobs(ctx.config.project.jobs)
    unpinned = [k for k, v in THREAD_PINS.items() if os.environ.get(k) not in (v,)]
    checks["cpu"] = {
        "affinity_cpus": affinity_cpus(),
        "cgroup_quota": quota,
        "resolved_jobs": jobs,
        "configured_jobs": ctx.config.project.jobs,
        "thread_pins_unset": unpinned,
    }
    if unpinned:
        problems.append(
            f"thread pins unset ({', '.join(unpinned)}): each docking worker may "
            f"spawn its own OpenMP/BLAS pool, which oversubscribes the machine "
            f"and makes docking slower than a lower --jobs would be"
        )
    if quota is not None and jobs > int(quota):
        problems.append(f"jobs={jobs} exceeds the cgroup quota of {int(quota)}")

    # --- workdir ---
    root = ctx.workdir.root
    writable = os.access(root if root.exists() else root.parent, os.W_OK)
    usage = shutil.disk_usage(root if root.exists() else root.parent)
    wal_ok, wal_err = _wal_works(root)
    checks["workdir"] = {
        "path": str(root),
        "exists": root.exists(),
        "initialized": ctx.workdir.is_initialized,
        "writable": writable,
        "free_bytes": usage.free,
        "free_gib": round(usage.free / 2**30, 2),
        "sqlite_wal_ok": wal_ok,
        "sqlite_wal_error": wal_err,
    }
    if not writable:
        problems.append(f"workdir is not writable by uid {os.getuid()}: {root}")
    if not wal_ok:
        problems.append(
            f"SQLite WAL does not work in the workdir ({wal_err}); a network "
            f"filesystem cannot host the pose cache"
        )
    if usage.free < 2 * 2**30:
        problems.append(f"only {round(usage.free / 2**30, 2)} GiB free in the workdir")

    env.result = {"ok": not problems, "checks": checks, "problems": problems}
    if problems:
        env.status = Status.PARTIAL
        env.exit_code = Exit.EXTERNAL_TOOL
        hints = {
            "thread pins unset": (
                "Export "
                + " ".join(f"{k}={v}" for k, v in THREAD_PINS.items())
                + " before running spolia, or use the spolia container, which "
                "bakes these in."
            ),
            "no usable vina": (
                "Install a backend: pip install 'spolia[vina]' for the python "
                "bindings, or put a vina executable on PATH and pass "
                "--engine binary."
            ),
            "missing chemistry": "Run: pip install 'spolia[chem]'",
            "exceeds the cgroup quota": (
                "Pass --jobs 0 to auto-size against the quota, or set it at or "
                "below the quota shown in result.checks.cpu.cgroup_quota."
            ),
            "SQLite WAL does not work": (
                "Point --workdir at a local filesystem; a network mount cannot "
                "host the pose cache."
            ),
            "free in the workdir": (
                "Free disk space, or point --workdir at a larger filesystem. "
                "Expect roughly 30 MB plus pose storage per thousand fragments."
            ),
        }
        for p in problems:
            hint = next(
                (v for k, v in hints.items() if k in p),
                "See result.checks for the raw values.",
            )
            env.warn("DOCTOR_PROBLEM", p, hint)
        env.suggest(
            "spolia doctor --json",
            "Re-check after fixing the problems listed in result.problems.",
        )
    else:
        env.suggest(
            "spolia status --json", "Environment is healthy; inspect project state."
        )
    return env
