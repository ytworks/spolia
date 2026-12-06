"""``spolia dock`` -- run, status, ls, export."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import CacheInfo, Counts, Envelope, Status
from spolia.core.exitcodes import Exit
from spolia.docking.plan import KEY_PARAMS

__all__ = ["KEY_PARAMS", "run_body"]


def _resolve_receptor(ctx: Ctx) -> dict[str, Any]:
    """Pick the prepared receptor, or explain exactly what to do instead."""
    from spolia.core.errors import ReceptorAmbiguous, ReceptorNotPrepared
    from spolia.receptor.prepare import read_meta

    found: list[dict[str, Any]] = []
    for d in ctx.workdir.iter_prepared_receptors():
        meta = read_meta(d / "meta.json")
        if meta:
            found.append(meta)

    if not found:
        raise ReceptorNotPrepared(
            f"No prepared receptor in {ctx.workdir.root}.",
            details={"searched": str(ctx.workdir.receptor_cache)},
        )

    wanted = ctx.config.dock.receptor
    if wanted:
        matches = [
            m
            for m in found
            if wanted in {m.get("receptor_key"), m.get("pdb")}
            or str(m.get("receptor_key", "")).endswith(wanted)
        ]
        if not matches:
            raise ReceptorAmbiguous(
                f"No prepared receptor matches {wanted!r}.",
                details={
                    "requested": wanted,
                    "available": [
                        {"receptor_key": m.get("receptor_key"), "pdb": m.get("pdb")}
                        for m in found
                    ],
                },
            )
        found = matches

    # An explicitly configured box is a requirement, not a preference. Falling
    # back to a receptor prepared with a different box answered a question
    # about box A while the caller asked about box B, and looked successful.
    box = ctx.config.receptor.box
    if box.is_complete:
        from spolia.core.errors import ReceptorNotPrepared as _NotPrepared
        from spolia.core.hashing import box_key as make_box_key

        want_box = make_box_key(center=box.center, size=box.size)
        boxed = [m for m in found if m.get("box_key") == want_box]
        if not boxed:
            raise _NotPrepared(
                "No receptor has been prepared for the configured box.",
                details={
                    "wanted_box": {"center": list(box.center), "size": list(box.size)},
                    "wanted_box_key": want_box,
                    "available": [
                        {
                            "receptor_key": m.get("receptor_key"),
                            "box_key": m.get("box_key"),
                            "box": m.get("box"),
                        }
                        for m in found
                    ],
                },
                hint=(
                    "Prepare the receptor for this box first: spolia receptor "
                    "prepare --pdb <file.pdb> "
                    f"--center-x {box.center[0]} --center-y {box.center[1]} "
                    f"--center-z {box.center[2]} --size-x {box.size[0]} "
                    f"--size-y {box.size[1]} --size-z {box.size[2]} --json"
                ),
            )
        found = boxed

    if len(found) > 1:
        raise ReceptorAmbiguous(
            f"{len(found)} prepared receptors exist; pass --receptor to choose.",
            details={
                "available": [
                    {
                        "receptor_key": m.get("receptor_key"),
                        "box_key": m.get("box_key"),
                        "pdb": m.get("pdb"),
                        "box": m.get("box"),
                    }
                    for m in found
                ]
            },
        )
    return found[0]


def _shard_filter(shard: str | None, keys: list[str]) -> list[str]:
    """The shard partition, as a list filter. One implementation, in plan.py."""
    from spolia.docking.plan import in_shard

    return [k for k in keys if in_shard(k, shard)]


def run_body(ctx: Ctx) -> Envelope:
    from spolia.core import db
    from spolia.core.errors import StageNotReady
    from spolia.core.hashing import dock_key as make_dock_key
    from spolia.core.parallel import pin_threads, resolve_jobs
    from spolia.core.provenance import package_version
    from spolia.core.runid import host_label
    from spolia.docking import maps
    from spolia.docking.plan import plan_docks
    from spolia.docking.pool import run_pool
    from spolia.docking.worker import DockTask, WorkerConfig

    cfg = ctx.config.dock
    env = ctx.envelope()
    receptor = _resolve_receptor(ctx)
    rk = str(receptor["receptor_key"])
    bk = str(receptor["box_key"])
    box = receptor.get("box") or {}
    center = tuple(box.get("center") or (0.0, 0.0, 0.0))
    size = tuple(box.get("size") or (0.0, 0.0, 0.0))

    full_plan = plan_docks(ctx.config, ctx.workdir, receptor_key=rk, box_key=bk)
    plan = full_plan.limited(shard=cfg.shard, max_fragments=cfg.max_fragments)
    library = plan.library
    tool_versions = plan.tool_versions
    dock_params = plan.dock_params
    run_salt = str(ctx.config.project.seed)
    planned: list[tuple[str, str, str, Path]] = [
        (d.fragment_id, d.ligand_key, d.dock_key, d.pdbqt) for d in plan.prepared_docks
    ]
    unprepared = list(plan.unprepared)

    if not plan.docks and full_plan.docks:
        # A shard with nothing in it has finished, and saying so is different
        # from saying the ligands are not prepared: 30 fragments over 64
        # shards leaves empty ones, and failing them stalled the loop.
        env.status = Status.NOOP
        env.counts = Counts(total=0, done=0, cached=0)
        note = (
            "No ligand falls in this shard, so there is nothing to dock. "
            "The other shards cover the rest."
        )
        env.result = {
            "receptor_key": rk,
            "box_key": bk,
            "library": library,
            "docked": 0,
            "newly_docked": 0,
            "shard": cfg.shard,
            "max_fragments": cfg.max_fragments,
            "note": note,
        }
        if ctx.dry_run:
            # Keep the dry-run shape, so a caller can read result.plan
            # whatever the shard holds.
            env.result["dry_run"] = True
            env.result["plan"] = [
                {
                    "stage": "dock",
                    "action": "noop",
                    "items": 0,
                    "cached": 0,
                    "estimated_s": 0.0,
                    "note": note,
                }
            ]
            env.result["writes_planned"] = []
        env.suggest("spolia status --json", "See which stages remain.")
        return env

    if not planned:
        raise StageNotReady(
            f"No prepared ligands found for library {library!r}.",
            details={
                "library": library,
                "manifest_rows": plan.manifest_rows,
                "unprepared": len(unprepared),
                "required_command": f"spolia library prepare --library {library} --json",
            },
            hint=f"Run: spolia library prepare --library {library} --json",
        )

    db_path = ctx.workdir.db
    # Read-only, and nothing at all when there is no database: planning a run
    # must not bring one into being. ``dock run --dry-run`` used to create
    # db/spolia.sqlite, which breaks the promise --dry-run is for.
    reader = db.reader(db_path)
    have: dict[str, Any] = {}
    if reader is not None:
        try:
            have = db.dock_pose_counts(reader, receptor_key=rk, box_key=bk)
        finally:
            reader.close()

    def _satisfied(dock_key: str) -> bool:
        state = have.get(dock_key)
        return state is not None and state.satisfies(cfg.store_poses)

    cached = [p for p in planned if cfg.resume and not ctx.force and _satisfied(p[2])]
    todo = [p for p in planned if p not in cached]

    jobs = resolve_jobs(ctx.config.project.jobs)
    # The grids belong to the function that actually docks: 'consensus' docks
    # with Vina and rescores the best pose with Vinardo in process, so it
    # shares Vina's grids rather than needing a third set.
    effective_score_fn = "vina" if cfg.score_fn == "consensus" else cfg.score_fn
    maps_prefix = ctx.workdir.maps_prefix(rk, bk, effective_score_fn)
    env.cache = CacheInfo(
        stage="dock",
        key=make_dock_key(
            receptor_key=rk,
            box_key=bk,
            ligand_key="*",
            dock_params=dock_params,
            tool_versions=tool_versions,
        ),
        hit=not todo,
        inputs={"receptor_key": rk, "box_key": bk, "library": library},
    )

    if ctx.dry_run:
        maps_bytes = _maps_bytes(maps_prefix)
        estimated, estimate_source = _estimate(
            con_path=db_path,
            n=len(todo),
            jobs=jobs,
            cfg=cfg,
            maps_ready=maps_bytes > 0,
        )
        env.result = {
            "dry_run": True,
            "plan": [
                {
                    "stage": "dock",
                    "action": "cached" if not todo else "run",
                    "items": len(todo),
                    "cached": len(cached),
                    "jobs": min(jobs, max(1, len(todo))),
                    "exhaustiveness": cfg.exhaustiveness,
                    "estimated_s": estimated,
                    "estimate_source": estimate_source,
                    "maps_bytes_per_worker": maps_bytes,
                    "maps_already_built": maps_bytes > 0,
                }
            ],
            "unprepared_fragments": len(unprepared),
            "writes_planned": [str(db_path), str(maps_prefix.parent)],
        }
        return env

    if not todo:
        with db.writer(db_path) as con:
            summary = db.score_summary(con, receptor_key=rk, box_key=bk)
            n_poses = db.count_poses(con, receptor_key=rk, box_key=bk)
        env.status = Status.NOOP
        env.counts = Counts(total=len(planned), cached=len(cached))
        env.result = {
            "receptor_key": rk,
            "box_key": bk,
            "library": library,
            "docked": len(cached),
            "poses": n_poses,
            "score_summary": summary,
        }
        _suggest_select(env)
        return env

    ctx.workdir.ensure()
    pin_threads()
    ctx.log(f"computing affinity maps for box {bk[:16]}", level=0)
    map_set = maps.build(
        receptor_pdbqt=Path(receptor["pdbqt"]),
        center=center,  # type: ignore[arg-type]
        size=size,  # type: ignore[arg-type]
        prefix=maps_prefix,
        scoring=effective_score_fn,
        force=ctx.force,
    )
    workers = max(1, min(jobs, len(todo)))
    ctx.log(
        f"docking {len(todo)} ligand(s) on {workers} worker(s) "
        f"({len(cached)} cached, exhaustiveness {cfg.exhaustiveness}, "
        f"maps {map_set.bytes // 2**20} MiB per worker)",
        level=0,
    )

    wcfg = WorkerConfig(
        maps_prefix=str(maps_prefix),
        scoring=effective_score_fn,
        exhaustiveness=cfg.exhaustiveness,
        num_modes=cfg.num_modes,
        energy_range=cfg.energy_range,
        min_rmsd=cfg.min_rmsd,
        rescore_vinardo=cfg.score_fn == "consensus",
        box_center=center,  # type: ignore[arg-type]
        box_size=size,  # type: ignore[arg-type]
        receptor_pdbqt=str(receptor["pdbqt"]),
    )
    tasks = [
        DockTask(
            fragment_id=fid,
            ligand_key=lk,
            dock_key=dk,
            pdbqt_path=str(path),
            run_salt=run_salt,
        )
        for fid, lk, dk, path in todo
    ]
    by_key = {dk: (fid, lk) for fid, lk, dk, _ in todo}

    ok = fail = 0
    failures: list[dict[str, Any]] = []
    vina_version = package_version("vina")
    last_log = time.monotonic()

    with db.writer(db_path) as con:
        db.start_run(
            con,
            run_id=ctx.run_id,
            command="dock run",
            total=len(tasks),
            jobs=workers,
            host=host_label(),
            pid=os.getpid(),
            params={"dock": dock_params, "receptor_key": rk, "box_key": bk},
        )
        try:
            for result in run_pool(
                tasks,
                wcfg,
                jobs=workers,
                timeout_per_dock=cfg.timeout_per_dock,
            ):
                fid, lk = by_key.get(result.dock_key, (result.fragment_id, ""))
                row = db.DockRow(
                    dock_key=result.dock_key,
                    fragment_id=fid,
                    ligand_key=lk,
                    receptor_key=rk,
                    box_key=bk,
                    status=result.status,
                    best_inter=result.best_inter,
                    best_total=result.best_total,
                    best_vinardo=result.best_vinardo,
                    n_modes=result.n_modes,
                    heavy_atoms=result.heavy_atoms,
                    torsdof=result.torsdof,
                    seed=result.seed,
                    wall_s=result.wall_s,
                    vina_version=vina_version,
                    error=result.error,
                    run_id=ctx.run_id,
                )
                # One ligand, one transaction: a dock row that says "ok" must
                # never be visible, or survive an interrupt, without the poses
                # it claims to have.
                with db.ligand_commit(con):
                    db.upsert_dock(con, row)
                    if result.status == "ok":
                        db.delete_poses(con, result.dock_key)
                        if cfg.store_poses != "none":
                            poses = (
                                result.poses[:1]
                                if cfg.store_poses == "best"
                                else result.poses
                            )
                            db.insert_poses(con, result.dock_key, poses)
                if result.status == "ok":
                    ok += 1
                else:
                    fail += 1
                    if len(failures) < 20:
                        failures.append(
                            {
                                "fragment_id": fid,
                                "status": result.status,
                                "error": (result.error or "")[:300],
                            }
                        )
                # Between ligands, where the last one is already committed.
                ctx.check_deadline(done=ok + fail, total=len(tasks))
                if (ok + fail) % cfg.checkpoint_every == 0 or (
                    time.monotonic() - last_log > 5.0
                ):
                    db.heartbeat(
                        con, run_id=ctx.run_id, done=ok, cached=len(cached), failed=fail
                    )
                    rate = (ok + fail) / max(1e-9, time.monotonic() - last_log)
                    ctx.log(
                        f"  docked {ok + fail}/{len(tasks)} "
                        f"(ok {ok}, failed {fail}, {rate:.1f}/s)",
                        level=0,
                    )
                    last_log = time.monotonic()
        finally:
            db.heartbeat(con, run_id=ctx.run_id, done=ok, cached=len(cached), failed=fail)

        summary = db.score_summary(con, receptor_key=rk, box_key=bk)
        n_poses = db.count_poses(con, receptor_key=rk, box_key=bk)
        top = [
            {
                "fragment_id": r["fragment_id"],
                "best_inter": r["best_inter"],
                "n_modes": r["n_modes"],
                "heavy_atoms": r["heavy_atoms"],
                "ligand_efficiency": (
                    round(-r["best_inter"] / r["heavy_atoms"], 4)
                    if r["best_inter"] is not None and r["heavy_atoms"]
                    else None
                ),
            }
            for r in db.list_docks(
                con, receptor_key=rk, box_key=bk, status="ok", limit=10
            )
        ]
        db.finish_run(con, run_id=ctx.run_id, status="ok" if not fail else "partial")

    env.counts = Counts(total=len(planned), done=ok, cached=len(cached), failed=fail)
    env.result = {
        "receptor_key": rk,
        "box_key": bk,
        "library": library,
        "docked": ok + len(cached),
        "newly_docked": ok,
        "failed": fail,
        "poses": n_poses,
        "exhaustiveness": cfg.exhaustiveness,
        "maps": {"files": map_set.files, "bytes_per_worker": map_set.bytes},
        "score_summary": summary,
        "top": top,
        "failures": failures,
        # Vina affinities are not additive across ligands; this is a ranking
        # signal, not a predicted binding free energy.
        "score_note": (
            "best_inter is Vina's intermolecular term in kcal/mol for a single "
            "fragment. Differences below ~0.5 kcal/mol are within Vina's noise."
        ),
    }
    env.add_artifact("pose_db", str(db_path), bytes=db_path.stat().st_size)

    if unprepared:
        env.warn(
            "FRAGMENTS_NOT_PREPARED",
            f"{len(unprepared)} fragment(s) in the manifest have no prepared ligand.",
            "Run: spolia library prepare --json",
            count=len(unprepared),
        )
    if fail:
        rate = fail / len(tasks)
        env.warn(
            "DOCK_LIGAND_FAILED",
            f"{fail} of {len(tasks)} ligand(s) failed to dock.",
            (
                "Inspect them with `spolia dock ls --status failed --json`, then "
                "retry just those with `spolia dock run --resume --json`."
            ),
            count=fail,
        )
        if cfg.on_error == "fail" or rate > cfg.max_failure_rate:
            env.status = Status.PARTIAL
            env.exit_code = Exit.PARTIAL
    _suggest_select(env)
    return env


def _maps_bytes(prefix: Path) -> int:
    from spolia.docking.maps import existing

    found = existing(prefix)
    return found.bytes if found else 0


#: Measured on the fixture pocket at exhaustiveness 8; cost scales roughly
#: linearly with exhaustiveness. See docs/benchmarks.md.
PRIOR_SECONDS_PER_LIGAND_AT_EXH8 = 2.78
#: Building the maps once, and loading them in each worker.
MAPS_BUILD_SECONDS = 2.9
MAPS_LOAD_SECONDS = 0.6


def _estimate(
    *, con_path: Path, n: int, jobs: int, cfg: Any, maps_ready: bool
) -> tuple[float, str]:
    """Wall-clock estimate, and where the per-ligand figure came from.

    Divides by the workers that would *actually* start, not by ``--jobs``: for
    a handful of ligands those differ by two orders of magnitude, and an
    estimate of 0.1s for a 13s run is worse than none. Fixed costs -- building
    the maps once, loading them per worker -- dominate small runs, so they are
    counted rather than assumed away.
    """
    from spolia.core import db

    per_ligand = None
    source = "prior"
    # Reading the history is a read. A writable connection here applied the
    # schema and checkpointed on close, so estimating the cost of a run
    # modified the workdir -- under --dry-run of all things.
    con = db.reader(con_path)
    if con is not None:
        try:
            row = con.execute(
                "SELECT AVG(wall_s) AS a FROM docks WHERE status='ok' AND wall_s>0"
            ).fetchone()
            if row and row["a"]:
                per_ligand = float(row["a"])
                source = "history"
        except Exception:
            per_ligand = None
        finally:
            con.close()
    if per_ligand is None:
        per_ligand = PRIOR_SECONDS_PER_LIGAND_AT_EXH8 * (cfg.exhaustiveness / 8.0)

    workers = max(1, min(jobs, n)) if n else 1
    fixed = (0.0 if maps_ready else MAPS_BUILD_SECONDS) + MAPS_LOAD_SECONDS
    return round(fixed + n * per_ligand / workers, 1), source


def _suggest_select(env: Envelope) -> None:
    env.suggest(
        "spolia dock ls --json",
        "Inspect the per-fragment scores that were cached.",
    )


def status_body(ctx: Ctx) -> Envelope:
    from spolia.core import db

    env = ctx.envelope()
    path = ctx.workdir.db
    if not path.is_file():
        env.result = {"runs": [], "running": None}
        env.warn(
            "NO_DOCK_RUNS",
            "No docking run has been recorded in this workdir.",
            "Run: spolia dock run --json",
        )
        return env
    con = db.reader(path)
    if con is None:
        env.result = {"runs": [], "note": "No pose database yet."}
        return env
    try:
        row = db.latest_run(con, command="dock run")
        runs = [
            dict(r)
            for r in con.execute(
                "SELECT run_id, status, started_at, updated_at, finished_at, total,"
                " done, cached, failed, jobs, host, pid FROM runs"
                " WHERE command='dock run' ORDER BY started_at DESC LIMIT 10"
            )
        ]
    finally:
        con.close()
    latest = dict(row) if row else None
    if latest is not None:
        attempted = (latest.get("done") or 0) + (latest.get("failed") or 0)
        total = latest.get("total") or 0
        elapsed = max(
            1e-9, (latest.get("updated_at") or 0) - (latest.get("started_at") or 0)
        )
        latest["progress"] = {
            "attempted": attempted,
            "total": total,
            "rate_per_s": round(attempted / elapsed, 3) if attempted else 0.0,
            "eta_s": (
                round((total - attempted) * elapsed / attempted, 1)
                if attempted and total > attempted
                else 0.0
            ),
            "heartbeat_age_s": round(
                max(0.0, time.time() - (latest.get("updated_at") or 0)), 1
            ),
        }
    env.result = {"latest": latest, "runs": runs}
    if latest and latest.get("status") == "running":
        env.suggest("spolia dock status --json", "Poll again; the run is in progress.")
    return env


def ls_body(
    ctx: Ctx, *, status: str | None, limit: int, offset: int, order: str
) -> Envelope:
    from spolia.core import db

    env = ctx.envelope()
    receptor = _resolve_receptor(ctx)
    rk, bk = str(receptor["receptor_key"]), str(receptor["box_key"])
    from spolia.core.errors import PosesNotCached

    path = ctx.workdir.db
    # One question, asked once: a file that exists but holds no tables is
    # not a database, and the answer must not depend on which check ran.
    con = db.reader(path)
    if con is None:
        raise PosesNotCached(
            f"No pose database in {ctx.workdir.root}.",
            details={"expected": str(path)},
        )
    try:
        wanted = {"failed": None}.get(status, status)
        rows = db.list_docks(
            con,
            receptor_key=rk,
            box_key=bk,
            status=None if status == "failed" else wanted,
            limit=limit,
            offset=offset,
            order=order,
        )
        if status == "failed":
            rows = [r for r in rows if r["status"] != "ok"]
        out = []
        for r in rows:
            d = dict(r)
            if d.get("best_inter") is not None and d.get("heavy_atoms"):
                d["ligand_efficiency"] = round(-d["best_inter"] / d["heavy_atoms"], 4)
            out.append(d)
        total = db.count_docks(con, receptor_key=rk, box_key=bk)
    finally:
        con.close()
    env.result = {
        "receptor_key": rk,
        "box_key": bk,
        "total": total,
        "returned": len(out),
        "offset": offset,
        "docks": out,
    }
    return env
