"""``spolia select`` -- run, ls, show, export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import CacheInfo, Counts, Envelope, Status


def _resolve(ctx: Ctx) -> dict[str, Any]:
    from spolia.cli.dock_cmd import _resolve_receptor

    return _resolve_receptor(ctx)


def _subpockets_identity(ctx: Ctx) -> str | None:
    """What the sub-pocket definition actually is, for the cache key.

    With ``--subpockets file`` the definition lives in a file the caller can
    edit in place: hashing only the mode meant editing a sphere's centre or
    radius returned the previous selection unchanged.
    """
    from spolia.core.errors import InvalidArgument
    from spolia.core.hashing import file_digest

    cfg = ctx.config.select
    if cfg.subpockets != "file":
        return None
    if not cfg.subpockets_file:
        raise InvalidArgument(
            "--subpockets file needs --subpockets-file <path>.",
            details={"subpockets": cfg.subpockets},
            hint=(
                "Pass the sphere definitions with: spolia select run "
                "--subpockets file --subpockets-file <path.json> --json"
            ),
        )
    path = Path(cfg.subpockets_file)
    if not path.is_file():
        from spolia.core.errors import InputUnreadable

        raise InputUnreadable(
            f"The sub-pocket file {str(path)!r} does not exist.",
            details={"subpockets_file": str(path)},
            hint=(
                "Ask the human for the sub-pocket sphere file, or use "
                "--subpockets receptor to decompose the cavity instead."
            ),
        )
    return file_digest(path)


def _select_key(ctx: Ctx, receptor: dict[str, Any], shortlist_key: str) -> str:
    from spolia.core.hashing import select_key
    from spolia.core.provenance import package_version

    cfg = ctx.config.select
    return select_key(
        shortlist_key=shortlist_key,
        score_params=cfg.score.model_dump(),
        set_size=cfg.set_size,
        constraints=cfg.constraints.model_dump(),
        mode=cfg.mode,
        sampler=cfg.sampler,
        sampler_params={
            "trials": cfg.trials,
            "bruteforce_budget": cfg.bruteforce_budget,
            "per_subpocket": cfg.per_subpocket,
            "shortlist_size": cfg.shortlist_size,
            "max_poses_per_fragment": cfg.max_poses_per_fragment,
            "subpockets": cfg.subpockets,
            "subpockets_digest": _subpockets_identity(ctx),
            "voxel_spacing": cfg.voxel_spacing,
            "top_k": cfg.top_k,
            "diversity_jaccard": cfg.diversity_jaccard,
        },
        seed=ctx.config.project.seed,
        tool_versions={"optuna": package_version("optuna") or "unknown"},
    )


def run_body(ctx: Ctx, *, compare: bool) -> Envelope:
    from spolia.core import db
    from spolia.core.errors import PosesNotCached
    from spolia.core.hashing import digest
    from spolia.docking.plan import plan_docks
    from spolia.select import pipeline

    cfg = ctx.config.select
    env = ctx.envelope()
    receptor = _resolve(ctx)
    rk, bk = str(receptor["receptor_key"]), str(receptor["box_key"])
    box = receptor.get("box") or {}
    center = tuple(box.get("center") or (0.0, 0.0, 0.0))
    size = tuple(box.get("size") or (0.0, 0.0, 0.0))

    db_path = ctx.workdir.db
    if not db_path.is_file():
        raise PosesNotCached(
            f"No pose database in {ctx.workdir.root}.",
            details={"expected": str(db_path)},
        )

    # Only the docks this configuration asks for are candidates. Reading every
    # pose stored for the receptor and box let fragments from another library,
    # or poses docked under other parameters, be selected and reported.
    plan = plan_docks(ctx.config, ctx.workdir, receptor_key=rk, box_key=bk)
    scope = plan.dock_keys

    con = db.connect(db_path, read_only=True)
    try:
        n_poses = db.count_poses(con, receptor_key=rk, box_key=bk, dock_keys=scope)
        n_docks = db.count_docks(
            con, receptor_key=rk, box_key=bk, status="ok", dock_keys=scope
        )
    finally:
        con.close()
    if n_poses == 0:
        raise PosesNotCached(
            f"No cached poses for library {plan.library!r} with these dock parameters.",
            details={
                "receptor_key": rk,
                "box_key": bk,
                "library": plan.library,
                "docked": n_docks,
                "planned_docks": len(plan.docks),
                "unprepared": len(plan.unprepared),
            },
        )

    # The shortlist key stands in for the pose set: adding fragments
    # invalidates selection, re-running over the same poses does not.
    shortlist_key = digest("poseset.v1", rk, bk, n_poses, n_docks, plan.identity())
    skey = _select_key(ctx, receptor, shortlist_key)
    out_dir = ctx.workdir.select_dir(skey)
    results_path = out_dir / "sets.json"

    env.cache = CacheInfo(
        stage="select",
        key=skey,
        hit=False,
        inputs={"receptor_key": rk, "box_key": bk, "poses": str(n_poses)},
    )

    if results_path.is_file() and not ctx.force and not compare:
        payload = json.loads(results_path.read_text())
        env.status = Status.NOOP
        env.cache.hit = True
        env.counts = Counts(
            total=len(payload.get("sets", [])), cached=len(payload.get("sets", []))
        )
        env.result = _result_payload(payload, cached=True)
        env.add_artifact("sets", str(results_path))
        _replay_warnings(env, payload.get("warnings", []))
        _suggest_report(env)
        return env

    if ctx.dry_run:
        env.result = {
            "dry_run": True,
            "plan": [
                {
                    "stage": "select",
                    "action": "run",
                    "poses_available": n_poses,
                    "set_size": cfg.set_size,
                    "sampler_requested": cfg.sampler,
                    "note": (
                        "The encoded space size is only known after the "
                        "shortlist is built, so the sampler 'auto' resolves to "
                        "is reported by the real run."
                    ),
                }
            ],
            "writes_planned": [str(results_path)],
        }
        return env

    ctx.workdir.ensure()
    ctx.log(
        f"selecting {cfg.set_size}-fragment sets from {n_poses} cached pose(s)",
        level=0,
    )
    con = db.connect(db_path, read_only=True)
    try:
        outcome = pipeline.run(
            ctx.config,
            con=con,
            receptor_key=rk,
            box_key=bk,
            receptor_pdbqt=Path(receptor["pdbqt"]),
            center=center,  # type: ignore[arg-type]
            size=size,  # type: ignore[arg-type]
            compare=compare,
            bruteforce_budget=cfg.bruteforce_budget,
            dock_keys=scope,
            check=lambda trials: ctx.check_deadline(done=trials, total=0),
        )
    finally:
        con.close()

    pipeline.write_results(results_path, outcome, top_k=cfg.top_k)
    outcome.subpockets.write(out_dir / "subpockets.json")
    payload = json.loads(results_path.read_text())

    env.counts = Counts(total=len(outcome.search.top), done=len(outcome.search.top))
    env.result = _result_payload(payload, cached=False)
    env.add_artifact("sets", str(results_path))
    env.add_artifact("subpockets", str(out_dir / "subpockets.json"))
    ctx.log(
        f"  {outcome.search.sampler}: {outcome.search.trials} trial(s), "
        f"optimality={outcome.search.optimality}, "
        f"{len(outcome.search.top)} set(s) kept",
        level=0,
    )
    _replay_warnings(env, outcome.warnings)
    _suggest_report(env)
    return env


def _result_payload(payload: dict[str, Any], *, cached: bool) -> dict[str, Any]:
    search = payload.get("search", {})
    sets = payload.get("sets", [])
    best = sets[0] if sets else None
    return {
        "cached": cached,
        "search": search,
        "space": payload.get("space", {}),
        "subpockets": {
            "method": payload.get("subpockets", {}).get("method"),
            "count": payload.get("subpockets", {}).get("count"),
            "occupied": payload.get("subpockets", {}).get("occupied"),
            "pose_counts": payload.get("subpockets", {}).get("pose_counts"),
        },
        "shortlist": payload.get("shortlist", {}),
        "pair_pipeline": payload.get("pair_pipeline", {}),
        "sets_returned": len(sets),
        "best": best,
        "sets": sets,
        "comparison": payload.get("comparison"),
        # Stated on every result, because the number invites misreading.
        "score_note": (
            "The set score is NOT a predicted binding affinity: Vina scores are "
            "not additive across separate ligands. It ranks candidate seeds for "
            "fragment linking or merging. Differences below ~0.5 kcal/mol are "
            "inside Vina's noise, which is why several sets are returned."
        ),
        "optimality_note": (
            "optimality='proven' means exhaustive search covered the encoded "
            "space, so the best set is optimal WITHIN THE SHORTLIST -- not "
            "within the whole library, since only the top --per-subpocket poses "
            "per sub-pocket were considered."
        ),
    }


def _replay_warnings(env: Envelope, warnings: list[dict[str, str]]) -> None:
    for w in warnings:
        env.warn(
            w.get("code", "SELECT_WARNING"),
            w.get("message", ""),
            w.get("hint", "See result.search for the raw values."),
        )


def _suggest_report(env: Envelope) -> None:
    env.suggest(
        "spolia report build --json",
        "Fragment sets are selected; build the report artifacts.",
    )
    env.suggest(
        "spolia select show --rank 1 --json",
        "Inspect the best set's per-fragment scores and geometry.",
    )


def ls_body(ctx: Ctx, *, limit: int) -> Envelope:
    env = ctx.envelope()
    root = ctx.workdir.root / "results" / "select"
    runs: list[dict[str, Any]] = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            path = d / "sets.json"
            if not path.is_file():
                continue
            try:
                payload = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            sets = payload.get("sets", [])
            runs.append(
                {
                    "select_key": d.name,
                    "sampler": payload.get("search", {}).get("sampler"),
                    "optimality": payload.get("search", {}).get("optimality"),
                    "space_size": payload.get("search", {}).get("space_size"),
                    "sets": len(sets),
                    "best_score": sets[0]["score"] if sets else None,
                    "path": str(path),
                }
            )
    env.result = {"selections": runs[:limit]}
    if not runs:
        env.warn(
            "NO_SELECTIONS",
            "No fragment-set selection has been run in this workdir.",
            "Run: spolia select run --set-size 3 --json",
        )
    return env


def show_body(ctx: Ctx, *, rank: int, select_key: str | None) -> Envelope:
    from spolia.core.errors import StageNotReady

    env = ctx.envelope()
    path = _latest_sets(ctx, select_key)
    if path is None:
        raise StageNotReady(
            "No selection results found in this workdir.",
            details={"required_command": "spolia select run --json"},
            hint="Run: spolia select run --set-size 3 --json",
        )
    payload = json.loads(path.read_text())
    sets = payload.get("sets", [])
    if not 1 <= rank <= len(sets):
        from spolia.core.errors import InvalidArgument

        raise InvalidArgument(
            f"--rank {rank} is out of range; {len(sets)} set(s) are available.",
            details={"rank": rank, "available": len(sets)},
        )
    env.result = {
        "select_key": path.parent.name,
        "rank": rank,
        "set": sets[rank - 1],
        "search": payload.get("search", {}),
    }
    return env


def _latest_sets(ctx: Ctx, select_key: str | None) -> Path | None:
    root = ctx.workdir.root / "results" / "select"
    if not root.is_dir():
        return None
    if select_key:
        # Accept either the full cache key or the shortened directory name:
        # ``run`` hands over the key the select stage reported, while a human
        # passing --select-key reads the directory name off disk. ``short`` is
        # idempotent on an already-short name.
        candidate = ctx.workdir.select_dir(select_key) / "sets.json"
        return candidate if candidate.is_file() else None
    found = sorted(
        (p for p in root.glob("*/sets.json")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return found[0] if found else None
