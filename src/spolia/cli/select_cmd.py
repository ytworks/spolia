"""``spolia select`` -- run, ls, show, export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import CacheInfo, Counts, Envelope, Status


def _resolve(ctx: Ctx) -> dict[str, Any]:
    from spolia.cli.dock_cmd import _resolve_receptor

    return _resolve_receptor(ctx)


def run_body(ctx: Ctx) -> Envelope:
    from spolia.core import db
    from spolia.core.errors import PosesNotCached
    from spolia.docking.plan import plan_docks
    from spolia.select import pipeline
    from spolia.select.keys import configured_spheres, select_key_for, shortlist_identity

    cfg = ctx.config.select
    env = ctx.envelope()
    receptor = _resolve(ctx)
    rk, bk = str(receptor["receptor_key"]), str(receptor["box_key"])
    box = receptor.get("box") or {}
    center = tuple(box.get("center") or (0.0, 0.0, 0.0))
    size = tuple(box.get("size") or (0.0, 0.0, 0.0))

    db_path = ctx.workdir.db
    spheres = configured_spheres(cfg)
    with db.read_transaction(db_path, preview=ctx.dry_run) as con:
        if con is None:
            raise PosesNotCached(
                f"No pose database in {ctx.workdir.root}.",
                details={"expected": str(db_path)},
            )
        plan = plan_docks(ctx.config, ctx.workdir, receptor_key=rk, box_key=bk)
        identity = shortlist_identity(
            ctx.config, ctx.workdir, receptor_key=rk, box_key=bk, con=con, plan=plan
        )
        if identity is None:
            raise PosesNotCached(
                f"No cached poses for library {plan.library!r} with these dock parameters.",
                details={
                    "receptor_key": rk,
                    "box_key": bk,
                    "library": plan.library,
                    "planned_docks": len(plan.docks),
                    "unprepared": len(plan.unprepared),
                },
            )
        n_poses = identity.n_poses
        skey = select_key_for(
            ctx.config,
            shortlist_key=identity.key,
            subpockets_digest=spheres.digest if spheres else None,
        )
        out_dir = ctx.workdir.select_dir(skey)
        results_path = out_dir / "sets.json"

        env.cache = CacheInfo(
            stage="select",
            key=skey,
            hit=False,
            inputs={"receptor_key": rk, "box_key": bk, "poses": str(n_poses)},
        )

        saved = None if ctx.force else ctx.workdir.read_selection(skey, allow_legacy=True)
        if saved is not None:
            env.status = Status.NOOP
            env.cache.hit = True
            env.counts = Counts(total=len(saved["sets"]), cached=len(saved["sets"]))
            env.result = _result_payload(saved, cached=True, select_key=skey)
            env.add_artifact("sets", str(results_path))
            _replay_warnings(env, saved.get("warnings", []))
            _suggest_report(env, skey)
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

        poses = pipeline.load_poses(
            con, receptor_key=rk, box_key=bk, dock_keys=plan.dock_keys
        )

    ctx.workdir.ensure()
    ctx.log(
        f"selecting {cfg.set_size}-fragment sets from {n_poses} cached pose(s)",
        level=0,
    )
    outcome = pipeline.run(
        ctx.config,
        poses=poses,
        spheres=spheres,
        receptor_key=rk,
        box_key=bk,
        receptor_pdbqt=Path(receptor["pdbqt"]),
        center=center,  # type: ignore[arg-type]
        size=size,  # type: ignore[arg-type]
        compare=cfg.compare,
        bruteforce_budget=cfg.bruteforce_budget,
        # No deadline, no per-trial callback at all.
        check=(
            (lambda trials: ctx.check_deadline(done=trials, total=0))
            if ctx.deadline is not None
            else None
        ),
    )

    # Publish sets.json last. It is the completion marker read by status.
    outcome.subpockets.write(out_dir / "subpockets.json")
    payload = pipeline.write_results(
        results_path,
        outcome,
        select_key=skey,
        top_k=cfg.top_k,
        library=plan.library,
        receptor_key=rk,
        box_key=bk,
        dock_generations=identity.generations,
    )

    env.counts = Counts(total=len(outcome.search.top), done=len(outcome.search.top))
    env.result = _result_payload(payload, cached=False, select_key=skey)
    env.add_artifact("sets", str(results_path))
    env.add_artifact("subpockets", str(out_dir / "subpockets.json"))
    ctx.log(
        f"  {outcome.search.sampler}: {outcome.search.trials} trial(s), "
        f"optimality={outcome.search.optimality}, "
        f"{len(outcome.search.top)} set(s) kept",
        level=0,
    )
    _replay_warnings(env, outcome.warnings)
    _suggest_report(env, skey)
    return env


def _result_payload(
    payload: dict[str, Any], *, cached: bool, select_key: str
) -> dict[str, Any]:
    from spolia.core.hashing import short

    search = payload.get("search", {})
    sets = payload.get("sets", [])
    best = sets[0] if sets else None
    return {
        "cached": cached,
        # Only the directory name can be verified for an older selection.
        "select_key": payload.get("select_key", short(select_key)),
        "score_fn": payload.get("score_fn"),
        "quality_method": payload.get("quality_method"),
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


def _suggest_report(env: Envelope, select_key: str | None = None) -> None:
    """Point at *this* selection, not at whichever is newest on disk.

    Without the key, running ``select run`` at one set size after another and
    then following the suggestion reported the earlier selection, because
    ``report build`` fell back to the most recently written sets.json.
    """
    from spolia.core.hashing import short

    key = f" --select-key {short(select_key)}" if select_key else ""
    env.suggest(
        f"spolia report build{key} --json",
        "Fragment sets are selected; build the report artifacts.",
    )
    env.suggest(
        f"spolia select show --rank 1{key} --json",
        "Inspect the best set's per-fragment scores and geometry.",
    )


def ls_body(ctx: Ctx, *, limit: int) -> Envelope:
    from spolia.core.errors import StageNotReady

    env = ctx.envelope()
    runs: list[dict[str, Any]] = []
    for path in ctx.workdir.selection_files("sets.json"):
        try:
            payload = ctx.workdir.read_selection(path.parent.name)
        except StageNotReady:
            continue
        if payload is None:
            continue
        sets = payload["sets"]
        runs.append(
            {
                "select_key": path.parent.name,
                "sampler": payload.get("search", {}).get("sampler"),
                "optimality": payload.get("search", {}).get("optimality"),
                "space_size": payload.get("search", {}).get("space_size"),
                "sets": len(sets),
                "best_score": sets[0].get("score") if sets else None,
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
    env = ctx.envelope()
    path, payload, _ = resolve_sets(ctx, env, select_key)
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


def _current_select_key(ctx: Ctx) -> str | None:
    """The current selection key, or None if its inputs are unavailable."""
    from spolia.core import db
    from spolia.core.errors import SpoliaError
    from spolia.select.keys import (
        select_key_for,
        shortlist_identity,
        subpockets_file_digest,
    )

    try:
        receptor = _resolve(ctx)
        with db.read_transaction(ctx.workdir.db, preview=ctx.dry_run) as con:
            if con is None:
                return None
            identity = shortlist_identity(
                ctx.config,
                ctx.workdir,
                receptor_key=str(receptor["receptor_key"]),
                box_key=str(receptor["box_key"]),
                con=con,
            )
        if identity is None:
            return None
        return select_key_for(
            ctx.config,
            shortlist_key=identity.key,
            subpockets_digest=subpockets_file_digest(ctx.config.select),
        )
    except (SpoliaError, OSError):
        return None


def resolve_sets(
    ctx: Ctx,
    env: Envelope,
    select_key: str | None,
    *,
    fallback_code: str = "SELECTION_NOT_CURRENT",
) -> tuple[Path, dict[str, Any], str | None]:
    """Return the path, validated contents and, if computed, the current key.

    An explicit key is binding. Without one, prefer this configuration even
    after a cache hit that left a different selection newest on disk. Retain
    access to selections made with one-off CLI flags via a warned fallback.
    """
    from spolia.core.errors import StageNotReady

    wd = ctx.workdir
    if select_key is not None:
        payload = wd.read_selection(select_key)
        if payload is None:
            raise StageNotReady(
                f"No saved selection matches {select_key!r}.",
                details={"select_key": select_key},
                hint="Use spolia select ls --json to find a saved selection key.",
            )
        return wd.select_dir(select_key) / "sets.json", payload, None

    current_key = _current_select_key(ctx)
    if current_key is not None:
        payload = wd.read_selection(current_key, allow_legacy=True)
        if payload is not None:
            return wd.select_dir(current_key) / "sets.json", payload, current_key

    for path in wd.selection_files("sets.json"):
        payload = wd.read_selection(path.parent.name)
        if payload is None:
            continue
        env.warn(
            fallback_code,
            "The current selection could not be identified or has not been run. "
            f"Using the most recently saved selection {path.parent.name}.",
            "Run spolia select run --json for the current configuration or pass --select-key explicitly.",
        )
        return path, payload, current_key
    raise StageNotReady(
        "No selection results found in this workdir.",
        details={"required_command": "spolia select run --json"},
        hint="Run spolia select run --json.",
    )
