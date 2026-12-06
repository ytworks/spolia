"""``spolia calibrate run`` -- Optuna over the pipeline's own parameters."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import Counts, Envelope

#: Tuned by default: the parameters this objective can actually measure, none
#: of which invalidate the docking cache.
#:
#: The objective is pose recovery inside the shortlist, so only parameters that
#: change which poses are shortlisted can move it.
DEFAULT_TUNE = (
    "le_blend",
    "max_affinity",
    "min_in_pocket_frac",
    "per_subpocket",
)

#: Tunable in principle, but invisible to pose recovery: these act when pairs
#: and sets are scored, which happens after the shortlist is built. Optimizing
#: them against this objective produced a flat landscape, and whatever value a
#: trial happened to carry when some *other* parameter improved the score was
#: reported in best_params as though it had been measured.
NOT_MEASURABLE_BY_RECOVERY = {
    "overlap_penalty": "scores pairs after the shortlist is built",
    "subpocket_weight": "scores sets after the shortlist is built",
    "link_weight": "scores sets after the shortlist is built",
    "merge_bonus": "scores pairs after the shortlist is built",
    "clash_cutoff": "only affects pair feasibility, not shortlisting",
    "min_centroid_dist": "only affects pair feasibility, not shortlisting",
}


def run_body(
    ctx: Ctx,
    *,
    benchmark_path: str | None,
    trials: int,
    tune: list[str],
    out: str | None,
) -> Envelope:
    import optuna

    from spolia.core import db
    from spolia.core.errors import InputUnreadable, InvalidArgument, PosesNotCached
    from spolia.select import calibrate as cal
    from spolia.select import pipeline

    env = ctx.envelope()
    if not benchmark_path:
        raise InvalidArgument(
            "Calibration needs reference poses to score against.",
            details={"required": "--benchmark <references.json>"},
            hint=(
                "Pass --benchmark <file.json> holding the known bound poses, "
                'shaped {"rmsd_cutoff": 2.0, "references": [{"fragment_id": '
                '"...", "coords": [[x,y,z], ...]}]}. Ask the human which '
                "retrospective dataset to calibrate against: spolia ships none, "
                "because a benchmark baked into the tool would tune the "
                "defaults to itself."
            ),
        )
    bench_file = Path(benchmark_path).expanduser()
    if not bench_file.is_file():
        raise InputUnreadable(
            f"Benchmark file not found: {bench_file}",
            details={"path": str(bench_file)},
            hint="Check the path, or ask the human for the reference pose file.",
        )
    benchmark = cal.Benchmark.from_json(bench_file)
    if not benchmark.references:
        raise InputUnreadable(
            f"{bench_file} holds no references.",
            details={"path": str(bench_file)},
            hint='The file needs a non-empty "references" list.',
        )

    unknown = [name for name in tune if name not in cal.SEARCH_SPACE]
    if unknown:
        raise InvalidArgument(
            f"Not tunable: {', '.join(unknown)}.",
            details={"unknown": unknown, "allowed": sorted(cal.SEARCH_SPACE)},
        )
    inert = [name for name in tune if name in NOT_MEASURABLE_BY_RECOVERY]
    if inert:
        raise InvalidArgument(
            "Pose recovery cannot measure "
            + ", ".join(f"{n} ({NOT_MEASURABLE_BY_RECOVERY[n]})" for n in inert)
            + ".",
            details={
                "requested": inert,
                "reasons": {n: NOT_MEASURABLE_BY_RECOVERY[n] for n in inert},
                "measurable": list(DEFAULT_TUNE),
            },
            hint=(
                "Tune what the objective can see: spolia calibrate run "
                "--benchmark <file.json> "
                + " ".join(f"--tune {n}" for n in DEFAULT_TUNE)
                + " --json"
            ),
        )
    tuning = list(tune or DEFAULT_TUNE)

    from spolia.cli.dock_cmd import _resolve_receptor

    receptor = _resolve_receptor(ctx)
    rk, bk = str(receptor["receptor_key"]), str(receptor["box_key"])
    # Calibration tunes only Stage-B parameters, so it never needs the box or
    # the receptor geometry -- and therefore never re-docks.
    db_path = ctx.workdir.db
    if not db_path.is_file():
        raise PosesNotCached(
            f"No pose database in {ctx.workdir.root}.",
            details={"expected": str(db_path)},
        )

    if ctx.dry_run:
        env.result = {
            "dry_run": True,
            "benchmark": {
                "path": str(bench_file),
                "references": len(benchmark.references),
                "rmsd_cutoff": benchmark.rmsd_cutoff,
            },
            "tuning": tuning,
            "trials": trials,
            "objective": "pose_recovery_rate",
        }
        return env

    ctx.workdir.ensure()
    ctx.log(
        f"calibrating {len(tuning)} parameter(s) against "
        f"{len(benchmark.references)} reference pose(s), {trials} trial(s)",
        level=0,
    )

    con = db.reader(db_path)
    if con is None:
        raise PosesNotCached(
            f"No pose database in {ctx.workdir.root}.",
            details={"expected": str(db_path)},
        )
    try:
        all_poses = pipeline.load_poses(con, receptor_key=rk, box_key=bk)
    finally:
        con.close()
    if not all_poses:
        raise PosesNotCached(
            "The pose database holds no poses for this receptor and box.",
            details={"receptor_key": rk, "box_key": bk},
        )

    overlap = benchmark.fragment_ids & {p.fragment_id for p in all_poses}
    if not overlap:
        raise InputUnreadable(
            "No benchmark fragment appears in the pose cache.",
            details={
                "benchmark_fragments": sorted(benchmark.fragment_ids)[:10],
                "cached_fragments": sorted({p.fragment_id for p in all_poses})[:10],
            },
            hint=(
                "The benchmark must reference fragments that were docked. "
                "fragment_id is the standardized InChIKey -- check "
                "`spolia dock ls --json` for the ids in this cache."
            ),
        )

    def evaluate(params: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        """Shortlist under ``params`` and measure pose recovery."""
        import copy

        from spolia.geometry import PairIndex
        from spolia.scoring import SetScorer
        from spolia.select import shortlist as sl
        from spolia.subpockets import from_poses

        config = copy.deepcopy(ctx.config)
        cal.apply_params(config, params)

        poses = copy.deepcopy(all_poses)
        subpockets = from_poses(poses)
        subpockets.label_all(poses)
        prelim = SetScorer(
            poses,
            PairIndex([], clash_cutoff=config.select.constraints.clash_cutoff),
            score=config.select.score,
            constraints=config.select.constraints,
            mode=config.select.mode,
            n_subpockets=subpockets.count,
            set_size=config.select.set_size,
        )
        candidates, stats = sl.build(
            poses,
            admissible=prelim.pose_is_admissible,
            per_subpocket=config.select.per_subpocket,
            max_poses_per_fragment=config.select.max_poses_per_fragment,
            shortlist_size=config.select.shortlist_size,
            n_subpockets=subpockets.count,
        )
        recovery = cal.pose_recovery(candidates, benchmark)
        return recovery.rate, {
            "recovery": recovery.to_dict(),
            "shortlist": stats.selected,
        }

    baseline_params = _current_params(ctx, tuning)
    # Before any work: a deadline that has already passed must not buy a
    # baseline evaluation first.
    ctx.check_deadline(done=0, total=trials)
    baseline_value, baseline_detail = evaluate(baseline_params)

    history: list[dict[str, Any]] = []
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: Any) -> float:
        # Between trials, where the study holds everything measured so far.
        ctx.check_deadline(done=trial.number, total=trials)
        params = cal.suggest_params(trial, tuning)
        value, detail = evaluate(params)
        trial.set_user_attr("recovery", detail["recovery"])
        trial.set_user_attr("shortlist", detail["shortlist"])
        history.append({"trial": trial.number, "value": round(value, 4), **params})
        return value

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=ctx.config.project.seed, multivariate=True, group=True
            ),
        )
        study.optimize(objective, n_trials=trials, n_jobs=1)

    result = cal.CalibrationResult(
        trials=len(study.trials),
        best_value=float(study.best_value),
        best_params=dict(study.best_params),
        baseline_value=baseline_value,
        baseline_params=baseline_params,
        history=history,
    )

    target = Path(out) if out else ctx.workdir.root / "results" / "calibration.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **result.to_dict(),
        "benchmark": {
            "path": str(bench_file),
            "references": len(benchmark.references),
            "overlapping_with_cache": len(overlap),
            "rmsd_cutoff": benchmark.rmsd_cutoff,
        },
        "baseline_detail": baseline_detail,
        "tuned": tuning,
        "note": (
            "The objective is pose recovery against reference poses, not the "
            "set score: tuning the weights to maximize the score they define "
            "would be circular. RMSD is symmetry-blind, so recovery is a "
            "conservative lower bound."
        ),
    }
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(target)

    env.counts = Counts(total=trials, done=len(study.trials))
    env.result = payload
    env.add_artifact("calibration", str(target), bytes=target.stat().st_size)

    if not result.improved:
        env.warn(
            "CALIBRATION_NO_IMPROVEMENT",
            f"No tuned configuration beat the current one "
            f"(best {result.best_value:.4f} vs baseline {result.baseline_value:.4f}).",
            (
                "Keep the current defaults. A larger or more diverse benchmark, "
                "or more --trials, may change this; a benchmark of a handful of "
                "fragments cannot distinguish much."
            ),
        )
    if len(overlap) < len(benchmark.references):
        env.warn(
            "BENCHMARK_PARTIALLY_DOCKED",
            f"{len(benchmark.references) - len(overlap)} of "
            f"{len(benchmark.references)} benchmark fragment(s) are absent from "
            f"the pose cache and were scored as unrecovered.",
            (
                "Dock the benchmark fragments first so recovery is measured "
                "rather than penalized: spolia dock run --json"
            ),
        )
    if len(benchmark.references) < 10:
        env.warn(
            "BENCHMARK_TOO_SMALL",
            f"Only {len(benchmark.references)} reference pose(s): a recovery "
            f"rate over so few fragments cannot separate a real improvement "
            f"from noise.",
            (
                "Treat the result as indicative, not as a tuned default. Ask "
                "the human for a larger retrospective set."
            ),
        )
    env.suggest(
        "spolia select run --json",
        "Apply the tuned values via spolia.toml, then re-select; selection is "
        "cheap because no re-docking is needed.",
    )
    return env


def _current_params(ctx: Ctx, tuning: list[str]) -> dict[str, Any]:
    """The configuration's present values for the tuned parameters."""
    cfg = ctx.config.select
    lookup: dict[str, Any] = {
        "le_blend": cfg.score.le_blend,
        "overlap_penalty": cfg.score.overlap_penalty,
        "subpocket_weight": cfg.score.subpocket_weight,
        "link_weight": cfg.score.link_weight,
        "clash_cutoff": cfg.constraints.clash_cutoff,
        "min_centroid_dist": cfg.constraints.min_centroid_dist,
        "max_affinity": cfg.constraints.max_affinity,
        "min_in_pocket_frac": cfg.constraints.min_in_pocket_frac,
        "per_subpocket": cfg.per_subpocket,
    }
    return {name: lookup[name] for name in tuning if name in lookup}
