"""Optuna search over the encoded space.

Optuna is the only optimizer, which means the guarantees beam search used to
provide have to come from somewhere else. They come from three places:

* exhaustive enumeration into a ``BruteForceSampler`` study when the space
  fits the budget, with a proof checked against completed trial records;
* ``RandomSampler`` as a control, because TPE has been measured scoring
  identically to random on this problem shape;
* three warnings that state when the answer is not proven, not better than
  random, or probably under-budgeted.

Nothing here claims more than it can show. ``optimality`` is ``proven`` only
after an exhaustive run completed.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from spolia.core.errors import InvalidArgument
from spolia.scoring import SetScore, SetScorer
from spolia.select.space import Space, decode, enumerate_points, trials_for

if TYPE_CHECKING:
    from optuna.storages import BaseStorage

#: Fraction of the run at the end of which a new best suggests more budget
#: would still be finding improvements.
LATE_BEST_FRACTION = 0.1
#: Scores within this are treated as "the same answer" when comparing samplers.
SAME_SCORE_EPS = 1e-6


@dataclass(slots=True)
class SearchResult:
    sampler: str
    sampler_reason: str
    trials: int
    space_size: int
    optimality: str  # "proven" | "not_proven"
    best: SetScore | None
    top: list[SetScore] = field(default_factory=list)
    best_trace: list[tuple[int, float]] = field(default_factory=list)
    best_found_at: int = 0
    infeasible_trials: int = 0
    repaired_trials: int = 0
    warnings: list[dict[str, str]] = field(default_factory=list)
    unique_points: int = 0

    def describe(self) -> dict[str, Any]:
        return {
            "sampler": self.sampler,
            "sampler_reason": self.sampler_reason,
            "trials": self.trials,
            "space_size": self.space_size,
            "unique_points": self.unique_points,
            "optimality": self.optimality,
            "best_found_at_trial": self.best_found_at,
            "infeasible_trials": self.infeasible_trials,
            "repaired_trials": self.repaired_trials,
            "best_trace": [[t, round(v, 4)] for t, v in self.best_trace],
        }


def build_sampler(name: str, *, seed: int, n_startup_trials: int = 100) -> Any:
    """Construct one of the shipped Optuna samplers.

    ``GPSampler`` and CMA-ES are deliberately absent: a GP over an index space
    with no meaningful metric has nothing to work with, and costs O(n^3) in
    trials.
    """
    import optuna

    with warnings.catch_warnings():
        # BruteForceSampler is flagged experimental upstream.
        warnings.simplefilter("ignore")
        if name == "bruteforce":
            return optuna.samplers.BruteForceSampler(seed=seed)
        if name == "random":
            return optuna.samplers.RandomSampler(seed=seed)
        if name == "tpe":
            return optuna.samplers.TPESampler(
                seed=seed,
                # The structure of this problem is pairwise, so the default
                # independent marginals cannot represent it at all. Multivariate
                # with grouping is the closest TPE gets.
                multivariate=True,
                group=True,
                n_startup_trials=n_startup_trials,
            )
    raise ValueError(f"unknown sampler: {name}")


def _suggest(trial: Any, space: Space) -> dict[str, int]:
    """Ask Optuna for one point in the encoded space."""
    params: dict[str, int] = {}
    if space.exclusive:
        params["assignment"] = trial.suggest_int(
            "assignment", 0, max(0, space.assignment_count - 1)
        )
        assignment = space.assignments[params["assignment"]]
        for slot, bucket in enumerate(assignment.buckets):
            params[f"r_{slot}"] = trial.suggest_int(
                f"r_{slot}", 0, max(0, len(bucket) - 1)
            )
        return params
    # Canonical increasing order kills the k! permutation symmetry, which is
    # worth more here than anywhere else: without it the sampler relearns the
    # same evidence once per slot.
    pool = space.pool
    low = 0
    for slot in range(space.set_size):
        high = len(pool) - (space.set_size - slot)
        high = max(low, high)
        value = trial.suggest_int(f"i_{slot}", low, high)
        params[f"i_{slot}"] = value
        low = value + 1
    return params


def _invalid_trial(study: Any, trial: Any, reason: str) -> InvalidArgument:
    return InvalidArgument(
        f"Stored trial {trial.number} cannot be replayed. {reason}",
        details={"study_name": study.study_name, "trial": trial.number},
        hint="Use a fresh study or restore the original trial history.",
    )


def _replay_params(study: Any, old: Any, trial: Any, space: Space) -> dict[str, int]:
    """Check the exact dynamic parameter names, integer bounds and proposal."""
    try:
        with warnings.catch_warnings():
            # FixedTrial warns about out-of-range inputs. Reject them below,
            # before decode can turn a bad index into a valid member.
            warnings.simplefilter("ignore")
            params = _suggest(trial, space)
    except (IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise _invalid_trial(study, old, "Invalid encoded parameters.") from exc
    bounds = trial.distributions
    if (
        params != old.params
        or bounds != old.distributions
        or any(
            type(value) is not int or not bounds[key].low <= value <= bounds[key].high
            for key, value in old.params.items()
        )
    ):
        raise _invalid_trial(
            study, old, "Parameters disagree with the search space or sampler."
        )
    return params


def _check_replayed_result(study: Any, old: Any, trial: Any, value: float) -> None:
    """Verify the stored realization and score, including infeasible points."""
    expected = trial.user_attrs
    # A caller may attach its own notes. Only the objective's attributes
    # belong to the audit trail. Optional flags must also agree when absent.
    keys = {
        "members",
        "fragments",
        "feasible",
        "terms",
        "infeasible",
        "repaired",
        "violations",
    }
    actual = {key: old.user_attrs[key] for key in keys if key in old.user_attrs}
    # JSON distinguishes booleans from 0/1 and is the persisted representation.
    try:
        actual_json = json.dumps(actual, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise _invalid_trial(study, old, "Invalid scoring attributes.") from exc
    if old.value != value or actual_json != json.dumps(expected, sort_keys=True):
        raise _invalid_trial(
            study, old, "The stored result disagrees with the scored point."
        )


def run_search(
    scorer: SetScorer,
    space: Space,
    *,
    sampler: str,
    sampler_reason: str = "",
    seed: int = 42,
    trials: int = 2000,
    n_startup_trials: int = 100,
    top_k: int = 30,
    diversity_jaccard: float = 0.5,
    storage: str | BaseStorage | None = None,
    study_name: str | None = None,
    check: Callable[[int], None] | None = None,
) -> SearchResult:
    """Search the space and return the best feasible sets.

    ``check`` is called after each trial with the number completed, and may
    raise to abandon the search -- that is how ``--timeout`` bounds an
    exhaustive run over a large space. When resuming, the budget includes past
    completed evaluations. Replay validates those evaluations and restores the
    sampling sequence without appending trials or reporting progress.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    budget = trials_for(space, sampler=sampler, requested_trials=trials)
    seen: dict[tuple[int, ...], SetScore] = {}
    trace: list[tuple[int, float]] = []
    state = {"best": -math.inf, "best_at": 0, "infeasible": 0, "repaired": 0}
    # A persisted study can also contain failed or interrupted trials.
    # Only completed evaluations contribute to the budget and progress.
    done = 0

    def objective(trial: Any) -> float:
        return evaluate(trial, _suggest(trial, space))

    def evaluate(trial: Any, params: dict[str, int]) -> float:
        members = decode(space, params)
        if len(members) < space.set_size:
            state["infeasible"] += 1
            trial.set_user_attr("infeasible", "decode produced too few members")
            return -1e6
        if set(members) != set(_raw_members(space, params)):
            state["repaired"] += 1
            trial.set_user_attr("repaired", True)

        scored = scorer.score_set(members)
        # Audit trail: the repair breaks the bijection between suggested
        # parameters and the evaluated set, so the realized set is recorded.
        trial.set_user_attr("members", list(members))
        trial.set_user_attr("fragments", [scorer.poses[i].fragment_id for i in members])
        trial.set_user_attr("feasible", scored.feasible)
        trial.set_user_attr(
            "terms",
            {
                "quality_sum": round(scored.quality_sum, 4),
                "overlap_penalty": round(scored.overlap_penalty, 4),
                "subpocket_coverage": round(scored.subpocket_coverage, 4),
                "link_coverage": round(scored.link_coverage, 4),
                "merge_bonus": round(scored.merge_bonus, 4),
                "voxel_coverage": (
                    round(scored.voxel_coverage, 4)
                    if scored.voxel_coverage is not None
                    else None
                ),
            },
        )
        if not scored.feasible:
            state["infeasible"] += 1
            trial.set_user_attr("violations", scored.violations)
            return -1e6 + scored.total

        record(scored, done)
        return scored.total

    def record(scored: SetScore, number: int) -> None:
        key = tuple(sorted(scored.members))
        if key not in seen or scored.total > seen[key].total:
            seen[key] = scored
        if scored.total > state["best"]:
            state["best"] = scored.total
            state["best_at"] = number
            trace.append((number, scored.total))

    study = optuna.create_study(
        direction="maximize",
        sampler=build_sampler(sampler, seed=seed, n_startup_trials=n_startup_trials),
        storage=storage,
        study_name=study_name,
        load_if_exists=bool(storage),
    )
    complete = optuna.trial.TrialState.COMPLETE
    active = study
    prior = []
    if storage:
        from dataclasses import asdict

        from spolia.core.hashing import digest

        signature = digest(
            "selection-study.v3",
            sampler,
            seed,
            n_startup_trials,
            optuna.__version__,
            asdict(space),
            scorer.score_fn,
            scorer.mode,
            scorer.score.model_dump(),
            scorer.constraints.model_dump(),
            scorer.n_subpockets,
            scorer.occupied_subpockets,
            scorer.bridgeable,
            scorer.pocket_voxels,
            [mask.tobytes().hex() for mask in scorer.voxel_masks or ()],
            [
                (
                    p.dock_key,
                    p.mode_index,
                    p.fragment_id,
                    p.subpocket,
                    p.quality,
                    p.heavy_coords.tolist(),
                )
                for p in scorer.poses
            ],
        )
        prior = study.get_trials(deepcopy=False)
        stored_signature = study.user_attrs.get("selection_signature")
        if study.directions != [optuna.study.StudyDirection.MAXIMIZE] or (
            (prior or stored_signature is not None) and stored_signature != signature
        ):
            raise InvalidArgument(
                "Stored study belongs to a different selection.",
                details={"study_name": study.study_name},
                hint="Use a fresh study for this shortlist or restore the original configuration.",
            )
        if stored_signature is None:
            study.set_user_attr("selection_signature", signature)
        if prior and sampler != "bruteforce":
            # Storage preserves completed trials, not the sampler's RNG. Replay
            # them in order, then keep using this study so TPE sees the same
            # history and trial numbers even when storage also contains FAILs.
            active = optuna.create_study(direction="maximize", sampler=study.sampler)
        for old in prior:
            if old.state != complete:
                continue
            trial = (
                optuna.trial.FixedTrial(old.params, number=old.number)
                if sampler == "bruteforce"
                else active.ask()
            )
            params = _replay_params(study, old, trial, space)
            value = evaluate(trial, params)
            _check_replayed_result(study, old, trial, value)
            if isinstance(trial, optuna.trial.Trial):
                active.tell(trial, value)
            done += 1
    if sampler == "bruteforce":
        # The dynamic search space is already enumerable. Asking Optuna to
        # reconstruct its search tree from all preceding trials on every
        # suggestion makes this quadratic. FixedTrial uses the same objective,
        # bounds and audit attributes as every other sampler.
        previous = _complete_points(prior, complete)
        remaining = budget - len(previous)
        number = len(prior)
        for params in enumerate_points(space):
            if remaining <= 0:
                break
            if previous and tuple(sorted(params.items())) in previous:
                continue
            trial = optuna.trial.FixedTrial(params, number=number)
            value = objective(trial)
            study.add_trial(
                optuna.trial.create_trial(
                    params=trial.params,
                    distributions=trial.distributions,
                    user_attrs=trial.user_attrs,
                    value=value,
                )
            )
            remaining -= 1
            number += 1
            done += 1
            if check is not None:
                check(done)
    elif done < budget:

        def on_trial_complete(_study: Any, trial: Any) -> None:
            nonlocal done
            if active is not study:
                # Checkpoint new evaluations before the deadline callback.
                study.add_trial(trial)
            if trial.state == complete:
                done += 1
                if check is not None:
                    check(done)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            active.optimize(
                objective, n_trials=budget - done, n_jobs=1, callbacks=[on_trial_complete]
            )

    ranked = sorted(seen.values(), key=lambda s: -s.total)
    top = _diverse(ranked, scorer, top_k=top_k, jaccard=diversity_jaccard)
    finished = study.get_trials(deepcopy=False, states=(complete,))
    completed = len(finished)
    if completed != done:
        raise InvalidArgument(
            "The stored trial history changed during selection.",
            details={
                "study_name": study.study_name,
                "expected": done,
                "found": completed,
            },
            hint="Use a separate study for each simultaneous search.",
        )
    unique_points = len(_complete_points(finished, complete))
    exhausted = sampler == "bruteforce" and space.size > 0 and unique_points == space.size

    result = SearchResult(
        sampler=sampler,
        sampler_reason=sampler_reason,
        trials=completed,
        unique_points=unique_points,
        space_size=space.size,
        optimality="proven" if exhausted else "not_proven",
        best=ranked[0] if ranked else None,
        top=top,
        best_trace=trace,
        best_found_at=int(state["best_at"]),
        infeasible_trials=int(state["infeasible"]),
        repaired_trials=int(state["repaired"]),
    )
    _add_warnings(result, completed=completed)
    return result


def _complete_points(
    trials: list[Any], complete: Any
) -> set[tuple[tuple[str, int], ...]]:
    """Count evaluated parameter points, including infeasible combinations.

    Repeated trials and repairs are distinct concepts. Count suggestions
    before repair, never missing or failed results from an interrupted study.
    """
    return {tuple(sorted(t.params.items())) for t in trials if t.state == complete}


def _raw_members(space: Space, params: dict[str, int]) -> tuple[int, ...]:
    """The members the parameters name before any repair."""
    if space.exclusive:
        assignment = space.assignments[params["assignment"]]
        return assignment.fixed + tuple(
            bucket[params.get(f"r_{slot}", 0) % len(bucket)]
            for slot, bucket in enumerate(assignment.buckets)
        )
    return tuple(space.pool[params[f"i_{slot}"]] for slot in range(space.set_size))


def _diverse(
    ranked: list[SetScore], scorer: SetScorer, *, top_k: int, jaccard: float
) -> list[SetScore]:
    """Top-k with a diversity filter.

    Never one winning set: differences below ~0.5 kcal/mol are inside Vina's
    noise, so a single "optimum" would be false precision. Sets sharing more
    than ``jaccard`` of their fragments are near-duplicates of one hypothesis.
    """
    out: list[SetScore] = []
    for cand in ranked:
        cand_frags = {scorer.poses[i].fragment_id for i in cand.members}
        if any(
            _jaccard(cand_frags, {scorer.poses[i].fragment_id for i in kept.members})
            > jaccard
            for kept in out
        ):
            continue
        out.append(cand)
        if len(out) >= top_k:
            break
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _add_warnings(result: SearchResult, *, completed: int) -> None:
    """The warnings that replace beam search's optimality proof.

    All of them are warnings, never errors: a small space where TPE and random
    both reach the same exact answer is a correct outcome, and failing it would
    be wrong.
    """
    if result.optimality != "proven":
        result.warnings.append(
            {
                "code": "OPTUNA_NOT_EXHAUSTIVE",
                "message": (
                    f"The {result.sampler} sampler covered {result.unique_points} of "
                    f"{result.space_size} encoded points, so this set is the "
                    f"best found, not the best that exists."
                ),
                "hint": (
                    "Lower --per-subpocket to bring the space within "
                    "--bruteforce-budget and get a proof, or raise --trials to "
                    "search longer. result.search.optimality reports which you got."
                ),
            }
        )
    if completed and result.best is not None:
        late = completed - int(completed * LATE_BEST_FRACTION)
        if result.best_found_at >= late and result.sampler != "bruteforce":
            result.warnings.append(
                {
                    "code": "OPTUNA_UNDER_BUDGETED",
                    "message": (
                        f"The best set was first found at trial "
                        f"{result.best_found_at} of {completed}, in the last "
                        f"{int(LATE_BEST_FRACTION * 100)}% of the run, which "
                        f"suggests the search was still improving when it stopped."
                    ),
                    "hint": "Raise --trials and re-run; selection is cheap to repeat.",
                }
            )


def compare_against_random(
    scorer: SetScorer,
    space: Space,
    *,
    seed: int,
    trials: int,
    top_k: int,
    diversity_jaccard: float,
    primary: str = "tpe",
    n_startup_trials: int = 100,
    check: Callable[[int], None] | None = None,
    completed: int = 0,
) -> dict[str, Any]:
    """Run the primary sampler and random search on the same shortlist.

    This is shipped as a first-class feature because the honest answer is
    sometimes "random did just as well", and that has been measured on this
    problem shape. The deadline and trial counter span the initial selection
    and both control runs.
    """
    if primary == "random":
        primary = "tpe"

    def check_progress(done: int) -> None:
        if check is not None:
            check(completed + done)

    out: dict[str, Any] = {}
    scores: dict[str, float] = {}
    for name in (primary, "random"):
        res = run_search(
            scorer,
            space,
            sampler=name,
            n_startup_trials=n_startup_trials,
            sampler_reason="--compare",
            seed=seed,
            trials=trials,
            top_k=top_k,
            diversity_jaccard=diversity_jaccard,
            check=check_progress if check is not None else None,
        )
        completed += res.trials
        out[name] = {
            **res.describe(),
            "best_score": round(res.best.total, 4) if res.best else None,
        }
        if res.best is not None:
            scores[name] = res.best.total

    verdict = "inconclusive"
    warning: dict[str, str] | None = None
    if len(scores) == 2:
        gap = scores[primary] - scores["random"]
        out["gap"] = round(gap, 6)
        if abs(gap) <= SAME_SCORE_EPS:
            verdict = "no_better_than_random"
            warning = {
                "code": "OPTUNA_NO_BETTER_THAN_RANDOM",
                "message": (
                    f"The {primary} sampler and random search reached the same "
                    f"best score ({scores[primary]:.4f}), so the sampler added "
                    f"nothing on this problem."
                ),
                "hint": (
                    "This is expected when the space is small enough that both "
                    "find the same answer -- check result.search.optimality. If "
                    "the space is large, lower --per-subpocket for an exhaustive "
                    "run instead of trusting the surrogate."
                ),
            }
        elif gap > 0:
            verdict = f"{primary}_better"
        else:
            verdict = "random_better"
            warning = {
                "code": "OPTUNA_NO_BETTER_THAN_RANDOM",
                "message": (
                    f"Random search beat {primary} by {abs(gap):.4f}, so the "
                    f"surrogate is not helping on this problem."
                ),
                "hint": (
                    "Lower --per-subpocket for an exhaustive run, or raise "
                    "--trials. Do not read the sampler choice as a quality signal."
                ),
            }
    out["verdict"] = verdict
    if warning:
        out["warning"] = warning
    return out
