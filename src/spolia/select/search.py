"""Optuna search over the encoded space.

Optuna is the only optimizer, which means the guarantees beam search used to
provide have to come from somewhere else. They come from three places:

* ``BruteForceSampler`` when the space fits the budget, which *proves*
  optimality within the shortlist;
* ``RandomSampler`` as a control, because TPE has been measured scoring
  identically to random on this problem shape;
* three warnings that state when the answer is not proven, not better than
  random, or probably under-budgeted.

Nothing here claims more than it can show. ``optimality`` is ``proven`` only
after an exhaustive run completed.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from spolia.scoring import SetScore, SetScorer
from spolia.select.space import Space, decode, trials_for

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
    extra: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return {
            "sampler": self.sampler,
            "sampler_reason": self.sampler_reason,
            "trials": self.trials,
            "space_size": self.space_size,
            "optimality": self.optimality,
            "best_found_at_trial": self.best_found_at,
            "infeasible_trials": self.infeasible_trials,
            "repaired_trials": self.repaired_trials,
            "best_trace": [[t, round(v, 4)] for t, v in self.best_trace],
        }


def build_sampler(name: str, *, seed: int, constraints_func: Any = None) -> Any:
    """Construct one of the shipped Optuna samplers.

    ``GPSampler`` and CMA-ES are deliberately absent: a GP over an index space
    with no meaningful metric has nothing to work with, and costs O(n^3) in
    trials.
    """
    import optuna

    with warnings.catch_warnings():
        # BruteForceSampler is flagged experimental upstream; we rely on it for
        # exactness and pin the Optuna version, so the notice is noise here.
        warnings.simplefilter("ignore")
        if name == "bruteforce":
            return optuna.samplers.BruteForceSampler(seed=seed)
        if name == "random":
            return optuna.samplers.RandomSampler(seed=seed)
        if name == "nsga2":
            return optuna.samplers.NSGAIISampler(
                seed=seed, constraints_func=constraints_func
            )
        if name == "tpe":
            return optuna.samplers.TPESampler(
                seed=seed,
                # The structure of this problem is pairwise, so the default
                # independent marginals cannot represent it at all. Multivariate
                # with grouping is the closest TPE gets.
                multivariate=True,
                group=True,
                constraints_func=constraints_func,
            )
    raise ValueError(f"unknown sampler: {name}")


def _suggest(trial: Any, space: Space) -> dict[str, int]:
    """Ask Optuna for one point in the encoded space."""
    params: dict[str, int] = {}
    if space.exclusive:
        params["assignment"] = trial.suggest_int(
            "assignment", 0, max(0, len(space.assignments) - 1)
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
        params[f"i_{slot}"] = pool[value] if value < len(pool) else pool[-1]
        low = value + 1
    return params


def run_search(
    scorer: SetScorer,
    space: Space,
    *,
    sampler: str,
    sampler_reason: str = "",
    seed: int = 42,
    trials: int = 2000,
    top_k: int = 30,
    diversity_jaccard: float = 0.5,
    storage: str | None = None,
    study_name: str | None = None,
    check: Callable[[int], None] | None = None,
) -> SearchResult:
    """Search the space and return the best feasible sets.

    ``check`` is called after each trial with the number completed, and may
    raise to abandon the search -- that is how ``--timeout`` bounds an
    exhaustive run over a large space.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    budget = trials_for(space, sampler=sampler, requested_trials=trials)
    seen: dict[tuple[int, ...], SetScore] = {}
    trace: list[tuple[int, float]] = []
    state = {"best": -math.inf, "best_at": 0, "infeasible": 0, "repaired": 0}

    def objective(trial: Any) -> float:
        params = _suggest(trial, space)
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
            },
        )
        if not scored.feasible:
            state["infeasible"] += 1
            trial.set_user_attr("violations", scored.violations)
            return -1e6 + scored.total

        key = tuple(sorted(members))
        if key not in seen or scored.total > seen[key].total:
            seen[key] = scored
        if scored.total > state["best"]:
            state["best"] = scored.total
            state["best_at"] = trial.number
            trace.append((trial.number, scored.total))
        return scored.total

    study = optuna.create_study(
        direction="maximize",
        sampler=build_sampler(sampler, seed=seed),
        storage=storage,
        study_name=study_name,
        load_if_exists=bool(storage),
    )
    exhausted = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # trial.number, not len(study.trials): the latter calls
            # get_trials(deepcopy=True), so counting this way copied the whole
            # history on every trial -- quadratic, and measurable (0.97s vs
            # 0.10s over 300 trials).
            callbacks = (
                [lambda study, trial: check(trial.number + 1)]
                if check is not None
                else None
            )
            study.optimize(objective, n_trials=budget, n_jobs=1, callbacks=callbacks)
        exhausted = sampler == "bruteforce"
    except RuntimeError as exc:
        # BruteForceSampler raises once the space is covered in some versions.
        if "exhausted" not in str(exc).lower():
            raise
        exhausted = True

    ranked = sorted(seen.values(), key=lambda s: -s.total)
    top = _diverse(ranked, scorer, top_k=top_k, jaccard=diversity_jaccard)
    completed = len(study.trials)

    result = SearchResult(
        sampler=sampler,
        sampler_reason=sampler_reason,
        trials=completed,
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


def _raw_members(space: Space, params: dict[str, int]) -> tuple[int, ...]:
    """The members the parameters name before any repair."""
    if space.exclusive:
        assignment = space.assignments[params["assignment"]]
        return tuple(
            bucket[params.get(f"r_{slot}", 0) % len(bucket)]
            for slot, bucket in enumerate(assignment.buckets)
        )
    return tuple(params.get(f"i_{slot}", -1) for slot in range(space.set_size))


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
                    f"The {result.sampler} sampler sampled {completed} of "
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
) -> dict[str, Any]:
    """Run the primary sampler and random search on the same shortlist.

    This is shipped as a first-class feature because the honest answer is
    sometimes "random did just as well", and that has been measured on this
    problem shape. Without the control there is no way to tell.
    """
    out: dict[str, Any] = {}
    scores: dict[str, float] = {}
    for name in (primary, "random"):
        res = run_search(
            scorer,
            space,
            sampler=name,
            sampler_reason="--compare",
            seed=seed,
            trials=trials,
            top_k=top_k,
            diversity_jaccard=diversity_jaccard,
        )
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
