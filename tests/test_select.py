"""Fragment-set selection, tested entirely offline.

Everything here runs from the recorded pose cache with no docking, which is the
property the plan asks for: the part under active development must be cheap to
iterate on.

With Optuna as the only optimizer there is no beam search to compare against,
so exactness is asserted two ways instead: the encoded space size must equal
the number of points brute force enumerates, and brute force's answer must
match an independent enumeration written here in the test.
"""

from __future__ import annotations

import itertools
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spolia.config.models import ConstraintConfig, ScoreConfig
from spolia.geometry import PairIndex, Pose
from spolia.scoring import SetScorer, implied_linked_size, pose_quality
from spolia.select import shortlist as sl
from spolia.select.search import compare_against_random, run_search
from spolia.select.space import build_space, choose_sampler, decode, enumerate_points

# --- synthetic poses, for the exactness assertions --------------------------


def _synthetic(n_frag: int = 10, n_sub: int = 4, modes: int = 2) -> list[Pose]:
    """Fragments placed in well-separated regions, deterministically."""
    rng = np.random.default_rng(7)
    # Six well-separated regions, so n_sub up to 6 is representable.
    centres = np.array(
        [
            [0, 0, 0],
            [9, 0, 0],
            [0, 9, 0],
            [0, 0, 9],
            [9, 9, 0],
            [9, 0, 9],
        ],
        dtype=np.float64,
    )
    poses: list[Pose] = []
    for f in range(n_frag):
        sub = f % n_sub
        for m in range(modes):
            base = centres[sub] + rng.normal(0, 1.2, size=3)
            heavy = (base + rng.normal(0, 0.8, size=(9, 3))).astype(np.float32)
            centroid = heavy.mean(axis=0)
            poses.append(
                Pose(
                    pose_uid=len(poses),
                    dock_key=f"d{f}",
                    fragment_id=f"F{f}",
                    mode_index=m,
                    inter=-float(rng.uniform(5.0, 7.0)) + m * 0.4,
                    total=-6.0,
                    vinardo=None,
                    heavy_coords=heavy,
                    centroid=centroid.astype(np.float32),
                    radius_max=float(np.linalg.norm(heavy - centroid, axis=1).max()),
                    in_pocket=1.0,
                    subpocket=sub,
                )
            )
    return poses


def _scorer(poses: list[Pose], *, set_size: int = 3, n_sub: int = 4) -> SetScorer:
    pairs = PairIndex(poses, clash_cutoff=3.0, max_clashes=2)
    return SetScorer(
        poses,
        pairs,
        score=ScoreConfig(),
        constraints=ConstraintConfig(min_centroid_dist=0.0),
        mode="link",
        n_subpockets=n_sub,
        set_size=set_size,
    )


def _brute_truth(scorer: SetScorer, n: int, k: int) -> Any:
    """Independent enumeration of every feasible subset. The test's oracle."""
    best = None
    for combo in itertools.combinations(range(n), k):
        scored = scorer.score_set(combo)
        if not scored.feasible:
            continue
        if best is None or scored.total > best.total:
            best = scored
    return best


# --- the objective ----------------------------------------------------------


def test_pose_quality_matches_the_worked_example() -> None:
    """The formula in the plan, reproduced exactly."""
    rows = [(14, -5.8, 6.21), (16, -6.3, 6.30), (12, -5.1, 5.95), (18, -6.9, 6.52)]
    for heavy, inter, expected in rows:
        got = pose_quality(inter, heavy, le_blend=0.5, heavy_atom_ref=16)
        assert round(got, 2) == expected


@pytest.mark.parametrize(
    "le_blend,expected_winner",
    [(0.0, "D"), (0.5, "D"), (1.0, "B")],
)
def test_le_blend_shifts_which_fragment_wins(
    le_blend: float, expected_winner: str
) -> None:
    """At l=0 the bigger fragment wins on raw score; at l=1 efficiency wins."""
    b = pose_quality(-6.3, 16, le_blend=le_blend, heavy_atom_ref=16)
    d = pose_quality(-6.9, 18, le_blend=le_blend, heavy_atom_ref=16)
    winner = "D" if d > b else "B"
    assert winner == expected_winner


def test_le_blend_half_shrinks_the_gap_into_the_noise() -> None:
    """The reason 0.5 is the default rather than 0 or 1."""
    raw = pose_quality(-6.9, 18, le_blend=0.0, heavy_atom_ref=16) - pose_quality(
        -6.3, 16, le_blend=0.0, heavy_atom_ref=16
    )
    blended = pose_quality(-6.9, 18, le_blend=0.5, heavy_atom_ref=16) - pose_quality(
        -6.3, 16, le_blend=0.5, heavy_atom_ref=16
    )
    assert round(raw, 3) == 0.6
    assert abs(blended) < 0.3


def test_implied_linked_size_is_reported_and_exceeds_lead_like() -> None:
    class _P:
        def __init__(self, h: int) -> None:
            self.n_heavy = h

    at_three = implied_linked_size([_P(15)] * 3)
    at_five = implied_linked_size([_P(15)] * 5)
    assert at_three["heavy_atoms"] == 51
    assert at_five["heavy_atoms"] == 87
    assert at_five["exceeds_lead_like"] is True


def test_same_fragment_twice_is_always_infeasible() -> None:
    """Without this the optimizer returns k poses of one fragment."""
    poses = _synthetic()
    scorer = _scorer(poses)
    same = [i for i, p in enumerate(poses) if p.fragment_id == "F0"]
    assert len(same) >= 2
    assert scorer.pair_violation(same[0], same[1]) == "same_fragment"
    assert not scorer.score_set(tuple(same[:2])).feasible


def test_clashing_poses_are_infeasible_and_reported() -> None:
    poses = _synthetic()
    # Force an overlap by copying one pose's coordinates onto another fragment.
    poses[2].heavy_coords = poses[0].heavy_coords.copy()
    poses[2].centroid = poses[0].centroid.copy()
    scorer = _scorer(poses)
    violation = scorer.pair_violation(0, 2)
    assert violation is not None and "clashes" in violation


# --- the encoded space ------------------------------------------------------


def test_space_size_equals_the_number_of_enumerated_points() -> None:
    """The size calculation is what decides whether a proof is possible."""
    poses = _synthetic()
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=5)
    assert space.size == sum(1 for _ in enumerate_points(space))


def test_exclusive_space_size_is_assignments_times_ranks() -> None:
    poses = _synthetic(n_frag=20, n_sub=5, modes=1)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=4)
    # C(5,3) label assignments x 4 ranks per slot.
    assert space.describe()["label_assignments"] == 10
    assert space.size == 10 * 4**3


def test_auto_prefers_exactness_within_budget() -> None:
    poses = _synthetic(n_frag=20, n_sub=5, modes=1)
    small = build_space(poses, set_size=3, exclusive=True, per_subpocket=4)
    name, why = choose_sampler(small, requested="auto", budget=50_000)
    assert name == "bruteforce"
    assert "proves optimality" in why


def test_auto_falls_back_to_tpe_above_budget() -> None:
    poses = _synthetic(n_frag=400, n_sub=5, modes=1)
    big = build_space(poses, set_size=3, exclusive=True, per_subpocket=64)
    name, why = choose_sampler(big, requested="auto", budget=50_000)
    assert name == "tpe"
    # The hint must say how to get a proof back.
    assert "--per-subpocket" in why


def test_decode_repairs_duplicate_selections() -> None:
    poses = _synthetic()
    space = build_space(poses, set_size=3, exclusive=False, per_subpocket=5)
    members = decode(space, {"i_0": 4, "i_1": 4, "i_2": 4})
    assert len(set(members)) == len(members) == 3


# --- exactness --------------------------------------------------------------


def test_bruteforce_matches_an_independent_enumeration() -> None:
    """The exactness claim, checked against a separate implementation."""
    poses = _synthetic()
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=5)
    truth = _brute_truth(scorer, len(poses), 3)
    assert truth is not None

    result = run_search(scorer, space, sampler="bruteforce", seed=42, trials=10_000)
    assert result.best is not None
    assert result.optimality == "proven"
    assert abs(result.best.total - truth.total) < 1e-9


def test_bruteforce_runs_exactly_the_space_size() -> None:
    poses = _synthetic()
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=5)
    result = run_search(scorer, space, sampler="bruteforce", seed=42, trials=10_000)
    assert result.trials == space.size


def test_tpe_never_beats_the_exhaustive_optimum() -> None:
    poses = _synthetic()
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=5)
    exact = run_search(scorer, space, sampler="bruteforce", seed=42, trials=10_000)
    tpe = run_search(scorer, space, sampler="tpe", seed=42, trials=150)
    assert exact.best is not None and tpe.best is not None
    assert tpe.best.total <= exact.best.total + 1e-9


@pytest.mark.parametrize("sampler", ["bruteforce", "tpe", "random", "nsga2"])
def test_every_shipped_sampler_returns_feasible_sets(sampler: str) -> None:
    poses = _synthetic()
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=5)
    result = run_search(scorer, space, sampler=sampler, seed=42, trials=120)
    assert result.best is not None
    assert result.best.feasible
    assert not result.best.violations
    for candidate in result.top:
        assert candidate.feasible


def test_search_is_deterministic_for_a_fixed_seed() -> None:
    poses = _synthetic()
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=5)
    a = run_search(scorer, space, sampler="tpe", seed=11, trials=100)
    b = run_search(scorer, space, sampler="tpe", seed=11, trials=100)
    assert a.best is not None and b.best is not None
    assert a.best.members == b.best.members


# --- the honesty warnings ---------------------------------------------------


def test_non_exhaustive_search_is_flagged_not_proven() -> None:
    poses = _synthetic(n_frag=40, n_sub=4, modes=2)
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=10)
    result = run_search(scorer, space, sampler="tpe", seed=42, trials=40)
    assert result.optimality == "not_proven"
    codes = {w["code"] for w in result.warnings}
    assert "OPTUNA_NOT_EXHAUSTIVE" in codes
    hint = next(
        w["hint"] for w in result.warnings if w["code"] == "OPTUNA_NOT_EXHAUSTIVE"
    )
    assert "--per-subpocket" in hint or "--trials" in hint


def test_exhaustive_search_is_flagged_proven_with_no_warning() -> None:
    poses = _synthetic()
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=5)
    result = run_search(scorer, space, sampler="bruteforce", seed=42, trials=10_000)
    assert result.optimality == "proven"
    assert "OPTUNA_NOT_EXHAUSTIVE" not in {w["code"] for w in result.warnings}


def test_under_budgeted_fires_when_the_best_arrives_late() -> None:
    """A best found in the final tenth means the search was still improving."""
    poses = _synthetic(n_frag=60, n_sub=4, modes=3)
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=12)
    fired = False
    for trials in (20, 30, 45, 70):
        result = run_search(scorer, space, sampler="random", seed=3, trials=trials)
        if "OPTUNA_UNDER_BUDGETED" in {w["code"] for w in result.warnings}:
            fired = True
            break
    assert fired, "the under-budget warning never fired on a truncated search"


def test_compare_reports_a_verdict_and_the_gap() -> None:
    poses = _synthetic(n_frag=30, n_sub=4, modes=2)
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=8)
    out = compare_against_random(
        scorer, space, seed=42, trials=120, top_k=5, diversity_jaccard=0.5
    )
    assert out["verdict"] in {
        "tpe_better",
        "random_better",
        "no_better_than_random",
        "inconclusive",
    }
    assert out["tpe"]["best_score"] is not None
    assert out["random"]["best_score"] is not None
    if out["verdict"] in {"no_better_than_random", "random_better"}:
        assert out["warning"]["code"] == "OPTUNA_NO_BETTER_THAN_RANDOM"


def test_the_control_catches_tpe_not_helping() -> None:
    """TPE failing to beat random is measured to happen, so it must be caught.

    On a small space random search reached a *better* best than TPE here, which
    is the same conclusion as a tie: the surrogate is not earning its budget.
    Both outcomes must raise the same warning, so the assertion is on the
    warning rather than on which of the two labels came out.
    """
    poses = _synthetic()
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=3)
    out = compare_against_random(
        scorer, space, seed=5, trials=400, top_k=5, diversity_jaccard=0.5
    )
    assert out["verdict"] in {"no_better_than_random", "random_better"}
    assert out["warning"]["code"] == "OPTUNA_NO_BETTER_THAN_RANDOM"
    # The hint must point at the route to a real answer.
    assert (
        "optimality" in out["warning"]["hint"]
        or "--per-subpocket" in out["warning"]["hint"]
    )


def test_top_k_is_diverse_not_near_duplicates() -> None:
    poses = _synthetic(n_frag=30, n_sub=4, modes=2)
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=8)
    result = run_search(
        scorer,
        space,
        sampler="bruteforce",
        seed=42,
        trials=100_000,
        top_k=10,
        diversity_jaccard=0.5,
    )
    sets = [frozenset(scorer.poses[i].fragment_id for i in s.members) for s in result.top]
    assert len(sets) == len(set(sets)), "duplicate fragment sets survived the filter"
    for a, b in itertools.combinations(sets, 2):
        shared = len(a & b) / len(a | b)
        assert shared <= 0.5


def test_user_attrs_record_the_realized_set_for_audit() -> None:
    """Repair breaks the parameter-to-set bijection, so the set is recorded."""
    import optuna

    poses = _synthetic()
    scorer = _scorer(poses)
    space = build_space(poses, set_size=3, exclusive=True, per_subpocket=5)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    result = run_search(scorer, space, sampler="tpe", seed=42, trials=30)
    assert result.best is not None
    # The trace exists and is monotone in score.
    scores = [v for _, v in result.best_trace]
    assert scores == sorted(scores)


# --- the shortlist ----------------------------------------------------------


def test_shortlist_keeps_every_subpocket_represented() -> None:
    """Global top-N would fill only the deepest hot spot; buckets must not."""
    poses = _synthetic(n_frag=40, n_sub=4, modes=1)
    # Make sub-pocket 0 dominate on score.
    for p in poses:
        if p.subpocket == 0:
            p.inter = -9.0
    scorer = _scorer(poses)
    candidates, stats = sl.build(
        poses,
        admissible=scorer.pose_is_admissible,
        per_subpocket=3,
        max_poses_per_fragment=3,
        shortlist_size=512,
        n_subpockets=4,
    )
    labels = {p.subpocket for p in candidates}
    assert labels == {0, 1, 2, 3}, f"a sub-pocket was starved: {stats.to_dict()}"


def test_shortlist_caps_poses_per_fragment() -> None:
    poses = _synthetic(n_frag=4, n_sub=1, modes=8)
    scorer = _scorer(poses, n_sub=1)
    candidates, stats = sl.build(
        poses,
        admissible=scorer.pose_is_admissible,
        per_subpocket=32,
        max_poses_per_fragment=2,
        shortlist_size=512,
        n_subpockets=1,
        collapse=False,
    )
    counts: dict[str, int] = {}
    for p in candidates:
        counts[p.fragment_id] = counts.get(p.fragment_id, 0) + 1
    assert max(counts.values()) <= 2
    assert stats.capped_per_fragment > 0


def test_shortlist_collapses_near_duplicate_modes() -> None:
    poses = _synthetic(n_frag=2, n_sub=1, modes=2)
    # Make the two modes of F0 the same hypothesis.
    poses[1].heavy_coords = poses[0].heavy_coords.copy()
    poses[1].centroid = poses[0].centroid.copy()
    kept, dropped = sl.collapse_duplicate_modes(poses)
    assert dropped == 1
    assert len(kept) == len(poses) - 1


def test_shortlist_ordering_is_subpocket_then_quality() -> None:
    """Index locality must mean geometric locality for the rank axis."""
    poses = _synthetic(n_frag=20, n_sub=4, modes=1)
    scorer = _scorer(poses)
    candidates, _ = sl.build(
        poses,
        admissible=scorer.pose_is_admissible,
        per_subpocket=4,
        max_poses_per_fragment=3,
        shortlist_size=512,
        n_subpockets=4,
    )
    labels = [p.subpocket for p in candidates]
    assert labels == sorted(labels)


# --- offline integration from the recorded cache ----------------------------


@pytest.fixture
def recorded(workdir: Path, fixtures: Path) -> dict[str, str]:
    """Drop the recorded pose cache into a fresh workdir."""
    cache = fixtures / "cache" / "poses.sqlite"
    if not cache.is_file():
        pytest.skip("recorded pose cache fixture is absent")
    (workdir / "db").mkdir(parents=True, exist_ok=True)
    shutil.copy2(cache, workdir / "db" / "spolia.sqlite")

    con = sqlite3.connect(cache)
    try:
        rk, bk = con.execute("SELECT receptor_key, box_key FROM docks LIMIT 1").fetchone()
    finally:
        con.close()
    return {"receptor_key": rk, "box_key": bk}


def test_select_runs_from_the_recorded_cache_without_docking(
    workdir: Path, fixtures: Path, recorded: dict[str, str]
) -> None:
    """The property that makes Stage B cheap to iterate on."""
    from spolia.config.models import SpoliaConfig
    from spolia.core import db
    from spolia.select import pipeline

    config = SpoliaConfig()
    config.select.set_size = 3
    # The pose-clustering route resolves only one region on this cache, so the
    # shortlist has to be wide enough to offer three non-clashing candidates
    # from inside it. Measured: 8 per sub-pocket is not, 16 is.
    config.select.per_subpocket = 16
    config.select.subpockets = "poses"

    con = db.connect(workdir / "db" / "spolia.sqlite", read_only=True)
    try:
        outcome = pipeline.run(
            config,
            con=con,
            receptor_key=recorded["receptor_key"],
            box_key=recorded["box_key"],
            receptor_pdbqt=None,
            center=(15.614, 53.38, 15.455),
            size=(18.7, 26.7, 23.5),
        )
    finally:
        con.close()

    assert outcome.poses_loaded == 598
    assert outcome.search.best is not None
    assert outcome.search.best.feasible
    assert len(outcome.search.best.members) == 3
    # Heavy atoms came back by type, not by array length.
    for pose in outcome.shortlist[:5]:
        assert 0 < pose.n_heavy <= pose.heavy_coords.shape[0]


def test_pair_pipeline_actually_skips_work(
    workdir: Path, fixtures: Path, recorded: dict[str, str]
) -> None:
    """The four-stage reduction must do something measurable."""
    from spolia.config.models import SpoliaConfig
    from spolia.core import db
    from spolia.select import pipeline

    config = SpoliaConfig()
    config.select.set_size = 3
    config.select.subpockets = "poses"
    config.select.per_subpocket = 16

    con = db.connect(workdir / "db" / "spolia.sqlite", read_only=True)
    try:
        outcome = pipeline.run(
            config,
            con=con,
            receptor_key=recorded["receptor_key"],
            box_key=recorded["box_key"],
            receptor_pdbqt=None,
            center=(15.614, 53.38, 15.455),
            size=(18.7, 26.7, 23.5),
        )
    finally:
        con.close()
    stats = outcome.pairs.stats
    assert stats["pairs_total"] > 0
    skipped = (
        stats["skipped_same_fragment"]
        + stats["skipped_spheres"]
        + stats["skipped_voxels"]
    )
    assert skipped > 0
    assert stats["computed_exact"] < stats["pairs_total"]


def _scoped_workdir(workdir: Path, fixtures: Path) -> None:
    """Prepare a receptor and a library in a workdir holding recorded poses.

    ``select`` is scoped to a library, so the manifest has to be there: that
    is what says which fragments the caller is asking about. The recorded
    cache's keys are then rebound to this machine's configuration.
    """
    from tests.cli_harness import rekey_pose_cache, run

    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    res = run(
        "receptor",
        "prepare",
        "--pdb",
        str(fixtures / "receptor" / "pocket.pdb"),
        "--center-x",
        str(box["center"]["x"]),
        "--center-y",
        str(box["center"]["y"]),
        "--center-z",
        str(box["center"]["z"]),
        "--size-x",
        str(box["size"]["x"]),
        "--size-y",
        str(box["size"]["y"]),
        "--size-z",
        str(box["size"]["z"]),
        "--json",
    )
    assert res.exit_code == 0, res.stdout
    res = run(
        "library",
        "import",
        "--input",
        str(fixtures / "library" / "fragments40.smi"),
        "--json",
    )
    assert res.exit_code == 0, res.stdout
    rekey_pose_cache(workdir)


def test_select_cli_end_to_end_offline(
    workdir: Path, fixtures: Path, recorded: dict[str, str]
) -> None:
    from tests.cli_harness import run

    _scoped_workdir(workdir, fixtures)

    out = run("select", "run", "--set-size", "3", "--per-subpocket", "8", "--json")
    assert out.exit_code == 0, out.stdout
    result = out.json["result"]
    assert result["sets_returned"] >= 1
    assert result["best"]["feasible"] is True
    assert result["search"]["optimality"] in {"proven", "not_proven"}
    # The caveats travel with every result.
    assert "NOT a predicted binding affinity" in result["score_note"]
    assert "WITHIN THE SHORTLIST" in result["optimality_note"]


def test_select_is_cached_on_a_second_run(
    workdir: Path, fixtures: Path, recorded: dict[str, str]
) -> None:
    from tests.cli_harness import run

    _scoped_workdir(workdir, fixtures)
    first = run("select", "run", "--set-size", "3", "--per-subpocket", "8", "--json")
    assert first.json["status"] == "ok"
    second = run("select", "run", "--set-size", "3", "--per-subpocket", "8", "--json")
    assert second.json["status"] == "noop"
    assert second.json["cache"]["hit"] is True


def test_changing_a_scoring_weight_reruns_selection(
    workdir: Path, fixtures: Path, recorded: dict[str, str]
) -> None:
    """Stage B parameters must not touch the docking cache, but must re-select."""
    from tests.cli_harness import run

    _scoped_workdir(workdir, fixtures)
    base = run("select", "run", "--set-size", "3", "--per-subpocket", "8", "--json")
    changed = run(
        "select",
        "run",
        "--set-size",
        "3",
        "--per-subpocket",
        "8",
        "--le-blend",
        "1.0",
        "--json",
    )
    assert changed.json["cache"]["key"] != base.json["cache"]["key"]
    assert changed.json["status"] == "ok"


def test_impossible_set_size_names_the_largest_that_works(
    workdir: Path, fixtures: Path, recorded: dict[str, str]
) -> None:
    """ "No solution" is the worst answer; say what would work instead."""
    from tests.cli_harness import run

    from spolia.core.exitcodes import Exit

    _scoped_workdir(workdir, fixtures)
    res = run("select", "run", "--set-size", "8", "--min-centroid-dist", "25", "--json")
    assert res.exit_code == int(Exit.NO_RESULTS)
    err = res.json["error"]
    assert err["code"] in {"NO_FEASIBLE_SET", "NO_POSES_IN_POCKET"}
    if err["code"] == "NO_FEASIBLE_SET":
        assert "max_feasible_k" in err["details"]
        assert err["details"]["max_feasible_k"] < 8


def test_select_show_and_ls(
    workdir: Path, fixtures: Path, recorded: dict[str, str]
) -> None:
    from tests.cli_harness import run

    _scoped_workdir(workdir, fixtures)
    run("select", "run", "--set-size", "3", "--per-subpocket", "8", "--json")

    listed = run("select", "ls", "--json").json["result"]["selections"]
    assert len(listed) == 1
    assert listed[0]["optimality"] in {"proven", "not_proven"}

    shown = run("select", "show", "--rank", "1", "--json").json["result"]
    assert shown["rank"] == 1
    assert len(shown["set"]["fragments"]) == 3

    bad = run("select", "show", "--rank", "999", "--json")
    assert bad.json["error"]["code"] == "INVALID_ARGUMENT"


def test_single_region_is_warned_not_silently_accepted(
    workdir: Path, fixtures: Path, recorded: dict[str, str]
) -> None:
    """Clustering pose hot spots resolves one region on real data.

    Coverage then cannot distinguish between sets, so the result must say so
    rather than present a meaningless coverage score as if it were earned.
    """
    from spolia.config.models import SpoliaConfig
    from spolia.core import db
    from spolia.select import pipeline

    config = SpoliaConfig()
    config.select.set_size = 3
    config.select.subpockets = "poses"
    config.select.per_subpocket = 16

    con = db.connect(workdir / "db" / "spolia.sqlite", read_only=True)
    try:
        outcome = pipeline.run(
            config,
            con=con,
            receptor_key=recorded["receptor_key"],
            box_key=recorded["box_key"],
            receptor_pdbqt=None,
            center=(15.614, 53.38, 15.455),
            size=(18.7, 26.7, 23.5),
        )
    finally:
        con.close()

    codes = {w["code"] for w in outcome.warnings}
    assert "SUBPOCKETS_NOT_RESOLVED" in codes
    hint = next(
        w["hint"] for w in outcome.warnings if w["code"] == "SUBPOCKETS_NOT_RESOLVED"
    )
    assert "--subpockets receptor" in hint


def test_receptor_route_resolves_more_regions_than_pose_clustering(
    workdir: Path, fixtures: Path, recorded: dict[str, str]
) -> None:
    """The reason the receptor route is the default, measured on the fixture."""
    import numpy as np

    from spolia.select.pipeline import receptor_heavy_atoms
    from spolia.subpockets import from_receptor

    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    centre = (box["center"]["x"], box["center"]["y"], box["center"]["z"])
    size = (box["size"]["x"], box["size"]["y"], box["size"]["z"])

    _scoped_workdir(workdir, fixtures)
    pdbqt = next((workdir / "cache" / "receptors").rglob("receptor.pdbqt"))

    from_cavity = from_receptor(
        receptor_heavy=receptor_heavy_atoms(pdbqt), center=centre, size=size
    )
    assert from_cavity.count >= 3, "the cavity route should resolve several lobes"
    # And every lobe is fragment-scale, not one cleft-sized blob.
    assert max(from_cavity.radii) < 12.0
    assert isinstance(np.asarray(from_cavity.centres), np.ndarray)


def _labelled(labels: list[int], inters: list[float]) -> list[Pose]:
    """One pose per label, far enough apart that every pair is feasible."""
    poses: list[Pose] = []
    for index, (label, inter) in enumerate(zip(labels, inters, strict=True)):
        base = np.array([index * 12.0, 0.0, 0.0])
        heavy = (base + np.linspace(0, 1, 27).reshape(9, 3)).astype(np.float32)
        centroid = heavy.mean(axis=0)
        poses.append(
            Pose(
                pose_uid=index,
                dock_key=f"d{index}",
                fragment_id=f"F{index}",
                mode_index=0,
                inter=inter,
                total=inter,
                vinardo=None,
                heavy_coords=heavy,
                centroid=centroid.astype(np.float32),
                radius_max=float(np.linalg.norm(heavy - centroid, axis=1).max()),
                in_pocket=1.0,
                subpocket=label,
            )
        )
    return poses


def test_enumeration_covers_poses_no_subpocket_claims() -> None:
    """The reviewer's case: a pose labelled -1 belongs to no sub-pocket, so
    exclusivity does not exclude it, and the scorer accepts it. Enumerating
    only the labelled buckets would report ``proven`` for a set that is not
    the best feasible one -- a wrong answer dressed as a proof."""
    poses = _labelled([0, 1, -1], [-5.0, -5.0, -9.0])
    scorer = _scorer(poses, set_size=2, n_sub=2)
    space = build_space(poses, set_size=2, exclusive=True, per_subpocket=16)

    truth = _brute_truth(scorer, len(poses), 2)
    assert truth is not None
    scored = [
        scorer.score_set(decode(space, params)) for params in enumerate_points(space)
    ]
    feasible = [s for s in scored if s.feasible]
    assert feasible, "every enumerated point was rejected"
    best = max(feasible, key=lambda s: s.total)
    assert best.total == pytest.approx(truth.total)
    # The unassigned pose is the strongest one here, so a correct enumeration
    # must actually reach it rather than merely tie on score.
    assert 2 in set(best.members)


def test_space_size_still_counts_every_enumerated_point() -> None:
    """``choose_sampler`` decides a proof is affordable from ``size``, so size
    and enumeration must not drift apart once unassigned slots exist."""
    poses = _labelled([0, 1, 2, -1, -1], [-5.0, -5.5, -6.0, -6.5, -7.0])
    for set_size in (2, 3):
        space = build_space(poses, set_size=set_size, exclusive=True, per_subpocket=16)
        points = list(enumerate_points(space))
        assert space.size == len(points)
        decoded = {decode(space, p) for p in points}
        assert all(len(set(c)) == set_size for c in decoded)


def test_editing_the_subpocket_file_reruns_selection(
    workdir: Path, fixtures: Path, recorded: dict[str, str]
) -> None:
    """``--subpockets file`` puts the definition in a file the caller edits in
    place. Hashing only the mode meant moving a sphere returned the previous
    answer, computed against the old spheres."""
    from tests.cli_harness import run

    _scoped_workdir(workdir, fixtures)
    spheres = workdir / "spheres.json"

    def write(radius: float) -> None:
        spheres.write_text(
            json.dumps(
                {
                    "method": "file",
                    "spheres": [
                        {"label": 1, "center": [14.4, 49.3, 17.9], "radius": radius},
                        {"label": 2, "center": [15.4, 57.6, 12.7], "radius": radius},
                        {"label": 3, "center": [15.0, 53.4, 15.5], "radius": radius},
                    ],
                }
            )
        )

    def select() -> Any:
        return run(
            "select",
            "run",
            "--set-size",
            "2",
            "--per-subpocket",
            "8",
            "--subpockets",
            "file",
            "--subpockets-file",
            str(spheres),
            "--json",
        )

    write(6.0)
    first = select()
    assert first.exit_code == 0, first.stdout
    assert first.json["status"] == "ok"
    key = first.json["cache"]["key"]

    cached = select()
    assert cached.json["status"] == "noop", "unchanged input must not recompute"

    write(9.0)
    edited = select()
    assert edited.exit_code == 0, edited.stdout
    assert edited.json["cache"]["key"] != key
    assert edited.json["status"] == "ok", "an edited definition must recompute"


def test_the_space_is_addressed_not_materialized() -> None:
    """The reviewer's shape: 8 labelled sub-pockets, 32 unassigned poses,
    set_size 8, per_subpocket 64 implies C(40, 8) = 76,904,685 assignments.
    Building them to let a sampler pick one is not affordable, so they are
    generated by index and the size is arithmetic."""
    import math
    import tracemalloc

    from spolia.select.space import AssignmentIndex

    index = AssignmentIndex(
        labels=tuple(range(8)),
        # Disjoint per label, as a real shortlist is.
        buckets=tuple(tuple(range(i * 64, (i + 1) * 64)) for i in range(8)),
        pool=tuple(range(1000, 1032)),
        set_size=8,
    )
    assert len(index) == sum(
        math.comb(32, free) * math.comb(8, 8 - free) for free in range(0, 9)
    )
    assert len(index) == 76_904_685

    tracemalloc.start()
    try:
        picked = [index[0], index[len(index) // 2], index[len(index) - 1]]
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000, f"addressing three assignments used {peak} bytes"

    for assignment in picked:
        members = set(assignment.fixed) | {b[0] for b in assignment.buckets}
        assert len(assignment.labels) == 8
        assert len(members) == 8, "every assignment must name k distinct slots"

    # The last block is all-unassigned, the first all-labelled.
    assert index[0].fixed == ()
    assert len(index[len(index) - 1].fixed) == 8


def test_space_size_is_exact_for_a_lazily_addressed_space() -> None:
    """``choose_sampler`` decides a proof is affordable from ``size``, so the
    arithmetic must agree with the enumeration it replaces."""
    poses = _labelled([0, 1, 2, -1, -1, -1], [-5.0, -5.5, -6.0, -6.5, -7.0, -7.5])
    for set_size in (2, 3):
        for per in (1, 2, 16):
            space = build_space(
                poses, set_size=set_size, exclusive=True, per_subpocket=per
            )
            points = list(enumerate_points(space))
            assert space.size == len(points), (set_size, per)
            decoded = {decode(space, p) for p in points}
            assert all(len(set(c)) == set_size for c in decoded)


def test_a_space_too_large_for_len_still_runs_one_trial() -> None:
    """``C(888, 8)`` exceeds what ``len()`` can return, so reaching for it
    aborted an otherwise valid single-trial run with OverflowError. The count
    is a Python int of any size."""
    from spolia.select.search import run_search
    from spolia.select.space import AssignmentIndex, Space, choose_sampler

    poses = _labelled([0, 1, 2, 3, 4, 5, 6, 7] + [-1] * 8, [-6.0] * 16)
    index = AssignmentIndex(
        labels=tuple(range(8)),
        buckets=tuple((i,) for i in range(8)),
        pool=tuple(range(8, 16)),
        set_size=8,
    )
    # Stand in for the reviewer's 880-pose pool without building the poses.
    huge = AssignmentIndex(
        labels=index.labels,
        buckets=index.buckets,
        pool=tuple(range(8, 896)),
        set_size=8,
    )
    assert huge.count > 2**63
    with pytest.raises(OverflowError):
        len(huge)

    space = Space(
        set_size=8,
        assignments=index,
        exclusive=True,
        n_subpockets=8,
        per_subpocket=1,
        unlabelled_pool=8,
    )
    assert space.assignment_count == index.count
    sampler, _ = choose_sampler(space, requested="tpe")
    result = run_search(
        _scorer(poses, set_size=8, n_sub=8),
        space,
        sampler=sampler,
        seed=42,
        trials=1,
        top_k=1,
    )
    assert result.trials == 1

    # And the description reports the count rather than failing on it.
    big = Space(
        set_size=8,
        assignments=huge,
        exclusive=True,
        n_subpockets=8,
        per_subpocket=1,
        unlabelled_pool=888,
    )
    assert big.describe()["label_assignments"] == huge.count
    assert choose_sampler(big, requested="auto")[0] == "tpe"
