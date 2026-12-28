"""Exhaustive coverage, Optuna trial persistence and sampler configuration."""

from __future__ import annotations

import itertools
import shutil
from pathlib import Path
from typing import Any

import optuna
import pytest
from tests.cli_harness import run as run_cli
from tests.test_select import _labelled, _scoped_workdir, _scorer

from spolia.config.models import Sampler, SpoliaConfig
from spolia.core.errors import InvalidArgument
from spolia.select import pipeline, search, shortlist
from spolia.select.space import build_space, choose_sampler, decode, enumerate_points


@pytest.mark.parametrize(
    ("regions", "points", "sampler"),
    [(5, 63_736, "bruteforce"), (8, 290_360, "tpe")],
)
def test_full_shortlist_budget_includes_unassigned_poses(
    regions: int, points: int, sampler: str
) -> None:
    cfg = SpoliaConfig().select
    labels = [i for i in range(regions) for _ in range(cfg.per_subpocket)]
    labels.extend([-1] * (cfg.per_subpocket // 2))
    poses = _labelled(labels, [-6.0] * len(labels))
    space = build_space(
        poses,
        set_size=cfg.set_size,
        exclusive=cfg.constraints.subpocket_exclusive,
        per_subpocket=cfg.per_subpocket,
    )
    assert space.size == points
    assert (
        choose_sampler(space, requested=cfg.sampler, budget=cfg.bruteforce_budget)[0]
        == sampler
    )


@pytest.mark.parametrize("sampler", ["random", "tpe"])
def test_resume_spends_only_remaining_completed_trials(
    tmp_path: Path, sampler: str
) -> None:
    poses = _labelled([0, 1, 2, 3], [-8.0, -7.0, -6.0, -5.0])
    scorer = _scorer(poses, set_size=2, n_sub=4)
    space = build_space(poses, set_size=2, exclusive=True, per_subpocket=4)
    storage = f"sqlite:///{tmp_path / 'study.sqlite'}"
    progress: list[int] = []

    def run(budget: int) -> search.SearchResult:
        return search.run_search(
            scorer,
            space,
            sampler=sampler,
            storage=storage,
            study_name="resume",
            trials=budget,
            check=progress.append,
        )

    assert run(2).trials == 2
    study = optuna.load_study(storage=storage, study_name="resume")
    study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL))
    resumed = run(3)
    assert resumed.trials == 3
    assert resumed.optimality == "not_proven"
    for budget in (3, 1):
        replay = run(budget)
        assert replay.trials == 3
        assert replay.top == resumed.top
        assert replay.best_trace == resumed.best_trace
    assert progress == [1, 2, 3]
    assert len(study.trials) == 4


@pytest.mark.parametrize("sampler", ["random", "tpe"])
@pytest.mark.parametrize("exclusive", [True, False])
def test_resumed_sampler_matches_uninterrupted_sequence(
    tmp_path: Path, sampler: str, exclusive: bool
) -> None:
    labels = [0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, -1, -1, -1]
    poses = _labelled(labels, [-5.0 - 0.1 * i for i in range(len(labels))])
    poses[0].fragment_id = poses[3].fragment_id
    scorer = _scorer(poses, set_size=2, n_sub=4)
    space = build_space(poses, set_size=2, exclusive=exclusive, per_subpocket=4)
    storage = f"sqlite:///{tmp_path / 'resume.sqlite'}"
    progress: list[int] = []

    def run(name: str, budget: int, check: Any = None) -> search.SearchResult:
        return search.run_search(
            scorer,
            space,
            sampler=sampler,
            storage=storage,
            study_name=name,
            seed=42,
            n_startup_trials=4,
            trials=budget,
            check=check,
        )

    def history(name: str) -> list[tuple]:
        study = optuna.load_study(storage=storage, study_name=name)
        return [
            (t.params, t.value, t.user_attrs)
            for t in study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        ]

    expected = run("continuous", 12)
    run("split", 2, progress.append)
    study = optuna.load_study(storage=storage, study_name="split")
    study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL))

    def interrupt(done: int) -> None:
        progress.append(done)
        if done == 7:
            raise RuntimeError("interrupted after startup")

    with pytest.raises(RuntimeError, match="interrupted after startup"):
        run("split", 12, interrupt)
    assert history("split") == history("continuous")[:7]
    resumed = run("split", 12, progress.append)
    assert progress == list(range(1, 13))
    assert history("split") == history("continuous")
    assert resumed == expected
    assert len(study.trials) == 13


@pytest.mark.parametrize("sampler", ["random", "tpe"])
def test_replay_rejects_a_valid_point_out_of_sequence(sampler: str) -> None:
    poses = _labelled([-1] * 20, [-6.0] * 20)
    scorer = _scorer(poses, set_size=2, n_sub=0)
    space = build_space(poses, set_size=2, exclusive=False, per_subpocket=4)
    storage = optuna.storages.InMemoryStorage()

    search.run_search(
        scorer,
        space,
        sampler=sampler,
        seed=42,
        trials=3,
        storage=storage,
        study_name="sequence",
    )
    study = optuna.load_study(storage=storage, study_name="sequence")
    # Copy the second proposal into the first slot of a second study. Its
    # score and audit data are genuine, but it is not the seeded first draw.
    first, second, _ = study.trials
    assert first.params != second.params
    other = optuna.create_study(direction="maximize", storage=storage, study_name="other")
    other.set_user_attr("selection_signature", study.user_attrs["selection_signature"])
    other.add_trial(second)
    with pytest.raises(InvalidArgument, match="sampler"):
        search.run_search(
            scorer,
            space,
            sampler=sampler,
            seed=42,
            trials=3,
            storage=storage,
            study_name="other",
        )
    assert len(other.trials) == 1


@pytest.mark.parametrize(
    "changed", ["sampler", "seed", "n_startup_trials", "optuna_version", "legacy"]
)
def test_resume_rejects_incompatible_sampler_history(
    monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    poses = _labelled([0, 1, 2], [-5.0, -6.0, -7.0])
    scorer = _scorer(poses, set_size=2, n_sub=3)
    space = build_space(poses, set_size=2, exclusive=True, per_subpocket=4)
    storage = optuna.storages.InMemoryStorage()
    settings: dict[str, Any] = {"sampler": "random", "seed": 42, "n_startup_trials": 3}

    def run() -> None:
        search.run_search(
            scorer, space, storage=storage, study_name="signature", trials=1, **settings
        )

    run()
    study = optuna.load_study(storage=storage, study_name="signature")
    if changed == "legacy":
        study.set_user_attr("selection_signature", "legacy-v2")
    elif changed == "optuna_version":
        monkeypatch.setattr(optuna, "__version__", "other")
    else:
        settings[changed] = "tpe" if changed == "sampler" else 99
    with pytest.raises(InvalidArgument, match="different selection"):
        run()
    assert len(study.trials) == 1


@pytest.mark.parametrize(
    "corruption",
    [
        "empty",
        "missing",
        "extra",
        "bounds",
        "assignment",
        "members",
        "fragments",
        "feasible",
        "repaired",
        "terms",
        "violations",
        "value",
    ],
)
def test_invalid_complete_point_cannot_replace_an_exhaustive_evaluation(
    corruption: str,
) -> None:
    poses = _labelled([0, 1, 2], [-5.0, -8.0, -9.0])
    scorer = _scorer(poses, set_size=2, n_sub=3)
    space = build_space(
        poses, set_size=2, exclusive=corruption == "assignment", per_subpocket=4
    )
    storage = optuna.storages.InMemoryStorage()

    def run(check: Any = None) -> None:
        search.run_search(
            scorer,
            space,
            sampler="bruteforce",
            storage=storage,
            study_name="point",
            check=check,
        )

    def interrupt(done: int) -> None:
        raise RuntimeError("paused")

    with pytest.raises(RuntimeError, match="paused"):
        run(interrupt)
    study = optuna.load_study(storage=storage, study_name="point")
    (trial,) = study.trials
    if corruption == "empty":
        trial = optuna.trial.create_trial(value=-1.0)
    elif corruption == "missing":
        del trial.params["i_1"]
        del trial.distributions["i_1"]
    elif corruption in {"extra", "bounds", "assignment"}:
        key = {"extra": "foreign", "bounds": "i_1", "assignment": "assignment"}[
            corruption
        ]
        trial.params[key] = 3
        trial.distributions[key] = optuna.distributions.IntDistribution(0, 3)
    elif corruption == "value":
        trial.value = -123
    else:
        trial.user_attrs[corruption] = {
            "members": [0, 2],
            "fragments": ["F0", "F2"],
            "feasible": False,
            "repaired": True,
            "terms": {},
            "violations": ["same_fragment"],
        }[corruption]
    study.add_trial(trial)
    with pytest.raises(InvalidArgument) as exc:
        run()
    assert exc.value.code == "INVALID_ARGUMENT"
    assert exc.value.details == {"study_name": "point", "trial": 1}
    assert len(study.trials) == 2


def test_shortlist_rotates_first_claim_and_counts_actual_admissions() -> None:
    poses = _labelled([0, 1, 0, 1, 0, 1, -1, -1], [-9, -9, -8, -8, -7, -7, -9, -8])
    for i, pose in enumerate(poses):
        pose.quality = -pose.inter
        pose.mode_index = i
    poses[2].fragment_id = poses[3].fragment_id = "shared"
    poses[6].fragment_id = poses[0].fragment_id
    for candidates in (poses, list(reversed(poses))):
        selected, stats = shortlist.build(
            candidates,
            admissible=lambda _: None,
            per_subpocket=2,
            max_poses_per_fragment=1,
            shortlist_size=5,
            n_subpockets=2,
        )
        # The unassigned bucket goes last. Region 1 gets first pick in round 2.
        assert [p.mode_index for p in selected] == [7, 0, 4, 1, 3]
        assert stats.capped_per_fragment == 2
        assert stats.per_subpocket_kept == {0: 2, 1: 2}
        assert stats.unlabelled_kept == 1
        assert (
            stats.selected
            == sum(stats.per_subpocket_kept.values()) + stats.unlabelled_kept
        )


def test_exhaustive_resume_keeps_previous_best_and_fixed_slots(tmp_path: Path) -> None:
    poses = _labelled([0, 1, -1, -1], [-9.0, -8.0, -5.0, -5.0])
    space = build_space(poses, set_size=2, exclusive=True, per_subpocket=4)
    scorer = _scorer(poses, set_size=2, n_sub=2)
    storage = f"sqlite:///{tmp_path / 'trials.sqlite'}"

    def stop_after_one(done: int) -> None:
        assert done == 1
        raise RuntimeError("pause after first checkpoint")

    def run(check: Any = None) -> search.SearchResult:
        return search.run_search(
            scorer,
            space,
            sampler="bruteforce",
            storage=storage,
            study_name="resume",
            check=check,
        )

    with pytest.raises(RuntimeError, match="pause after first checkpoint"):
        run(stop_after_one)
    study = optuna.load_study(storage=storage, study_name="resume")
    (first,) = study.trials
    assert first.user_attrs["members"] == [0, 1]
    # A duplicate trial and an interrupted trial are not new completed points.
    study.add_trial(first)
    study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL))
    progress: list[int] = []
    result = run(progress.append)
    assert result.optimality == "proven"
    assert result.unique_points == space.size
    assert result.trials == space.size + 1
    assert progress == list(range(3, result.trials + 1))
    assert result.best and result.best.members == (0, 1)
    assert result.best_found_at == first.number
    assert result.repaired_trials == 0
    done = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    assert all(not t.user_attrs.get("repaired") for t in done)
    assert any(t.user_attrs["members"] == [2, 3] for t in done)
    assert all(decode(space, t.params) == tuple(t.user_attrs["members"]) for t in done)
    # Reopening a finished study reconstructs rankings without new trials.
    repeat = run(stop_after_one)
    assert repeat.top == result.top
    assert repeat.trials == result.trials
    scorer.score.le_blend = 0.9
    with pytest.raises(InvalidArgument, match="different selection"):
        run()


@pytest.mark.parametrize("duplicate", [False, True])
def test_partial_or_duplicate_enumeration_cannot_prove_optimality(
    monkeypatch: pytest.MonkeyPatch, duplicate: bool
) -> None:
    poses = _labelled([0, 1, 2], [-7.0, -6.0, -5.0])
    scorer = _scorer(poses, set_size=2, n_sub=3)
    space = build_space(poses, set_size=2, exclusive=True, per_subpocket=2)
    points = list(enumerate_points(space))
    partial = points[:-1] + ([points[0]] if duplicate else [])
    monkeypatch.setattr(search, "enumerate_points", lambda space: iter(partial))
    result = search.run_search(scorer, space, sampler="bruteforce")
    assert result.trials == len(partial)
    assert result.unique_points == space.size - 1
    assert result.optimality == "not_proven"
    assert "OPTUNA_NOT_EXHAUSTIVE" in {w["code"] for w in result.warnings}


def test_enumeration_stores_pool_positions_and_scores_shortlist_indices(
    tmp_path: Path,
) -> None:
    poses = _labelled([-1] * 4, [-7.0, -8.0, -6.0, -5.0])
    scorer = _scorer(poses, set_size=2, n_sub=0)
    space = build_space(poses, set_size=2, exclusive=False, per_subpocket=2)
    space.pool = (3, 0, 2)
    storage = f"sqlite:///{tmp_path / 'pool.sqlite'}"
    result = search.run_search(
        scorer,
        space,
        sampler="bruteforce",
        storage=storage,
        study_name="pool",
    )
    study = optuna.load_study(storage=storage, study_name="pool")
    assert result.trials == result.unique_points == space.size == 3
    assert result.optimality == "proven"
    assert result.repaired_trials == 0
    assert result.best and result.best.members == (0, 2)
    for trial, combo in zip(
        study.trials, itertools.combinations(range(3), 2), strict=True
    ):
        assert trial.params == {"i_0": combo[0], "i_1": combo[1]}
        assert trial.user_attrs["members"] == [space.pool[i] for i in combo]


def test_tpe_startup_trials_reach_selection_and_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    poses = _labelled([0, 1, 2], [-7.0, -6.0, -5.0])
    scorer = _scorer(poses, set_size=2, n_sub=3)
    space = build_space(poses, set_size=2, exclusive=True, per_subpocket=2)
    original = optuna.samplers.TPESampler
    startup: list[int] = []

    def capture(**kwargs: Any) -> Any:
        startup.append(kwargs["n_startup_trials"])
        return original(**kwargs)

    monkeypatch.setattr(optuna.samplers, "TPESampler", capture)
    search.run_search(scorer, space, sampler="tpe", trials=2, n_startup_trials=11)
    search.compare_against_random(
        scorer,
        space,
        seed=1,
        trials=2,
        top_k=1,
        diversity_jaccard=0.5,
        n_startup_trials=17,
    )
    assert startup == [11, 17]


@pytest.mark.parametrize("sampler", ["random", "tpe", "bruteforce"])
def test_compare_always_runs_tpe_and_random_on_one_deadline(
    monkeypatch: pytest.MonkeyPatch, sampler: Sampler
) -> None:
    poses = _labelled([-1, -1, -1], [-7.0, -6.0, -5.0])
    monkeypatch.setattr(pipeline, "load_poses", lambda *a, **kw: poses)
    config = SpoliaConfig()
    config.select.subpockets = "poses"
    config.select.set_size = 2
    config.select.sampler = sampler
    config.select.trials = 2
    progress: list[int] = []
    result = pipeline.run(
        config,
        con=None,
        receptor_key="r",
        box_key="b",
        receptor_pdbqt=None,
        center=(12, 0, 0),
        size=(30, 10, 10),
        compare=True,
        check=progress.append,
    )
    assert result.search.sampler == sampler
    comparison = result.comparison
    assert comparison is not None
    assert comparison["tpe"]["trials"] == comparison["random"]["trials"] == 2
    assert comparison["verdict"] != "inconclusive"
    assert comparison["gap"] == pytest.approx(
        comparison["tpe"]["best_score"] - comparison["random"]["best_score"],
        abs=1e-4,
    )
    assert progress == list(range(1, result.search.trials + 2 * config.select.trials + 1))


@pytest.mark.chem
def test_compare_timeout_does_not_publish_partial_results(
    workdir: Path, fixtures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spolia.cli.common import Ctx

    (workdir / "db").mkdir()
    shutil.copy2(fixtures / "cache" / "poses.sqlite", workdir / "db" / "spolia.sqlite")
    _scoped_workdir(workdir, fixtures)
    check = Ctx.check_deadline

    def expire_during_random(ctx: Ctx, *, done: int = 0, total: int = 0) -> None:
        # Two initial trials, two TPE trials, then one random control trial.
        if done == 5:
            ctx.deadline = 0
        check(ctx, done=done, total=total)

    monkeypatch.setattr(Ctx, "check_deadline", expire_during_random)
    out = run_cli(
        "select",
        "run",
        "--set-size",
        "2",
        "--sampler",
        "random",
        "--trials",
        "2",
        "--compare",
        "--timeout",
        "600",
        "--json",
    )
    assert out.exit_code == out.json["exit_code"] == 8, out.stdout
    assert out.json["error"]["details"]["done"] == 5
    assert not list(workdir.rglob("sets.json"))
