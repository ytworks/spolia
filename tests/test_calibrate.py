"""Pipeline calibration.

The objective is pose recovery against reference poses, never the set score:
tuning the weights to maximize the score those weights define would be
circular, and would look like success every time.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from spolia.select import calibrate as cal

pytestmark = pytest.mark.chem


def test_rmsd_is_zero_for_identical_clouds() -> None:
    a = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert cal.symmetry_blind_rmsd(a, a.copy()) == 0.0


def test_rmsd_is_infinite_for_mismatched_shapes() -> None:
    """Better an obvious infinity than a silently wrong comparison."""
    a = np.zeros((3, 3))
    b = np.zeros((4, 3))
    assert cal.symmetry_blind_rmsd(a, b) == float("inf")


def test_rmsd_matches_a_hand_computed_value() -> None:
    a = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    b = np.array([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    # Squared displacements 9 and 16, mean 12.5, root 3.5355...
    assert round(cal.symmetry_blind_rmsd(a, b), 4) == 3.5355


def test_benchmark_round_trips_through_json(tmp_path: Path) -> None:
    path = tmp_path / "bench.json"
    path.write_text(
        json.dumps(
            {
                "rmsd_cutoff": 1.5,
                "references": [
                    {"fragment_id": "AAA", "coords": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}
                ],
            }
        )
    )
    bench = cal.Benchmark.from_json(path)
    assert bench.rmsd_cutoff == 1.5
    assert bench.fragment_ids == {"AAA"}
    assert bench.references[0].coords.shape == (2, 3)


class _Pose:
    def __init__(self, fragment_id: str, coords: np.ndarray) -> None:
        self.fragment_id = fragment_id
        self.heavy_coords = coords


def test_pose_recovery_counts_within_the_cutoff() -> None:
    ref = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    bench = cal.Benchmark(
        references=[
            cal.Reference("NEAR", ref),
            cal.Reference("FAR", ref),
            cal.Reference("ABSENT", ref),
        ],
        rmsd_cutoff=2.0,
    )
    poses = [
        _Pose("NEAR", ref + 0.5),
        _Pose("FAR", ref + 20.0),
    ]
    out = cal.pose_recovery(poses, bench)
    assert out.recovered == 1
    assert out.evaluated == 3
    assert out.missing == ["ABSENT"]
    assert round(out.rate, 4) == round(1 / 3, 4)


def test_recovery_takes_the_best_pose_of_a_fragment() -> None:
    ref = np.zeros((2, 3))
    bench = cal.Benchmark(references=[cal.Reference("A", ref)], rmsd_cutoff=1.0)
    poses = [_Pose("A", ref + 9.0), _Pose("A", ref + 0.1)]
    assert cal.pose_recovery(poses, bench).recovered == 1


def test_apply_params_writes_to_the_right_config_sections() -> None:
    from spolia.config.models import SpoliaConfig

    config = SpoliaConfig()
    cal.apply_params(
        config,
        {
            "le_blend": 0.25,
            "overlap_penalty": 2.5,
            "clash_cutoff": 3.4,
            "per_subpocket": 7,
            "max_affinity": -6.0,
        },
    )
    assert config.select.score.le_blend == 0.25
    assert config.select.score.overlap_penalty == 2.5
    assert config.select.constraints.clash_cutoff == 3.4
    assert config.select.constraints.max_affinity == -6.0
    assert config.select.per_subpocket == 7


def test_search_space_only_holds_stage_b_parameters() -> None:
    """Calibration must never invalidate the docking cache.

    Every tunable has to be a Stage-B parameter, or a calibration run would
    silently require re-docking and stop being seconds-per-trial.
    """
    from spolia.cli.dock_cmd import KEY_PARAMS as DOCK_KEY_PARAMS

    assert not set(cal.SEARCH_SPACE) & set(DOCK_KEY_PARAMS)


# --- CLI --------------------------------------------------------------------


@pytest.fixture
def calibratable(workdir: Path, fixtures: Path) -> Path:
    """A workdir with cached poses, a receptor, and a benchmark derived from them."""
    from tests.cli_harness import rekey_pose_cache, run

    from spolia.geometry import heavy_from_pose_row

    cache = fixtures / "cache" / "poses.sqlite"
    if not cache.is_file():
        pytest.skip("recorded pose cache fixture is absent")
    (workdir / "db").mkdir(parents=True, exist_ok=True)
    shutil.copy2(cache, workdir / "db" / "spolia.sqlite")

    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    run(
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

    # Bind the recorded cache to this workdir's receptor and chem stack.
    run(
        "library",
        "import",
        "--input",
        str(fixtures / "library" / "fragments40.smi"),
        "--json",
    )
    rekey_pose_cache(workdir)

    con = sqlite3.connect(cache)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT p.*, d.fragment_id FROM poses p JOIN docks d USING(dock_key)"
            " WHERE p.mode_index=0 AND d.status='ok' ORDER BY d.best_inter LIMIT 6"
        ).fetchall()
    finally:
        con.close()
    bench = workdir / "bench.json"
    bench.write_text(
        json.dumps(
            {
                "rmsd_cutoff": 2.0,
                "references": [
                    {
                        "fragment_id": r["fragment_id"],
                        "coords": heavy_from_pose_row(r).astype(float).tolist(),
                    }
                    for r in rows
                ],
            }
        )
    )
    return bench


def test_calibrate_without_a_benchmark_says_to_ask_a_human(workdir: Path) -> None:
    """spolia ships no benchmark on purpose."""
    from tests.cli_harness import run

    from spolia.core.exitcodes import Exit

    res = run("calibrate", "run", "--json")
    assert res.exit_code == int(Exit.USAGE)
    err = res.json["error"]
    assert "--benchmark" in err["hint"]
    assert "Ask the human" in err["hint"]
    # And it explains why shipping one would be wrong.
    assert "tune the defaults to itself" in err["hint"]


def test_calibrate_rejects_an_untunable_parameter(
    workdir: Path, calibratable: Path
) -> None:
    from tests.cli_harness import run

    res = run(
        "calibrate",
        "run",
        "--benchmark",
        str(calibratable),
        "--tune",
        "exhaustiveness",
        "--json",
    )
    assert res.json["error"]["code"] == "INVALID_ARGUMENT"
    assert "exhaustiveness" in res.json["error"]["details"]["unknown"]
    assert "le_blend" in res.json["error"]["details"]["allowed"]


def test_calibrate_dry_run_writes_nothing(workdir: Path, calibratable: Path) -> None:
    from tests.cli_harness import run

    before = sorted(str(p) for p in workdir.rglob("*"))
    res = run("calibrate", "run", "--benchmark", str(calibratable), "--dry-run", "--json")
    assert res.json["result"]["objective"] == "pose_recovery_rate"
    assert sorted(str(p) for p in workdir.rglob("*")) == before


def test_calibrate_optimizes_pose_recovery(workdir: Path, calibratable: Path) -> None:
    from tests.cli_harness import run

    res = run(
        "calibrate", "run", "--benchmark", str(calibratable), "--trials", "15", "--json"
    )
    assert res.exit_code == 0, res.stdout
    result = res.json["result"]
    assert result["objective"] == "pose_recovery_rate"
    assert result["trials"] == 15
    assert 0.0 <= result["best_value"] <= 1.0
    # The baseline is always reported, so an "improvement" can be judged.
    assert "baseline_value" in result
    assert result["best_value"] >= result["baseline_value"]
    assert (workdir / "results" / "calibration.json").is_file()
    assert "circular" in result["note"]


def test_calibrate_warns_that_a_small_benchmark_proves_little(
    workdir: Path, calibratable: Path
) -> None:
    """Six references cannot separate a real gain from noise, and it says so."""
    from tests.cli_harness import run

    res = run(
        "calibrate", "run", "--benchmark", str(calibratable), "--trials", "5", "--json"
    )
    codes = {w["code"] for w in res.json["warnings"]}
    assert "BENCHMARK_TOO_SMALL" in codes


def test_calibrate_rejects_a_benchmark_that_was_never_docked(
    workdir: Path, calibratable: Path
) -> None:
    from tests.cli_harness import run

    bogus = workdir / "bogus.json"
    bogus.write_text(
        json.dumps(
            {
                "rmsd_cutoff": 2.0,
                "references": [
                    {"fragment_id": "NOT-A-REAL-KEY", "coords": [[0.0, 0.0, 0.0]]}
                ],
            }
        )
    )
    res = run("calibrate", "run", "--benchmark", str(bogus), "--json")
    assert res.json["error"]["code"] == "INPUT_UNREADABLE"
    assert "standardized InChIKey" in res.json["error"]["hint"]


def test_calibrate_refuses_parameters_its_objective_cannot_see(
    workdir: Path, calibratable: Path
) -> None:
    """The objective is pose recovery inside the shortlist. Weights that act
    when pairs and sets are scored cannot move it, so a trial's value for them
    was reported in best_params without having been measured at all."""
    from tests.cli_harness import run

    from spolia.core.exitcodes import Exit

    res = run(
        "calibrate",
        "run",
        "--benchmark",
        str(calibratable),
        "--tune",
        "overlap_penalty",
        "--json",
    )
    assert res.exit_code == int(Exit.USAGE), res.stdout
    err = res.json["error"]
    assert "overlap_penalty" in err["message"]
    assert "le_blend" in err["hint"]
    assert "le_blend" in err["details"]["measurable"]


def test_calibrate_honours_the_whole_command_timeout(
    workdir: Path, calibratable: Path
) -> None:
    """`calibrate run --trials 12 --timeout 0.001` completed all 12 trials and
    exited 0: this long-running command never saw the deadline."""
    from tests.cli_harness import run

    from spolia.core.exitcodes import Exit

    res = run(
        "calibrate",
        "run",
        "--benchmark",
        str(calibratable),
        "--trials",
        "12",
        "--timeout",
        "0.001",
        "--json",
    )
    assert res.exit_code == int(Exit.TIMEOUT), res.stdout
    assert res.json["error"]["code"] == "COMMAND_TIMEOUT"

    # Unlimited still works.
    ok = run(
        "calibrate",
        "run",
        "--benchmark",
        str(calibratable),
        "--trials",
        "2",
        "--timeout",
        "0",
        "--json",
    )
    assert ok.exit_code == 0, ok.stdout
