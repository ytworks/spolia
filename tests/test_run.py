"""``spolia run`` -- the chained pipeline.

The interesting behaviour is not the happy path but what happens when a stage
fails: the stage's own error must survive to the top, because a generic "a
stage failed" tells a caller nothing it can act on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.cli_harness import run

from spolia.cli.run_cmd import STAGES, _slice
from spolia.core.exitcodes import Exit


def test_stage_slice_respects_from_to_and_skip() -> None:
    assert _slice("library-import", "report", set()) == list(STAGES)
    assert _slice("dock", "select", set()) == ["dock", "select"]
    assert _slice("library-import", "dock", {"library-prepare"}) == [
        "library-import",
        "receptor-prepare",
        "dock",
    ]


def test_inverted_slice_is_rejected() -> None:
    from spolia.core.errors import InvalidArgument

    with pytest.raises(InvalidArgument, match="comes after"):
        _slice("report", "dock", set())


def test_unknown_stage_is_rejected() -> None:
    from spolia.core.errors import InvalidArgument

    with pytest.raises(InvalidArgument, match="Unknown stage"):
        _slice("not-a-stage", "report", set())


def test_run_stage_list_matches_the_schema_dag(workdir: Path) -> None:
    """The run order must be the dependency order the schema advertises."""
    schema = run("schema", "--json").json["result"]
    assert [s["name"] for s in schema["stages"] if s["name"] != "subpockets"] == list(
        STAGES
    )


def test_dry_run_lists_the_slice_and_writes_nothing(workdir: Path) -> None:
    before = sorted(str(p) for p in workdir.rglob("*"))
    res = run("run", "--dry-run", "--json")
    assert res.exit_code == 0
    assert res.json["result"]["stages_planned"] == list(STAGES)
    assert sorted(str(p) for p in workdir.rglob("*")) == before


def test_a_failing_stage_surfaces_its_own_error(workdir: Path) -> None:
    """Not "a stage failed": the stage's actionable error, plus where it stopped."""
    res = run("run", "--json")
    assert res.exit_code == int(Exit.INPUT_DATA)
    err = res.json["error"]
    # The first stage has no library configured, and that is what is reported.
    assert err["code"] == "LIBRARY_SOURCE_MISSING"
    assert "Ask the human" in err["hint"]
    assert err["details"]["stage"] == "library-import"
    assert err["details"]["stages_remaining"] == list(STAGES)[1:]
    assert res.json["partial_result"]["stages"][0]["status"] == "error"


def test_stop_on_never_keeps_going(workdir: Path) -> None:
    """ "Never stop" has to mean more than "do not raise".

    receptor-prepare requires nothing from library-import, so it must still be
    attempted; only the stages that needed the failed stage's outputs are
    skipped, and each says so rather than vanishing from the report."""
    res = run("run", "--stop-on", "never", "--json")
    # Still a failure overall, but it did not raise out of the first stage.
    assert res.json["status"] in {"partial", "error"}
    stages = {s["stage"]: s for s in res.json["result"]["stages"]}
    assert set(stages) == set(STAGES), "every planned stage must be accounted for"
    assert stages["library-import"]["status"] == "error"
    assert stages["receptor-prepare"]["status"] == "error", (
        "independent of the failed stage, so it must have been attempted"
    )
    for dependent in ("library-prepare", "dock", "select", "report"):
        assert stages[dependent]["status"] == "skipped"
        assert stages[dependent]["result"]["reason"]


def test_run_from_config_executes_the_whole_pipeline(
    workdir: Path, fixtures: Path
) -> None:
    """One command, SDF to reports. Marked vina: it really docks."""
    config = {
        "schema_version": "1",
        "project": {"seed": 42},
        "library_import": {"input": [str(fixtures / "library" / "five.smi")]},
        "receptor": {
            "pdb": str(fixtures / "receptor" / "pocket.pdb"),
            "box": {
                "center_x": 15.614,
                "center_y": 53.38,
                "center_z": 15.455,
                "size_x": 18.7,
                "size_y": 26.7,
                "size_z": 23.5,
            },
        },
        "dock": {"exhaustiveness": 4},
        "select": {"set_size": 2, "per_subpocket": 8},
        "report": {"format": ["json"]},
    }
    (workdir / "spolia.toml").write_text("")
    config_path = workdir / "config.json"
    config_path.write_text(json.dumps(config))

    res = run("run", "--config", str(config_path), "--json")
    assert res.exit_code == 0, res.stdout
    stages = {s["stage"]: s for s in res.json["result"]["stages"]}
    assert set(stages) == set(STAGES)
    for name, stage in stages.items():
        assert stage["exit_code"] == 0, f"{name} failed: {stage}"
    assert stages["library-import"]["result"]["counts"]["kept"] == 3
    assert stages["dock"]["result"]["docked"] == 3
    assert stages["select"]["result"]["sets_returned"] >= 1
    assert stages["report"]["result"]["written"]


test_run_from_config_executes_the_whole_pipeline = pytest.mark.vina(
    test_run_from_config_executes_the_whole_pipeline
)


def test_rerunning_is_a_noop_across_every_stage(workdir: Path, fixtures: Path) -> None:
    """Idempotency has to hold for the chained driver too, not just per stage."""
    config = {
        "schema_version": "1",
        "project": {"seed": 42},
        "library_import": {"input": [str(fixtures / "library" / "five.smi")]},
        "receptor": {
            "pdb": str(fixtures / "receptor" / "pocket.pdb"),
            "box": {
                "center_x": 15.614,
                "center_y": 53.38,
                "center_z": 15.455,
                "size_x": 18.7,
                "size_y": 26.7,
                "size_z": 23.5,
            },
        },
        "dock": {"exhaustiveness": 4},
        "select": {"set_size": 2, "per_subpocket": 8},
        "report": {"format": ["json"]},
    }
    path = workdir / "config.json"
    path.write_text(json.dumps(config))
    first = run("run", "--config", str(path), "--to", "select", "--json")
    assert first.exit_code == 0, first.stdout

    second = run("run", "--config", str(path), "--to", "select", "--json")
    assert second.exit_code == 0
    statuses = {s["stage"]: s["status"] for s in second.json["result"]["stages"]}
    # Every stage recognised its cache.
    assert statuses["library-import"] == "noop"
    assert statuses["library-prepare"] == "noop"
    assert statuses["receptor-prepare"] == "noop"
    assert statuses["dock"] == "noop"
    assert statuses["select"] == "noop"


test_rerunning_is_a_noop_across_every_stage = pytest.mark.vina(
    test_rerunning_is_a_noop_across_every_stage
)


def test_force_stage_does_not_cascade(workdir: Path, fixtures: Path) -> None:
    """--force is never cascaded: forcing everything would re-dock the library."""
    config = {
        "schema_version": "1",
        "project": {"seed": 42},
        "library_import": {"input": [str(fixtures / "library" / "five.smi")]},
        "receptor": {
            "pdb": str(fixtures / "receptor" / "pocket.pdb"),
            "box": {
                "center_x": 15.614,
                "center_y": 53.38,
                "center_z": 15.455,
                "size_x": 18.7,
                "size_y": 26.7,
                "size_z": 23.5,
            },
        },
        "dock": {"exhaustiveness": 4},
        "select": {"set_size": 2, "per_subpocket": 8},
    }
    path = workdir / "config.json"
    path.write_text(json.dumps(config))
    run("run", "--config", str(path), "--to", "dock", "--json")

    again = run(
        "run",
        "--config",
        str(path),
        "--to",
        "dock",
        "--force-stage",
        "library-import",
        "--json",
    )
    statuses = {s["stage"]: s["status"] for s in again.json["result"]["stages"]}
    assert statuses["library-import"] == "ok", "the forced stage did not re-run"
    assert statuses["dock"] == "noop", "docking was re-run despite not being forced"


test_force_stage_does_not_cascade = pytest.mark.vina(test_force_stage_does_not_cascade)
