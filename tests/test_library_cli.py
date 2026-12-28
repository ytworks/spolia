"""``library import`` through the CLI: caching, invalidation, status wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.cli_harness import run

from spolia.core.exitcodes import Exit

pytestmark = pytest.mark.chem


def test_import_without_input_tells_the_agent_to_ask_a_human(workdir: Path) -> None:
    res = run("library", "import", "--json")
    assert res.exit_code == int(Exit.INPUT_DATA)
    err = res.json["error"]
    assert err["code"] == "LIBRARY_SOURCE_MISSING"
    # The hint must send the agent to a human, not to a download.
    assert "Ask the human" in err["hint"]
    assert "do NOT attempt to download" in err["hint"]


def test_import_with_a_missing_file_is_actionable(workdir: Path) -> None:
    res = run("library", "import", "--input", "/nope/absent.sdf", "--json")
    assert res.exit_code == int(Exit.INPUT_DATA)
    assert res.json["error"]["details"]["missing"] == ["/nope/absent.sdf"]


def test_import_then_cached_rerun(workdir: Path, fixtures: Path) -> None:
    src = str(fixtures / "library" / "five.smi")
    first = run("library", "import", "--input", src, "--json")
    assert first.exit_code == 0
    assert first.json["status"] == "ok"
    assert first.json["cache"]["hit"] is False
    assert first.json["result"]["counts"]["kept"] == 3

    second = run("library", "import", "--input", src, "--json")
    assert second.json["status"] == "noop"
    assert second.json["cache"]["hit"] is True
    assert second.json["counts"]["done"] == 0
    assert second.json["counts"]["cached"] == 3
    assert second.json["cache"]["key"] == first.json["cache"]["key"]


def test_force_rebuilds_a_cached_library(workdir: Path, fixtures: Path) -> None:
    src = str(fixtures / "library" / "five.smi")
    run("library", "import", "--input", src, "--json")
    forced = run("library", "import", "--input", src, "--force", "--json")
    assert forced.json["status"] == "ok"
    assert forced.json["cache"]["hit"] is False


def test_changing_a_filter_invalidates_the_cache(workdir: Path, fixtures: Path) -> None:
    src = str(fixtures / "library" / "five.smi")
    strict = run("library", "import", "--input", src, "--json")
    loose = run("library", "import", "--input", src, "--logp-max", "9", "--json")
    assert loose.json["cache"]["key"] != strict.json["cache"]["key"]
    assert loose.json["status"] == "ok"


def test_import_writes_manifest_and_rejects(workdir: Path, fixtures: Path) -> None:
    src = str(fixtures / "library" / "five.smi")
    res = run("library", "import", "--input", src, "--json")
    roles = {a["role"] for a in res.json["artifacts"]}
    assert roles == {"manifest", "rejects"}
    manifest = workdir / "library" / "default" / "manifest.csv"
    rejects = workdir / "library" / "default" / "rejects.csv"
    assert manifest.is_file() and rejects.is_file()
    header = manifest.read_text().splitlines()[0]
    assert header.startswith("fragment_id,source_id,smiles")
    assert "parse_failed" in rejects.read_text()


def test_dry_run_writes_nothing(workdir: Path, fixtures: Path) -> None:
    src = str(fixtures / "library" / "five.smi")
    before = sorted(p.name for p in workdir.iterdir())
    res = run("library", "import", "--input", src, "--dry-run", "--json")
    assert res.exit_code == 0
    assert res.json["result"]["dry_run"] is True
    assert sorted(p.name for p in workdir.iterdir()) == before


def test_status_reports_the_library_and_suggests_prepare(
    workdir: Path, fixtures: Path
) -> None:
    src = str(fixtures / "library" / "five.smi")
    run("library", "import", "--input", src, "--json")
    status = run("status", "--json").json["result"]
    assert status["stages"]["library-import"]["state"] == "ready"
    assert status["stages"]["library-import"]["counts"]["kept"] == 3
    assert any("library prepare" in n["command"] for n in status["next_commands"])


def test_status_marks_the_library_stale_and_names_the_change(
    workdir: Path, fixtures: Path
) -> None:
    src = fixtures / "library" / "five.smi"
    run("library", "import", "--input", str(src), "--json")
    (workdir / "spolia.toml").write_text(
        f'schema_version = "1"\n[library.import]\ninput = ["{src}"]\nlogp_max = 9.0\n'
    )
    stage = run("status", "--json").json["result"]["stages"]["library-import"]
    assert stage["state"] == "stale"
    assert stage["reason"] == "params_changed"
    assert stage["changed_params"] == ["logp_max"]


def test_library_ls_is_empty_then_populated(workdir: Path, fixtures: Path) -> None:
    empty = run("library", "ls", "--json")
    assert empty.json["result"]["libraries"] == []
    assert empty.json["warnings"][0]["code"] == "NO_LIBRARIES"

    run("library", "import", "--input", str(fixtures / "library" / "five.smi"), "--json")
    listed = run("library", "ls", "--json").json["result"]["libraries"]
    assert [lib["name"] for lib in listed] == ["default"]
    assert listed[0]["rows"] == 3


def test_high_attrition_is_warned_with_the_dominant_rule(
    workdir: Path, tmp_path: Path
) -> None:
    src = tmp_path / "mixed.smi"
    src.write_text(
        "c1ccc2[nH]ccc2c1 A\n"
        "CCCCCCCCCCCCCCCCCC(=O)O B\n"
        "CCCCCCCCCCCCCCCCCCCC(=O)O C\n"
        "CCCCCCCCCCCCCCCCCCCCCC(=O)O D\n"
    )
    res = run("library", "import", "--input", str(src), "--json")
    codes = {w["code"] for w in res.json["warnings"]}
    assert "HIGH_ATTRITION" in codes
    warning = next(w for w in res.json["warnings"] if w["code"] == "HIGH_ATTRITION")
    # The warning must name whichever rule actually dominated, so an agent can
    # go straight to the limit worth relaxing.
    by_rule = res.json["result"]["counts"]["filtered_out_by"]
    assert by_rule
    dominant = max(by_rule, key=lambda k: by_rule[k])
    assert dominant in warning["message"]
    assert "filtered_out_by" in warning["hint"]


def test_everything_filtered_is_exit_7_with_guidance(
    workdir: Path, tmp_path: Path
) -> None:
    src = tmp_path / "tiny.smi"
    src.write_text("CO A\nC B\n")
    res = run("library", "import", "--input", str(src), "--json")
    assert res.exit_code == int(Exit.NO_RESULTS)
    err = res.json["error"]
    assert err["code"] == "NO_FRAGMENTS_KEPT"
    assert err["details"]["dominant_rule"] == "heavy_atoms_min"


def test_import_json_stays_parseable_with_progress_on_stderr(
    workdir: Path, fixtures: Path
) -> None:
    res = run(
        "library", "import", "--input", str(fixtures / "library" / "five.smi"), "--json"
    )
    json.loads(res.stdout)
    assert res.stdout.count("\n") == 1
    assert "importing" in res.stderr


# --- library prepare -------------------------------------------------------


def test_prepare_before_import_is_a_precondition_error(workdir: Path) -> None:
    res = run("library", "prepare", "--json")
    assert res.exit_code == int(Exit.PRECONDITION)
    err = res.json["error"]
    assert err["code"] == "STAGE_NOT_READY"
    assert "spolia library import" in err["hint"]


def test_prepare_writes_pdbqt_then_no_ops(workdir: Path, fixtures: Path) -> None:
    run("library", "import", "--input", str(fixtures / "library" / "five.smi"), "--json")

    first = run("library", "prepare", "--json")
    assert first.exit_code == 0
    assert first.json["status"] == "ok"
    assert first.json["result"]["prepared"] == 3
    assert first.json["counts"]["done"] == 3
    pdbqts = list((workdir / "cache" / "ligands").rglob("*.pdbqt"))
    assert len(pdbqts) == 3
    assert "TORSDOF" in pdbqts[0].read_text()

    second = run("library", "prepare", "--json")
    assert second.json["status"] == "noop"
    assert second.json["cache"]["hit"] is True
    assert second.json["counts"]["cached"] == 3
    assert second.json["counts"]["done"] == 0


def test_duplicate_source_rows_share_one_preparation_and_dock(workdir: Path) -> None:
    from spolia.config.models import SpoliaConfig
    from spolia.core.paths import Workdir
    from spolia.docking.plan import plan_docks

    src = workdir / "duplicates.smi"
    src.write_text("c1ccc2[nH]ccc2c1 A\nc1cc2ccccc2[nH]1 B\n")
    imported = run(
        "library", "import", "--input", str(src), "--dedupe-by", "none", "--json"
    )
    assert imported.exit_code == 0, imported.stdout
    assert imported.json["result"]["counts"]["kept"] == 2
    first = run("library", "prepare", "--json")
    assert first.exit_code == 0, first.stdout
    assert first.json["result"]["manifest_rows"] == 2
    assert first.json["counts"]["done"] == first.json["counts"]["total"] == 1
    cached = run("library", "prepare", "--json")
    assert cached.json["counts"]["cached"] == cached.json["counts"]["total"] == 1
    status = run("status", "--json").json["result"]["stages"]["library-prepare"]
    assert status["expected"] == status["present"] == 1
    plan = plan_docks(
        SpoliaConfig(), Workdir.resolve(workdir), receptor_key="rk", box_key="bk"
    )
    assert plan.manifest_rows == 2
    assert len(plan.prepared_docks) == len(plan.dock_keys) == 1


@pytest.mark.parametrize("flag", ["--num-confs", "--prune-rms"])
def test_removed_conformer_options_rejected_before_work(workdir: Path, flag: str) -> None:
    res = run("library", "prepare", flag, "2", "--json")
    assert res.exit_code == int(Exit.USAGE), res.stdout
    assert res.json["error"]["code"] == "UNKNOWN_OPTION"


def test_changing_a_prep_param_invalidates_the_ligand_cache(
    workdir: Path, fixtures: Path
) -> None:
    run("library", "import", "--input", str(fixtures / "library" / "five.smi"), "--json")
    run("library", "prepare", "--json")
    changed = run("library", "prepare", "--forcefield", "uff", "--json")
    assert changed.json["status"] == "ok"
    assert changed.json["counts"]["done"] == 3
    # Both parameterizations coexist; the old files are not destroyed.
    assert len(list((workdir / "cache" / "ligands").rglob("*.pdbqt"))) == 6


def test_prepare_dry_run_writes_nothing(workdir: Path, fixtures: Path) -> None:
    run("library", "import", "--input", str(fixtures / "library" / "five.smi"), "--json")
    before = sorted(str(p) for p in workdir.rglob("*"))
    res = run("library", "prepare", "--dry-run", "--json")
    assert res.json["result"]["dry_run"] is True
    assert res.json["result"]["plan"][0]["items"] == 3
    assert sorted(str(p) for p in workdir.rglob("*")) == before


def test_status_reports_prepare_progress(workdir: Path, fixtures: Path) -> None:
    run("library", "import", "--input", str(fixtures / "library" / "five.smi"), "--json")
    before = run("status", "--json").json["result"]["stages"]["library-prepare"]
    assert before["state"] == "missing"
    assert before["expected"] == 3

    run("library", "prepare", "--json")
    after = run("status", "--json").json["result"]["stages"]["library-prepare"]
    assert after["state"] == "ready"
    assert (after["present"], after["expected"]) == (3, 3)


def test_status_reports_partial_preparation(workdir: Path, fixtures: Path) -> None:
    run("library", "import", "--input", str(fixtures / "library" / "five.smi"), "--json")
    run("library", "prepare", "--json")
    victim = next((workdir / "cache" / "ligands").rglob("*.pdbqt"))
    victim.unlink()
    stage = run("status", "--json").json["result"]["stages"]["library-prepare"]
    assert stage["state"] == "partial"
    assert (stage["present"], stage["expected"]) == (2, 3)
    assert "1 of 3" in stage["reason"]


def test_prepare_blocked_on_box_shows_up_in_blocked(
    workdir: Path, fixtures: Path
) -> None:
    """After prepare, the only remaining blocker is the human-supplied box."""
    run("library", "import", "--input", str(fixtures / "library" / "five.smi"), "--json")
    run("library", "prepare", "--json")
    result = run("status", "--json").json["result"]
    reasons = {b["stage"]: b["reason"] for b in result["blocked"]}
    assert reasons["receptor-prepare"] == "box_not_provided"
    hint = next(b["hint"] for b in result["blocked"] if b["stage"] == "receptor-prepare")
    assert "Ask the human" in hint
    assert "Do not infer" in hint
