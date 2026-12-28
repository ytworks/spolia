"""The commands the contract referenced but that were missing.

`cache`, `describe`, the two `export` verbs and `subpockets build` were all
named in the error hints, the exit-code table or the stage graph while not
existing. These tests keep them honest.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from tests.cli_harness import empty_shard, rekey_pose_cache, run

from spolia.core.exitcodes import Exit

pytestmark = pytest.mark.chem


@pytest.fixture
def project(workdir: Path, fixtures: Path) -> dict[str, str]:
    """A workdir with poses, a receptor, a library and a selection."""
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
    run(
        "library",
        "import",
        "--input",
        str(fixtures / "library" / "fragments40.smi"),
        "--json",
    )
    run("library", "prepare", "--jobs", "1", "--json")
    rekey_pose_cache(workdir)
    # In the config rather than as flags: status answers about the current
    # configuration, so a selection made with flags the config does not carry
    # is correctly reported as stale.
    # The recorded 1IEP poses need a wide enough shortlist for a feasible triple.
    (workdir / "spolia.toml").write_text(
        '[select]\nset_size = 3\nper_subpocket = 8\n\n[report]\nformat = ["json"]\n'
    )
    run("select", "run", "--json")

    con = sqlite3.connect(cache)
    try:
        fid = con.execute(
            "SELECT fragment_id FROM docks WHERE status='ok' LIMIT 1"
        ).fetchone()[0]
    finally:
        con.close()
    return {"fragment_id": fid}


# --- subpockets build -------------------------------------------------------


def test_subpockets_build_resolves_regions(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("subpockets", "build", "--json")
    assert res.exit_code == 0, res.stdout
    result = res.json["result"]
    assert result["method"] == "receptor"
    assert result["count"] >= 3
    # Every region is fragment-scale, not one cleft-sized blob.
    assert all(r["extent"] < 12.0 for r in result["regions"])
    assert "circular" in result["note"]


def test_subpockets_build_is_cached(workdir: Path, project: dict[str, str]) -> None:
    run("subpockets", "build", "--json")
    again = run("subpockets", "build", "--json")
    assert again.json["status"] == "noop"
    assert again.json["cache"]["hit"] is True


def test_subpockets_build_suggests_a_matching_set_size(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("subpockets", "build", "--json")
    assert any("select run --set-size" in n["command"] for n in res.json["next"])


# --- cache ------------------------------------------------------------------


def test_cache_ls_separates_expensive_from_cheap(
    workdir: Path, project: dict[str, str]
) -> None:
    result = run("cache", "ls", "--json").json["result"]
    stages = result["stages"]
    assert stages["poses"]["expensive_to_rebuild"] is True
    assert stages["reports"]["expensive_to_rebuild"] is False
    assert result["total_bytes"] > 0


def test_cache_stats_reports_the_compute_at_risk(
    workdir: Path, project: dict[str, str]
) -> None:
    """The number that makes "should I clear this?" answerable."""
    result = run("cache", "stats", "--json").json["result"]
    assert result["database"]["docks"] == 30
    assert result["database"]["poses"] == 598
    assert result["database"]["docking_seconds_cached"] > 0


def test_cache_clear_needs_a_stage(workdir: Path, project: dict[str, str]) -> None:
    res = run("cache", "clear", "--json")
    assert res.exit_code == int(Exit.USAGE)
    assert "--stage" in res.json["error"]["hint"]


def test_cache_clear_refuses_the_pose_cache_without_yes(
    workdir: Path, project: dict[str, str]
) -> None:
    """Hours of docking must not go on a typo."""
    res = run("cache", "clear", "--stage", "poses", "--json")
    assert res.json["error"]["code"] == "DESTRUCTIVE_CONFIRMATION_REQUIRED"
    assert res.json["error"]["details"]["docking_core_hours"] > 0
    assert "--yes" in res.json["error"]["hint"]
    assert (workdir / "db" / "spolia.sqlite").is_file(), "it deleted anyway"


def test_cache_clear_allows_cheap_stages_without_yes(
    workdir: Path, project: dict[str, str]
) -> None:
    run("report", "build", "--format", "json", "--json")
    res = run("cache", "clear", "--stage", "reports", "--json")
    assert res.exit_code == 0
    assert res.json["result"]["removed"]
    assert not (workdir / "reports").exists()


def test_cache_clear_dry_run_deletes_nothing(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("cache", "clear", "--stage", "poses", "--yes", "--dry-run", "--json")
    assert res.json["result"]["dry_run"] is True
    assert (workdir / "db" / "spolia.sqlite").is_file()


def test_cache_gc_never_touches_the_pose_cache(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("cache", "gc", "--older-than-days", "0", "--json")
    assert res.exit_code == 0
    assert "poses" in res.json["result"]["never_collected"]
    assert (workdir / "db" / "spolia.sqlite").is_file()


def test_cache_migrate_exists_because_an_error_hint_names_it(
    workdir: Path, project: dict[str, str]
) -> None:
    """Exit 13's hint says to run this, so it has to work."""
    from spolia.core import db

    res = run("cache", "migrate", "--json")
    assert res.exit_code == 0
    result = res.json["result"]
    assert result["workdir_format"] == "1"
    assert result["database_schema"] == db.SCHEMA_VERSION


def test_cache_migrate_on_a_non_workdir_is_a_clean_noop(workdir: Path) -> None:
    res = run("cache", "migrate", "--json")
    assert res.exit_code == 0
    assert res.json["status"] == "noop"
    assert res.json["result"]["workdir_format"] is None


# --- describe ---------------------------------------------------------------


def test_describe_fragment_gathers_manifest_prep_and_docks(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run(
        "describe", "--object", "fragment", "--id", project["fragment_id"], "--json"
    )
    assert res.exit_code == 0, res.stdout
    result = res.json["result"]
    assert result["manifest"]["smiles"]
    assert result["prepared"]["pdbqt"]
    assert result["docks"]
    assert result["docks"][0]["ligand_efficiency"] is not None


def test_describe_accepts_the_source_id_too(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("describe", "--object", "fragment", "--id", "FRG-001", "--json")
    assert res.exit_code == 0
    assert res.json["result"]["manifest"]["source_id"] == "FRG-001"


def test_describe_set_by_rank(workdir: Path, project: dict[str, str]) -> None:
    res = run("describe", "--object", "set", "--id", "1", "--json")
    assert res.json["result"]["rank"] == 1
    assert len(res.json["result"]["set"]["fragments"]) == 3


def test_describe_set_rejects_a_non_numeric_id(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("describe", "--object", "set", "--id", "best", "--json")
    assert res.json["error"]["code"] == "INVALID_ARGUMENT"
    assert "rank" in res.json["error"]["message"]


def test_describe_dock_includes_every_pose(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("describe", "--object", "dock", "--id", project["fragment_id"], "--json")
    result = res.json["result"]
    assert result["dock"]["status"] == "ok"
    assert len(result["poses"]) == result["dock"]["n_modes"]
    assert "centroid" in result["poses"][0]


def test_describe_receptor_and_subpockets(workdir: Path, project: dict[str, str]) -> None:
    receptors = run("receptor", "ls", "--json").json["result"]["receptors"]
    res = run(
        "describe", "--object", "receptor", "--id", receptors[0]["receptor_key"], "--json"
    )
    assert res.json["result"]["meta"]["atoms"] > 500

    run("subpockets", "build", "--json")
    sub = run("describe", "--object", "subpockets", "--id", "latest", "--json")
    assert sub.exit_code == 0, sub.stdout


def test_describe_unknown_id_is_actionable(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("describe", "--object", "fragment", "--id", "NOT-REAL", "--json")
    assert res.exit_code == int(Exit.PRECONDITION)
    assert "spolia dock ls" in res.json["error"]["hint"]


# --- export -----------------------------------------------------------------


def test_dock_export_writes_a_bonded_sdf(workdir: Path, project: dict[str, str]) -> None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    res = run("dock", "export", "--top-k", "4", "--json")
    assert res.exit_code == 0, res.stdout
    assert res.json["result"]["poses_written"] == 4
    sdf = Path(res.json["result"]["out"])
    mols = list(Chem.SDMolSupplier(str(sdf), removeHs=False))
    assert len(mols) == 4
    for mol in mols:
        assert mol is not None
        assert mol.GetNumBonds() > 0, "exported SDF has no connectivity"
        assert "." not in Chem.MolToSmiles(Chem.RemoveHs(mol))


def test_dock_export_by_fragment_id(workdir: Path, project: dict[str, str]) -> None:
    res = run(
        "dock",
        "export",
        "--fragment-id",
        project["fragment_id"],
        "--mode-index",
        "0",
        "--json",
    )
    assert res.json["result"]["poses_written"] == 1


def test_dock_export_with_no_match_is_exit_7(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("dock", "export", "--fragment-id", "NOT-REAL", "--json")
    assert res.exit_code == int(Exit.NO_RESULTS)
    assert res.json["error"]["code"] == "NO_MATCHING_POSES"
    assert "InChIKey" in res.json["error"]["hint"]


@pytest.mark.parametrize("fmt", ["sdf", "pdb-complex", "pymol"])
def test_select_export_every_format(
    fmt: str, workdir: Path, project: dict[str, str]
) -> None:
    res = run("select", "export", "--rank", "1", "--format", fmt, "--json")
    assert res.exit_code == 0, res.stdout
    out = Path(res.json["result"]["out"])
    assert out.is_file() and out.stat().st_size > 0


def test_select_export_pymol_script_colours_each_fragment(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("select", "export", "--rank", "1", "--format", "pymol", "--json")
    text = Path(res.json["result"]["out"]).read_text()
    assert text.count("color ") >= 4  # polymer plus one per fragment
    assert "frag1" in text and "frag3" in text
    # It must say what file it expects alongside it.
    assert "set1.pdb" in text
    assert "NOT a predicted affinity" in text


def test_select_export_rejects_an_out_of_range_rank(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("select", "export", "--rank", "999", "--json")
    assert res.json["error"]["code"] == "INVALID_ARGUMENT"


# --- the universal flags that were documented but missing -------------------


def test_log_format_json_emits_parseable_progress(
    workdir: Path, project: dict[str, str]
) -> None:
    res = run("subpockets", "build", "--force", "--log-format", "json", "--json")
    assert res.exit_code == 0
    lines = [x for x in res.stderr.splitlines() if x.strip()]
    assert lines, "no progress was written to stderr"
    decoded = []
    for line in lines:
        try:
            decoded.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"a progress line was not JSON: {line!r} ({exc}). "
                f"Full stderr: {res.stderr!r}"
            ) from None
    assert decoded
    for payload in decoded:
        assert payload["ev"]
        assert payload["command"] == "subpockets build"
    # And stdout is still exactly one JSON object.
    assert res.stdout.count("\n") == 1


def test_log_format_text_is_not_json(workdir: Path, project: dict[str, str]) -> None:
    res = run("subpockets", "build", "--force", "--log-format", "text", "--json")
    lines = [x for x in res.stderr.splitlines() if x.strip()]
    assert lines
    with pytest.raises(json.JSONDecodeError):
        json.loads(lines[0])


def test_ignore_tool_versions_warns_on_every_envelope(workdir: Path) -> None:
    """Its own help calls the warning permanent, so it must actually appear."""
    res = run("version", "--ignore-tool-versions", "--json")
    codes = {w["code"] for w in res.json["warnings"]}
    assert "TOOL_VERSION_MISMATCH" in codes
    plain = run("version", "--json")
    assert "TOOL_VERSION_MISMATCH" not in {w["code"] for w in plain.json["warnings"]}


def test_selection_only_considers_the_requested_library(
    workdir: Path, fixtures: Path
) -> None:
    """The pose database is keyed by receptor and box, not by library. Reading
    it unscoped let ``select`` return fragments the caller had not imported --
    a successful command whose answer is about other molecules entirely."""
    import sqlite3 as sq

    from tests.cli_harness import rekey_pose_cache

    from spolia.core.exitcodes import Exit

    cache = fixtures / "cache" / "poses.sqlite"
    if not cache.is_file():
        pytest.skip("recorded pose cache fixture is absent")
    (workdir / "db").mkdir(parents=True, exist_ok=True)
    shutil.copy2(cache, workdir / "db" / "spolia.sqlite")

    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    assert (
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
        ).exit_code
        == 0
    )

    # One molecule, which happens to be in the pose database.
    lines = [
        ln
        for ln in (fixtures / "library" / "fragments40.smi").read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    one = workdir / "one.smi"
    one.write_text(lines[0] + "\n")
    assert run("library", "import", "--input", str(one), "--json").exit_code == 0
    rekey_pose_cache(workdir)

    res = run("select", "run", "--set-size", "3", "--json")
    con = sq.connect(workdir / "db" / "spolia.sqlite")
    try:
        in_db = con.execute("SELECT COUNT(*) FROM docks").fetchone()[0]
    finally:
        con.close()
    assert in_db >= 30, "the fixture should hold many more fragments than the library"

    # Three fragments cannot come from a one-fragment library, so the only
    # correct outcomes are "no poses in scope" or "no feasible set" -- never a
    # set of molecules the caller never asked about.
    assert res.exit_code in {int(Exit.PRECONDITION), int(Exit.NO_RESULTS)}, res.stdout
    assert not res.json.get("result", {}).get("sets")


def test_status_advances_past_docking_once_the_poses_are_there(
    workdir: Path, project: dict[str, str]
) -> None:
    """AGENTS.md documents one loop: read next_commands[0], run it, repeat.

    The dock, select and report stages were never computed, so a workdir
    holding every pose it needs still reported dock as ``missing`` and kept
    handing back ``dock run`` -- which was a full cache hit. The loop could
    not terminate."""
    status = run("status", "--json")
    assert status.exit_code == 0, status.stdout
    stages = status.json["result"]["stages"]
    assert stages["dock"]["state"] == "ready", stages["dock"]
    assert stages["dock"]["docked"] == stages["dock"]["expected"]
    assert stages["select"]["state"] == "ready"

    # The only thing left is the report, and running it finishes the loop.
    nxt = status.json["result"]["next_commands"]
    assert nxt and nxt[0]["command"] == "spolia report build --json", nxt
    assert run("report", "build", "--json").exit_code == 0
    after = run("status", "--json")
    assert after.json["result"]["stages"]["report"]["state"] == "ready"
    assert not after.json["result"]["next_commands"], (
        "with every stage ready the loop must stop"
    )


def test_status_answers_about_the_current_configuration(
    workdir: Path, project: dict[str, str]
) -> None:
    """``status`` claimed every stage ready after a config change that makes
    ``select run`` a cache miss, and returned no next_commands -- so an agent
    following the loop would stop with work still to do. Asking for one more
    report format read as ready too."""
    assert run("report", "build", "--json").exit_code == 0
    ready = run("status", "--json")
    assert ready.json["result"]["stages"]["report"]["state"] == "ready"
    assert not ready.json["result"]["next_commands"]

    # A different set size: the stored selection is not this configuration's.
    (workdir / "spolia.toml").write_text(
        '[select]\nset_size = 4\nper_subpocket = 8\n\n[report]\nformat = ["json"]\n'
    )
    changed = run("status", "--json")
    stages = changed.json["result"]["stages"]
    assert stages["select"]["state"] == "stale", stages["select"]
    nxt = [c["command"] for c in changed.json["result"]["next_commands"]]
    assert any("select run" in c for c in nxt), nxt

    # Back to the selection that exists, but asking for a format no report
    # covers: the report stage is partial, not ready.
    (workdir / "spolia.toml").write_text(
        '[select]\nset_size = 3\nper_subpocket = 8\n\n[report]\nformat = ["json", "md"]\n'
    )
    partial = run("status", "--json")
    report = partial.json["result"]["stages"]["report"]
    assert report["state"] == "partial", report
    assert "md" in report["reason"]


def test_status_counts_only_the_docks_this_run_would_execute(
    workdir: Path, project: dict[str, str]
) -> None:
    """``--max-fragments`` and ``--shard`` bound what ``dock run`` executes, so
    ``status`` has to bound the same population: it reported 29 of 30
    outstanding for a run that was a complete no-op, and kept handing back the
    same command."""
    (workdir / "spolia.toml").write_text(
        "[select]\nset_size = 3\nper_subpocket = 8\n\n"
        "[dock]\nmax_fragments = 1\n\n"
        '[report]\nformat = ["json"]\n'
    )
    status = run("status", "--json")
    dock = status.json["result"]["stages"]["dock"]
    assert dock["expected"] == 1, dock
    assert dock["state"] == "ready", dock

    dry = run("dock", "run", "--dry-run", "--json")
    assert dry.exit_code == 0, dry.stdout
    plan = dry.json["result"]["plan"][0]
    assert plan["items"] == 0, plan
    assert plan["cached"] == 1, plan


def test_an_empty_shard_is_finished_not_blocked(
    workdir: Path, project: dict[str, str]
) -> None:
    """30 fragments over 64 shards leaves shards with nothing in them. Failing
    those with STAGE_NOT_READY -- the error for unprepared ligands -- stalled
    the loop, because status kept handing the same dock command back."""
    from spolia.core.exitcodes import Exit

    empty = empty_shard()

    res = run("dock", "run", "--shard", f"{empty}/64", "--json")
    assert res.exit_code == 0, res.stdout
    assert res.json["status"] == "noop", res.json
    assert res.json["result"]["docked"] == 0

    # And a shard that holds nothing is not reported as outstanding work.
    (workdir / "spolia.toml").write_text(
        "[select]\nset_size = 3\nper_subpocket = 8\n\n"
        f'[dock]\nshard = "{empty}/64"\n\n'
        '[report]\nformat = ["json"]\n'
    )
    status = run("status", "--json")
    dock = status.json["result"]["stages"]["dock"]
    assert dock["state"] == "ready", dock
    assert res.exit_code != int(Exit.PRECONDITION)


def test_status_rejects_a_report_whose_files_are_gone(
    workdir: Path, project: dict[str, str]
) -> None:
    """A manifest can outlive its files, and one written before the formats
    were recorded from the writer can claim a format that was never produced.
    Trusting the claim reported ready with no SDF on disk."""
    import json as js

    assert run("report", "build", "--json").exit_code == 0
    assert run("status", "--json").json["result"]["stages"]["report"]["state"] == "ready"

    manifest_path = next((workdir / "reports").glob("*/report.manifest.json"))
    manifest = js.loads(manifest_path.read_text())

    # An older manifest shape: formats and paths listed separately, claiming
    # an SDF that was never written.
    legacy = {
        "select_key": manifest["select_key"],
        "sets_file": manifest["sets_file"],
        "formats": ["json", "sdf"],
        "written": manifest["written"],
        "run_id": manifest["run_id"],
    }
    manifest_path.write_text(js.dumps(legacy))
    (workdir / "spolia.toml").write_text(
        "[select]\nset_size = 3\nper_subpocket = 8\n\n"
        '[report]\nformat = ["json", "sdf"]\n'
    )
    report = run("status", "--json").json["result"]["stages"]["report"]
    assert report["state"] == "partial", report
    assert "cannot be verified" in report["reason"], report

    # And a report whose files have been deleted is not ready either.
    manifest_path.write_text(js.dumps(manifest))
    for path in manifest["written"]:
        Path(path).unlink()
    (workdir / "spolia.toml").write_text(
        '[select]\nset_size = 3\nper_subpocket = 8\n\n[report]\nformat = ["json"]\n'
    )
    gone = run("status", "--json").json["result"]["stages"]["report"]
    assert gone["state"] != "ready", gone


def test_an_empty_shard_is_finished_before_any_pose_database_exists(
    workdir: Path, fixtures: Path
) -> None:
    """An empty shard never creates a pose database, so requiring one first
    left a fresh workdir being told to run the same empty shard for ever:
    ``status`` -> ``dock run`` (noop) -> ``status`` made no progress."""
    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    assert (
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
        ).exit_code
        == 0
    )
    assert (
        run(
            "library",
            "import",
            "--input",
            str(fixtures / "library" / "fragments40.smi"),
            "--json",
        ).exit_code
        == 0
    )
    assert run("library", "prepare", "--jobs", "1", "--json").exit_code == 0
    assert not workdir.joinpath("db", "spolia.sqlite").is_file(), (
        "nothing has docked yet, so there must be no pose database"
    )

    # A shard that holds none of the 30 fragments.
    empty = empty_shard()
    (workdir / "spolia.toml").write_text(f'[dock]\nshard = "{empty}/64"\n')

    before = run("status", "--json")
    dock = before.json["result"]["stages"]["dock"]
    assert dock["state"] == "ready", dock
    nxt = [c["command"] for c in before.json["result"]["next_commands"]]
    assert not any("dock run" in c for c in nxt), nxt

    # A finished shard is not poses: suggesting `select run` here failed with
    # POSES_NOT_CACHED and was then suggested again, so the loop span.
    assert not any("select run" in c for c in nxt), nxt
    blocked = {b["stage"]: b for b in before.json["result"]["blocked"]}
    assert blocked["select"]["reason"] == "no_poses_cached", blocked
    assert "--shard" in blocked["select"]["hint"]

    # And the suggestion that does exist has to make progress.
    for command in nxt:
        res = run(*command.split()[1:])
        assert res.exit_code == 0, res.stdout


def test_migrate_preview_leaves_the_workdir_version_alone(workdir: Path) -> None:
    """A preview that performs half the migration is worse than none: the next
    real run then believed the workdir had already been migrated."""
    assert run("config", "init", "--json").exit_code == 0
    version_file = workdir / ".spolia" / "version"
    version_file.parent.mkdir(parents=True, exist_ok=True)
    version_file.write_text("0")

    preview = run("cache", "migrate", "--dry-run", "--json")
    assert preview.exit_code == 0, preview.stdout
    assert version_file.read_text() == "0", "the preview rewrote the version"
    assert any("0 -> 1" in a for a in preview.json["result"]["actions"]), preview.json

    real = run("cache", "migrate", "--json")
    assert real.exit_code == 0, real.stdout
    assert version_file.read_text().strip() == "1"


def test_migrate_preview_describes_initialising_an_empty_database(
    workdir: Path,
) -> None:
    """A zero-byte database is what an interrupted first write leaves. The
    preview says what the real run would do and leaves the file untouched."""
    assert run("config", "init", "--json").exit_code == 0
    db_file = workdir / "db" / "spolia.sqlite"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    db_file.write_bytes(b"")

    preview = run("cache", "migrate", "--dry-run", "--json")
    assert preview.exit_code == 0, preview.stdout
    assert db_file.stat().st_size == 0, "the preview initialised the database"
    assert any("would be initialized" in a for a in preview.json["result"]["actions"]), (
        preview.json["result"]["actions"]
    )

    assert run("cache", "migrate", "--json").exit_code == 0
    assert db_file.stat().st_size > 0


def test_a_newer_database_is_refused_by_preview_and_by_the_real_run(
    workdir: Path, project: dict[str, str]
) -> None:
    """The preview used to report "verified at version 2" for a database the
    real run rejected with exit 13."""
    import sqlite3

    from spolia.core.exitcodes import Exit

    con = sqlite3.connect(workdir / "db" / "spolia.sqlite")
    try:
        con.execute("UPDATE meta SET value='99' WHERE key='schema_version'")
        con.commit()
    finally:
        con.close()

    for argv in (
        ("cache", "migrate", "--dry-run"),
        ("cache", "migrate"),
        ("dock", "run", "--dry-run"),
        ("status",),
        ("select", "run", "--dry-run"),
    ):
        res = run(*argv, "--json")
        assert res.exit_code == int(Exit.SCHEMA_MISMATCH), (argv, res.stdout)
        assert res.json["error"]["code"] == "WORKDIR_VERSION_MISMATCH", argv
