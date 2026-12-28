"""The documented agent loop, driven as a property.

AGENTS.md promises exactly one loop::

    spolia status --json  ->  run result.next_commands[0].command  ->  repeat

Seven rounds of review found seven different ways that promise was broken,
and every one of them was the same mistake: ``status`` re-derived a decision
some command already makes, and the two disagreed. Each was then fixed, and
tested, one case at a time.

This file tests the promise itself instead of its cases. From a range of
workdir states it follows the loop and asserts the three things an agent
relies on:

* every command ``status`` suggests either succeeds or answers: exit 0, or
  exit 7 NO_RESULTS, which means the command did the work and found nothing --
  the one outcome the exit-code table tells the caller to resolve by changing
  parameters. Any other exit code means status advised something that could
  not run, which is worse than being told nothing;
* the loop makes progress: the same command is never suggested twice in a row
  while the workdir is unchanged by it;
* when no commands are suggested, nothing is outstanding, and every blocked
  stage names a cause with a command in its hint.

A new disagreement between status and a command fails here, whichever
direction it drifts.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from tests.cli_harness import empty_shard, rekey_pose_cache, run

from spolia.core.exitcodes import Exit

#: The repository fixtures, for the session-scoped template below.
FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

pytestmark = pytest.mark.chem

#: Enough steps to finish the pipeline from scratch, and short enough that a
#: livelock is reported rather than waited on.
MAX_STEPS = 12


@pytest.fixture(scope="session")
def _prepared_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A prepared workdir, built once.

    Preparing 30 ligands costs rdkit and meeko work, and the matrix below runs
    dozens of cases. Building it once and copying keeps the configuration
    cross-product affordable, which is the point of having one.
    """
    import os

    root = tmp_path_factory.mktemp("prepared-template")
    here = Path.cwd()
    try:
        os.chdir(root)
        _prepare(root, FIXTURES, with_poses=True)
    finally:
        os.chdir(here)
    return root


def _from_template(workdir: Path, template: Path) -> None:
    for item in template.iterdir():
        target = workdir / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    # The template's spolia.toml, if any, must not leak into the case.
    (workdir / "spolia.toml").unlink(missing_ok=True)


def _prepare(workdir: Path, fixtures: Path, *, with_poses: bool) -> None:
    if with_poses:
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
    if with_poses:
        rekey_pose_cache(workdir)


def _fingerprint(workdir: Path) -> tuple[Any, ...]:
    """Enough of the workdir to tell "something happened" from "nothing did"."""
    out: list[tuple[str, int]] = []
    for path in sorted(workdir.rglob("*")):
        if path.is_file() and ".spolia" not in path.parts and "logs" not in path.parts:
            try:
                out.append((str(path.relative_to(workdir)), path.stat().st_size))
            except OSError:  # pragma: no cover - raced deletion
                continue
    return tuple(out)


def _drive_loop(workdir: Path) -> list[str]:
    """Follow next_commands[0] until nothing is suggested. Returns the path."""
    taken: list[str] = []
    for _ in range(MAX_STEPS):
        status = run("status", "--json")
        assert status.exit_code == 0, status.stdout
        result = status.json["result"]

        # Every blocked stage has to name its cause and a way out.
        for entry in result["blocked"]:
            assert entry["reason"], entry
            assert "spolia " in entry["hint"] or "Ask the human" in entry["hint"], entry

        commands = [c["command"] for c in result["next_commands"]]
        if not commands:
            outstanding = {
                name: st["state"]
                for name, st in result["stages"].items()
                if st["state"] != "ready"
            }
            blocked = {e["stage"] for e in result["blocked"]}
            assert set(outstanding) <= blocked, (
                f"nothing suggested, but {outstanding} is outstanding and not "
                f"blocked: the loop stopped with work left"
            )
            return taken

        command = commands[0]
        before = _fingerprint(workdir)
        res = run(*command.split()[1:])
        if res.exit_code == int(Exit.EXTERNAL_TOOL):
            # The advice was right and the environment cannot follow it: the
            # fast lane installs no docking backend. That is not a defect in
            # what status said, so the walk stops here rather than pretending.
            pytest.skip(f"{command} needs a docking backend: {res.json['error']['code']}")
        if res.exit_code == int(Exit.NO_RESULTS):
            # The command ran and proved there is nothing to find. Only a
            # change of parameters can move this on, which is the caller's
            # decision, so the loop stops here -- but the error has to say
            # what to change.
            error = res.json["error"]
            assert error["hint"], error
            assert any(
                token in error["hint"] for token in ("--", "spolia ", "Ask the human")
            ), error
            return taken
        assert res.exit_code == 0, (
            f"status advised {command!r}, which failed:\n{res.stdout}"
        )
        after = _fingerprint(workdir)
        if taken and taken[-1] == command and before == after:
            raise AssertionError(
                f"status suggested {command!r} twice with nothing changing in "
                f"between: the loop cannot terminate"
            )
        taken.append(command)
    raise AssertionError(f"the loop did not settle within {MAX_STEPS} steps: {taken}")


def test_the_loop_terminates_from_a_fresh_workdir(workdir: Path, fixtures: Path) -> None:
    """Nothing prepared: the loop must ask for what it needs, in order."""
    taken = _drive_loop(workdir)
    # With no library configured the first stage is blocked on a human, so the
    # loop stops rather than guessing an input.
    assert taken == [], taken
    blocked = {e["stage"]: e for e in run("status", "--json").json["result"]["blocked"]}
    assert "library-import" in blocked
    assert "Ask the human" in blocked["library-import"]["hint"]


def test_the_loop_terminates_with_cached_poses(workdir: Path, fixtures: Path) -> None:
    """The ordinary path: poses are cached, so the loop should reach a report."""
    _prepare(workdir, fixtures, with_poses=True)
    # The recorded 1IEP poses need a wide enough shortlist for a feasible triple.
    (workdir / "spolia.toml").write_text(
        '[select]\nset_size = 3\nper_subpocket = 8\n\n[report]\nformat = ["json"]\n'
    )
    taken = _drive_loop(workdir)
    assert any("select run" in c for c in taken), taken
    assert any("report build" in c for c in taken), taken


#: Keeps each case's selection trivial. The matrix is about what the stages
#: consider done and what the loop then advises, not about search quality, and
#: a real search per case made the matrix too slow to keep in CI -- which is
#: where it has to run to be worth having.
_CHEAP_SELECT = "[select]\nper_subpocket = 2\nshortlist_size = 12\ntrials = 8\n"


def _config_matrix() -> list[tuple[str, str]]:
    """Cross-product of the knobs that have interacted badly before.

    One knob at a time is not enough: an empty shard was handled, and
    ``--store-poses none`` was handled, and the combination of the two gave
    advice that could not be followed. So they are crossed rather than listed.
    """
    import itertools

    shards = {"no-shard": "", "empty-shard": "SHARD"}
    storage = {"store-all": 'store_poses = "all"', "store-none": 'store_poses = "none"'}
    out: list[tuple[str, str]] = []
    for (s_id, s_val), (p_id, p_val) in itertools.product(
        shards.items(), storage.items()
    ):
        lines = [v for v in (s_val, p_val) if v]
        out.append(
            (
                f"{s_id}+{p_id}",
                "[dock]\n" + "\n".join(lines) + "\n\n" + _CHEAP_SELECT,
            )
        )
    # And the knobs that change what "done" means later in the pipeline.
    out += [
        ("one-fragment", "[dock]\nmax_fragments = 1\n\n" + _CHEAP_SELECT),
        ("set-size-2", "[select]\nset_size = 2\nper_subpocket = 2\ntrials = 8\n"),
        (
            "subpockets-poses",
            '[select]\nsubpockets = "poses"\nper_subpocket = 2\ntrials = 8\n',
        ),
        (
            "three-formats",
            '[report]\nformat = ["json", "md", "csv"]\n\n' + _CHEAP_SELECT,
        ),
        (
            "no-poses-in-report",
            "[report]\ninclude_poses = false\n\n" + _CHEAP_SELECT,
        ),
    ]
    return out


def _drop_poses(workdir: Path) -> None:
    """Docks that completed but kept nothing -- the state --store-poses none
    leaves behind, and where the last two rounds of bugs lived."""
    import sqlite3

    con = sqlite3.connect(workdir / "db" / "spolia.sqlite")
    try:
        con.execute("DELETE FROM poses")
        con.commit()
    finally:
        con.close()


@pytest.mark.parametrize("poses", ["with-poses", "scores-only"])
@pytest.mark.parametrize("config", [pytest.param(c, id=i) for i, c in _config_matrix()])
def test_the_loop_terminates_under_each_configuration(
    workdir: Path, fixtures: Path, config: str, poses: str, _prepared_template: Path
) -> None:
    """Shards, pose storage, limits, set sizes and formats all change what the
    stages consider done, and they combine -- with each other and with whether
    any poses were kept. Each combination has to leave the loop finite, and
    every suggestion it makes has to work."""
    _from_template(workdir, _prepared_template)
    if poses == "scores-only":
        _drop_poses(workdir)
    if "SHARD" in config:
        config = config.replace("SHARD", f'shard = "{empty_shard()}/64"')
    (workdir / "spolia.toml").write_text(config)
    _drive_loop(workdir)


def test_the_loop_terminates_when_poses_are_an_empty_shard_only(
    workdir: Path, fixtures: Path
) -> None:
    """A finished shard that produced nothing is the case that kept the loop
    spinning: dock said ready, so selection was advised, and it failed."""
    _prepare(workdir, fixtures, with_poses=False)
    empty = empty_shard()
    (workdir / "spolia.toml").write_text(f'[dock]\nshard = "{empty}/64"\n')
    assert _drive_loop(workdir) == []
    blocked = {e["stage"]: e for e in run("status", "--json").json["result"]["blocked"]}
    assert blocked["select"]["reason"] == "no_poses_cached"
    assert "--shard" in blocked["select"]["hint"]


def test_the_loop_does_not_advise_selecting_from_failed_docks(
    workdir: Path, fixtures: Path
) -> None:
    """A re-dock that fails leaves its old pose rows behind, and selection does
    not read them. Counting them made status advise a command that then exited
    5 POSES_NOT_CACHED."""
    import sqlite3

    _prepare(workdir, fixtures, with_poses=True)
    con = sqlite3.connect(workdir / "db" / "spolia.sqlite")
    try:
        con.execute("UPDATE docks SET status='fail_timeout'")
        con.commit()
        remaining = con.execute("SELECT COUNT(*) FROM poses").fetchone()[0]
    finally:
        con.close()
    assert remaining > 0, "the point of the test is that pose rows survive"

    status = run("status", "--json")
    assert status.json["result"]["stages"]["select"]["poses_selectable"] == 0
    commands = [c["command"] for c in status.json["result"]["next_commands"]]
    assert not any("select run" in c for c in commands), commands
    # And the loop still terminates, by docking rather than selecting.
    assert any("dock run" in c for c in commands), commands


def test_the_advice_names_the_real_cause_when_no_poses_were_kept(
    workdir: Path, fixtures: Path
) -> None:
    """``--store-poses none`` finishes docking and keeps nothing, so selection
    has nothing to work with. The advice has to name that cause: it used to
    explain that the shard held no ligands and suggest dropping --shard, which
    was not the situation and did not help."""
    import sqlite3

    _prepare(workdir, fixtures, with_poses=True)
    con = sqlite3.connect(workdir / "db" / "spolia.sqlite")
    try:
        con.execute("DELETE FROM poses")
        con.commit()
    finally:
        con.close()
    (workdir / "spolia.toml").write_text('[dock]\nstore_poses = "none"\n')

    status = run("status", "--json")
    dock = status.json["result"]["stages"]["dock"]
    assert dock["state"] == "ready", dock
    assert dock["expected"] == dock["docked"] > 0
    assert dock["poses_selectable"] == 0

    blocked = {e["stage"]: e for e in status.json["result"]["blocked"]}
    hint = blocked["select"]["hint"]
    assert "--store-poses" in hint, hint
    assert "--shard" not in hint, hint

    # And the loop stops rather than advising something that cannot work.
    assert _drive_loop(workdir) == []


def test_the_advice_covers_every_cause_at_once(workdir: Path, fixtures: Path) -> None:
    """An empty shard and ``--store-poses none`` can both be true. Advising
    only the first sent the caller back to docking for nothing: the re-run
    still kept no poses, so the following select failed anyway. Following the
    advice once has to be enough."""
    import sqlite3

    _prepare(workdir, fixtures, with_poses=True)
    con = sqlite3.connect(workdir / "db" / "spolia.sqlite")
    try:
        con.execute("DELETE FROM poses")
        con.commit()
    finally:
        con.close()
    empty = empty_shard()
    (workdir / "spolia.toml").write_text(
        f'[dock]\nshard = "{empty}/64"\nstore_poses = "none"\n'
    )

    blocked = {e["stage"]: e for e in run("status", "--json").json["result"]["blocked"]}
    hint = blocked["select"]["hint"]
    assert "--store-poses all" in hint, hint
    # A shard set in the config cannot be cleared by a flag, so the advice has
    # to name a route the caller can actually take: every shard, or the config
    # key to remove. "without --shard" was neither.
    assert "--shard I/64" in hint, hint
    assert "dock.shard" in hint, hint

    # The flag route is followable -- a flag overrides the config, and this
    # time the poses are kept rather than discarded.
    with_work = [
        index
        for index in range(64)
        if run(
            "dock",
            "run",
            "--shard",
            f"{index}/64",
            "--store-poses",
            "all",
            "--dry-run",
            "--json",
        ).json["result"]["plan"][0]["items"]
        > 0
    ]
    assert len(with_work) > 1, (
        "the 30 fragments must spread over several shards for this to mean anything"
    )


def test_an_unusable_shard_is_a_configuration_error_everywhere(
    workdir: Path, fixtures: Path
) -> None:
    """``0/0`` matched the I/N pattern and reached the partition arithmetic,
    which divided by zero: an INTERNAL error out of ``status``, which has to
    survive any workdir. It is a configuration mistake, reported as one."""
    from spolia.core.exitcodes import Exit

    _prepare(workdir, fixtures, with_poses=True)
    for bad in ('shard = "0/0"', 'shard = "64/64"', 'shard = "5/3"'):
        (workdir / "spolia.toml").write_text(f"[dock]\n{bad}\n")
        for argv in (("status",), ("dock", "run", "--dry-run")):
            res = run(*argv, "--json")
            assert res.exit_code == int(Exit.CONFIG), (bad, argv, res.stdout)
            violations = res.json["error"]["details"]["violations"]
            assert violations, res.stdout
            assert any("shard" in str(v) for v in violations), violations

    # A usable partition is still accepted.
    (workdir / "spolia.toml").write_text('[dock]\nshard = "0/64"\n')
    assert run("status", "--json").exit_code == 0


def test_finding_an_empty_shard_changes_nothing(workdir: Path, fixtures: Path) -> None:
    """The probe has to be a dry run.

    Which shard is empty depends on the dock keys, which hash the installed
    tool versions, so it is discovered by trying them. Trying them with a real
    ``dock run`` docks the first non-empty shard, which stores poses and
    destroys the premise of the test that wanted an empty shard -- on another
    machine, not on the one the test was written on."""
    _prepare(workdir, fixtures, with_poses=True)
    before = _fingerprint(workdir)
    index = empty_shard()
    assert 0 <= index < 64
    assert _fingerprint(workdir) == before, (
        "looking for an empty shard must not dock anything"
    )


def test_status_and_selection_use_the_same_prepared_receptor(
    workdir: Path, _prepared_template: Path
) -> None:
    from spolia.core.paths import Workdir

    _from_template(workdir, _prepared_template)
    wd = Workdir.resolve(workdir)
    receptor = wd.iter_prepared_receptors()[0]
    meta = json.loads((receptor / "meta.json").read_text())
    # A different cleaning policy must block use of the old coordinates.
    wd.config_file.write_text('[receptor]\ncharge_model = "zero"\n')
    result = run("status", "--json").json["result"]
    st = result["stages"]["receptor-prepare"]
    assert st["state"] == "stale"
    assert "receptor.charge_model" in st["changed_params"]
    assert run("select", "run", "--dry-run", "--json").exit_code == 5

    wd.config_file.write_text(
        f'[receptor]\npdb = "{FIXTURES / "receptor" / "pocket.pdb"}"\n'
    )
    assert (
        run("status", "--json").json["result"]["stages"]["receptor-prepare"]["state"]
        == "ready"
    )
    changed = workdir / "different.pdb"
    changed.write_text("REMARK Different structure\n")
    wd.config_file.write_text(f'[receptor]\npdb = "{changed}"\n')
    assert (
        run("status", "--json").json["result"]["stages"]["receptor-prepare"]["state"]
        == "stale"
    )

    wd.config_file.write_text(f'[dock]\nreceptor = "{meta["receptor_key"]}"\n')
    assert (
        run("status", "--json").json["result"]["stages"]["receptor-prepare"]["key"]
        == meta["receptor_key"]
    )
    assert run("select", "run", "--dry-run", "--json").exit_code == 0
    wd.config_file.write_text('[dock]\nreceptor = "unknown"\n')
    result = run("status", "--json").json["result"]
    assert result["stages"]["receptor-prepare"]["reason"] == "receptor_ambiguous"
    assert run("select", "run", "--dry-run", "--json").exit_code == 5


def test_standalone_subpockets_follow_file_contents_and_dock_scope(
    workdir: Path, _prepared_template: Path
) -> None:
    _from_template(workdir, _prepared_template)
    path = workdir / "regions.json"
    file_args = (
        "subpockets",
        "build",
        "--subpockets",
        "file",
        "--subpockets-file",
        str(path),
        "--json",
    )
    path.write_text("[[1, 2, 3]]")
    first = run(*file_args)
    assert first.exit_code == 0, first.stdout
    assert run(*file_args).json["status"] == "noop"
    path.write_text("[[2, 3, 4], [5, 6, 7]]")
    second = run(*file_args)
    assert second.json["cache"]["key"] != first.json["cache"]["key"]
    assert second.json["result"]["count"] == 2

    pose_args = ("subpockets", "build", "--subpockets", "poses", "--json")
    assert run(*pose_args).exit_code == 0
    assert run(*pose_args).json["status"] == "noop"
    (workdir / "spolia.toml").write_text("[dock]\nexhaustiveness = 31\n")
    assert run(*pose_args).exit_code == 5
    assert (
        run("status", "--json").json["result"]["stages"]["select"]["reason"]
        == "no_poses_in_scope"
    )


def test_status_prepares_the_library_that_dock_will_use(
    workdir: Path, _prepared_template: Path
) -> None:
    import shlex

    _from_template(workdir, _prepared_template)
    library = workdir / "other.smi"
    library.write_text("CCCOc1ccccc1O new-ligand\n")
    imported = run(
        "library", "import", "--name", "other", "--input", str(library), "--json"
    )
    assert imported.exit_code == 0 and imported.json["result"]["counts"]["kept"] == 1
    (workdir / "spolia.toml").write_text('[dock]\nlibrary = "other"\n')
    result = run("status", "--json").json["result"]
    assert result["stages"]["library-prepare"]["state"] == "ready"
    command = shlex.split(result["next_commands"][0]["command"])
    assert command == ["spolia", "library", "prepare", "--library", "other", "--json"]
    assert run(*command[1:]).exit_code == 0
    result = run("status", "--json").json["result"]
    assert result["next_commands"][0]["command"] == "spolia dock run --json"


def test_compare_is_cached_separately_and_replays_the_control(
    workdir: Path, _prepared_template: Path
) -> None:
    _from_template(workdir, _prepared_template)
    cfg = workdir / "spolia.toml"
    settings = _CHEAP_SELECT + 'sampler = "random"\nset_size = 2\n'
    cfg.write_text(settings)
    args = ("select", "run", "--json")
    first = run(*args)
    assert first.exit_code == 0, first.stdout
    assert first.json["result"]["comparison"] is None
    cfg.write_text(settings + "compare = true\n")
    status = run("status", "--json").json["result"]
    assert status["stages"]["dock"]["state"] == "ready"
    assert status["stages"]["select"]["state"] == "stale"
    second = run(*args)
    assert second.exit_code == 0, second.stdout
    assert first.json["cache"]["key"] != second.json["cache"]["key"]
    assert second.json["result"]["search"]["sampler"] == "random"
    comparison = second.json["result"]["comparison"]
    assert comparison["tpe"]["trials"] == comparison["random"]["trials"] == 8
    assert run("status", "--json").json["result"]["stages"]["select"]["state"] == "ready"
    repeat = run(*args).json
    assert repeat["status"] == "noop"
    assert repeat["result"]["comparison"] == comparison
    assert repeat["warnings"] == second.json["warnings"]
    cfg.write_text(settings)
    last = run(*args).json
    assert last["status"] == "noop"
    assert last["cache"]["key"] == first.json["cache"]["key"]
    assert last["result"]["comparison"] is None
    assert last["warnings"] == first.json["warnings"]
    assert run(*args, "--compare").json["cache"]["key"] == second.json["cache"]["key"]


def test_bad_regions_block_the_loop_and_fail_preview_before_the_cache(
    workdir: Path, _prepared_template: Path
) -> None:
    _from_template(workdir, _prepared_template)
    regions = workdir / "regions.json"
    (workdir / "spolia.toml").write_text(
        _CHEAP_SELECT + 'subpockets = "file"\nsubpockets_file = "regions.json"\n'
    )
    for content in ["{", "[]", "[[1, 2, NaN]]", '[{"center":[1,2,3],"radius":0}]']:
        regions.write_text(content)
        status = run("status", "--json").json["result"]
        blocked = {b["stage"]: b for b in status["blocked"]}
        assert blocked["subpockets"]["reason"] == "subpockets_file_invalid"
        assert "select" in blocked
        assert status["next_commands"] == []
        assert run("run", "--dry-run", "--json").exit_code == 4
        assert run("run", "--to", "dock", "--dry-run", "--json").exit_code == 0
        for cmd in (("select", "run"), ("subpockets", "build")):
            for flags in ((), ("--dry-run",)):
                error = run(*cmd, *flags, "--json")
                assert error.exit_code == error.json["exit_code"] == 4, error.stdout
    regions.write_text("[[1, 2, 3]]")
    status = run("status", "--json").json["result"]
    assert status["stages"]["subpockets"]["state"] == "ready"
    assert status["next_commands"][0]["command"] == "spolia select run --json"


@pytest.mark.parametrize("command", [("select", "run"), ("subpockets", "build")])
def test_writer_between_lookup_and_load_cannot_change_cached_inputs(
    workdir: Path,
    _prepared_template: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, str],
) -> None:
    from spolia.core import db
    from spolia.core.paths import Workdir
    from spolia.select import pipeline

    _from_template(workdir, _prepared_template)
    wd = Workdir.resolve(workdir)
    route = "poses" if command[0] == "subpockets" else "receptor"
    wd.config_file.write_text(_CHEAP_SELECT + f'subpockets = "{route}"\nset_size = 2\n')
    original_load = pipeline.load_poses
    seen = []
    with db.writer(wd.db) as writer:
        dock_key, mode, score = writer.execute(
            "SELECT dock_key, mode_index, inter FROM poses ORDER BY inter LIMIT 1"
        ).fetchone()

        def replace_before_read(con: Any, **kwargs: Any) -> Any:
            if not seen:
                with db.ligand_commit(writer):
                    writer.execute(
                        "UPDATE docks SET run_id='new' WHERE dock_key=?", (dock_key,)
                    )
                    writer.execute(
                        "UPDATE poses SET inter=inter-1 WHERE dock_key=? AND mode_index=?",
                        (dock_key, mode),
                    )
            poses = original_load(con, **kwargs)
            seen.append(
                next(
                    p.inter
                    for p in poses
                    if (p.dock_key, p.mode_index) == (dock_key, mode)
                )
            )
            return poses

        monkeypatch.setattr(pipeline, "load_poses", replace_before_read)
        args = (*command, "--json")
        first = run(*args)
        assert first.exit_code == 0, first.stdout
        assert seen == [score]
        if command[0] == "select":
            assert (
                run("status", "--json").json["result"]["stages"]["select"]["state"]
                == "stale"
            )
        refreshed = run(*args)
        assert refreshed.exit_code == 0, refreshed.stdout
        assert refreshed.json["cache"]["key"] != first.json["cache"]["key"]
        assert seen == [score, score - 1]
        assert run(*args).json["status"] == "noop"
        assert len(seen) == 2


def test_report_config_controls_direct_build_and_status(
    workdir: Path, _prepared_template: Path
) -> None:
    _from_template(workdir, _prepared_template)
    cfg = workdir / "spolia.toml"
    cfg.write_text(
        _CHEAP_SELECT
        + "set_size = 2\n"
        + '[report]\ninclude_poses=false\nformat=["sdf", "json"]\n'
    )
    assert run("select", "run", "--json").exit_code == 0
    report = run("report", "build", "--json")
    assert report.exit_code == 0, report.stdout
    assert report.json["result"]["formats"] == ["json"]
    assert run("status", "--json").json["result"]["stages"]["report"]["state"] == "ready"
    override = run("report", "build", "--include-poses", "--json")
    assert sorted(override.json["result"]["formats"]) == ["json", "sdf"]
