"""``--dry-run`` writes nothing. Every command, every state.

The contract is exact: with ``--dry-run`` a command resolves and validates
everything, estimates the work, and leaves the workdir byte-identical --
no directories, no SQLite file, no logs, no lock. An agent is expected to
use it to decide whether to commit to hours of docking, so a dry run that
creates state is a dry run that cannot be trusted.

There were seven tests for this, one per command the author happened to think
of, each in one state. ``dock run --dry-run`` created ``db/spolia.sqlite``
anyway, because it opened the writer before it checked the flag -- and the
review found it, not the tests. So this sweeps every command that accepts the
flag, from several workdir states, and compares the whole tree.

Exit codes are deliberately ignored: a command that refuses for want of an
argument is fine. What is not fine is writing while refusing.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from tests.cli_harness import rekey_pose_cache, run

pytestmark = pytest.mark.chem

#: Minimal argv per command, enough to get past argument parsing where that is
#: cheap. Commands left out are invoked bare.
EXTRA_ARGV: dict[str, list[str]] = {
    "describe": ["--object", "fragment", "--id", "XXXXXXXXXXXXXX-XXXXXXXXXX-N"],
    "dock export": ["--top-k", "2"],
    "select export": ["--rank", "1"],
    "select show": ["--rank", "1"],
    "cache clear": ["--stage", "derived", "--yes"],
    "report build": ["--format", "json"],
    "calibrate run": ["--trials", "2"],
}


def _commands_with_dry_run() -> list[list[str]]:
    schema = run("schema", "--json")
    assert schema.exit_code == 0, schema.stdout
    out: list[list[str]] = []
    for command in schema.json["result"]["commands"]:
        if any(o["name"] == "--dry-run" for o in command.get("options", [])):
            path = [p for p in command["path"] if p]
            # These two cannot write by construction and are exercised
            # constantly elsewhere; skipping them keeps the sweep quick.
            if path in (["schema"], ["version"]):
                continue
            out.append(path)
    assert len(out) > 20, out
    return out


#: SQLite's write-ahead log and shared-memory files. Measured: opening a WAL
#: database *read-only* creates both and leaves them behind, so they are not
#: evidence that a command wrote anything -- they are what reading a WAL
#: database costs. The database file itself, and every other path, is checked.
_JOURNAL_SUFFIXES = ("-wal", "-shm")


def _tree(root: Path) -> dict[str, Any]:
    """Every path under ``root``, with file contents hashed."""
    snapshot: dict[str, Any] = {}
    for path in sorted(root.rglob("*")):
        if path.name.endswith(_JOURNAL_SUFFIXES):
            continue
        key = str(path.relative_to(root))
        if path.is_dir():
            snapshot[key] = "dir"
        else:
            try:
                snapshot[key] = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as exc:  # pragma: no cover - unreadable file
                snapshot[key] = f"unreadable: {exc}"
    return snapshot


def _diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(k for k in set(before) & set(after) if before[k] != after[k])
    return {"added": added, "removed": removed, "changed": changed}


def _state_empty(workdir: Path, fixtures: Path) -> None:
    return None


def _state_prepared(workdir: Path, fixtures: Path) -> None:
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
    assert run("library", "prepare", "--json").exit_code == 0


def _state_with_poses(workdir: Path, fixtures: Path) -> None:
    cache = fixtures / "cache" / "poses.sqlite"
    if not cache.is_file():
        pytest.skip("recorded pose cache fixture is absent")
    (workdir / "db").mkdir(parents=True, exist_ok=True)
    shutil.copy2(cache, workdir / "db" / "spolia.sqlite")
    _state_prepared(workdir, fixtures)
    rekey_pose_cache(workdir)
    assert run("select", "run", "--set-size", "3", "--per-subpocket", "8", "--json")


STATES = {
    "empty": _state_empty,
    "prepared": _state_prepared,
    "with-poses": _state_with_poses,
}


@pytest.mark.parametrize("state", sorted(STATES))
def test_no_command_writes_anything_under_dry_run(
    workdir: Path, fixtures: Path, state: str
) -> None:
    """The whole surface, in one state each. Reports every offender at once."""
    STATES[state](workdir, fixtures)

    offenders: dict[str, Any] = {}
    for path in _commands_with_dry_run():
        label = " ".join(path)
        before = _tree(workdir)
        run(*path, *EXTRA_ARGV.get(label, []), "--dry-run", "--json")
        after = _tree(workdir)
        if before != after:
            offenders[label] = _diff(before, after)

    assert not offenders, (
        "these commands wrote to the workdir under --dry-run:\n"
        + json.dumps(offenders, indent=2, sort_keys=True)
    )


def test_dry_run_does_not_create_the_pose_database(workdir: Path, fixtures: Path) -> None:
    """The case the review found, pinned on its own.

    ``dock run`` opened ``db.writer()`` before testing the flag, so planning a
    run created an empty database -- which then made a *different* test's
    "there is no database yet" premise false, and would leave the file in any
    caller's workdir."""
    _state_prepared(workdir, fixtures)
    db = workdir / "db" / "spolia.sqlite"
    assert not db.exists()

    for argv in (
        ("dock", "run"),
        ("dock", "run", "--shard", "0/64"),
        ("dock", "status"),
        ("dock", "ls"),
        ("select", "run"),
        ("report", "build"),
        ("run",),
    ):
        run(*argv, "--dry-run", "--json")
        assert not db.exists(), f"{' '.join(argv)} --dry-run created {db}"
