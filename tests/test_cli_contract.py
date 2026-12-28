"""The agent-facing contract.

``test_stdout_is_always_one_json_object`` is the load-bearing test here: it
protects every guarantee an agent relies on, and any stray ``print()`` in the
codebase fails it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.cli_harness import run

from spolia.core.errors import REGISTRY
from spolia.core.exitcodes import Exit

#: Every command, in invocations that are valid without external inputs.
SUCCEEDING = [
    ("version",),
    ("status",),
    ("schema",),
    ("schema", "--format", "markdown"),
    ("config", "validate"),
    ("config", "show"),
]

FAILING = [
    (("dock",), Exit.USAGE),  # group with no verb
    (("config",), Exit.USAGE),
    (("version", "--nonsuch"), Exit.USAGE),
    (("version", "--jobs", "abc"), Exit.USAGE),
    (("version", "--schema-version", "99"), Exit.SCHEMA_MISMATCH),
]


@pytest.mark.parametrize("argv", SUCCEEDING, ids=lambda a: " ".join(a))
def test_succeeding_commands_emit_valid_json(
    argv: tuple[str, ...], workdir: Path
) -> None:
    res = run(*argv, "--json")
    assert res.exit_code == 0, res.stderr
    payload = res.json
    assert payload["status"] in {"ok", "noop", "partial", "started"}
    assert payload["exit_code"] == res.exit_code


@pytest.mark.parametrize(
    "argv,expected",
    FAILING,
    ids=lambda v: " ".join(v) if isinstance(v, tuple) else str(v),
)
def test_failing_commands_emit_valid_json(
    argv: tuple[str, ...], expected: Exit, workdir: Path
) -> None:
    res = run(*argv, "--json")
    payload = res.json
    assert payload["status"] == "error"
    assert payload["exit_code"] == int(expected)
    assert res.exit_code == int(expected)
    assert payload["error"]["hint"].strip()


@pytest.mark.parametrize(
    "argv",
    [*SUCCEEDING, *[a for a, _ in FAILING]],
    ids=lambda a: " ".join(a),
)
def test_stdout_is_always_one_json_object(argv: tuple[str, ...], workdir: Path) -> None:
    """stdout is exactly one JSON object, on success and on failure alike.

    This single assertion underpins the whole agent contract.
    """
    res = run(*argv, "--json")
    payload = json.loads(res.stdout)  # raises if stdout carries anything else
    assert isinstance(payload, dict)
    assert res.stdout.endswith("\n")
    assert res.stdout.count("\n") == 1, "compact JSON must be a single line"
    assert "\x1b" not in res.stdout, "no ANSI escapes on stdout"


@pytest.mark.parametrize(
    "argv", [*SUCCEEDING, *[a for a, _ in FAILING]], ids=lambda a: " ".join(a)
)
def test_envelope_exit_code_matches_process_exit(
    argv: tuple[str, ...], workdir: Path
) -> None:
    res = run(*argv, "--json")
    assert res.json["exit_code"] == res.exit_code


def test_json_is_implied_when_stdout_is_not_a_tty(workdir: Path) -> None:
    """An agent never has to remember --json."""
    res = run("version")
    assert json.loads(res.stdout)["command"] == "version"


def test_text_mode_is_not_json(workdir: Path) -> None:
    res = run("version", "--text")
    assert res.exit_code == 0
    with pytest.raises(json.JSONDecodeError):
        json.loads(res.stdout)


def test_pretty_is_multiline(workdir: Path) -> None:
    res = run("version", "--json", "--pretty")
    assert res.stdout.count("\n") > 1
    assert json.loads(res.stdout)


def test_universal_option_works_on_subcommand(workdir: Path) -> None:
    """The Typer trap: --json declared only on the root would fail here."""
    res = run("config", "validate", "--json")
    assert res.exit_code == 0
    assert json.loads(res.stdout)["command"] == "config validate"


def test_universal_option_works_before_subcommand(workdir: Path) -> None:
    res = run("--json", "config", "validate")
    assert json.loads(res.stdout)["command"] == "config validate"


def test_next_is_present_on_non_error_success(workdir: Path) -> None:
    res = run("status", "--json")
    payload = res.json
    assert "next" in payload
    assert isinstance(payload["next"], list)


def test_group_without_verb_is_repairable(workdir: Path) -> None:
    res = run("config", "--json")
    err = res.json["error"]
    assert err["code"] == "INCOMPLETE_COMMAND"
    assert set(err["details"]["available_verbs"]) >= {"init", "show", "validate"}


def test_unknown_option_suggests_a_real_flag(workdir: Path) -> None:
    res = run("version", "--sed", "1", "--json")
    err = res.json["error"]
    assert err["code"] == "UNKNOWN_OPTION"
    assert "--seed" in err["details"]["did_you_mean"]


def test_unknown_option_offers_no_weak_guess(workdir: Path) -> None:
    """A bad guess is worse than none: available_options tells the whole truth."""
    res = run("version", "--totallyunrelated", "--json")
    err = res.json["error"]
    assert err["details"]["did_you_mean"] == []
    assert "--workdir" in err["details"]["available_options"]


def test_traceback_never_reaches_stdout(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import spolia.cli.status_cmd as status_cmd

    def boom(_ctx: object) -> None:
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(status_cmd, "body", boom)
    res = run("status", "--json")
    assert res.exit_code == int(Exit.INTERNAL)
    payload = res.json
    assert payload["error"]["code"] == "INTERNAL"
    assert "Traceback" not in res.stdout
    assert "traceback" not in payload["error"]["details"]


def test_traceback_is_available_under_verbose(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import spolia.cli.status_cmd as status_cmd

    def boom(_ctx: object) -> None:
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(status_cmd, "body", boom)
    res = run("status", "--json", "--verbose")
    assert "Traceback" in res.json["error"]["details"]["traceback"]
    assert "Traceback" not in res.stdout.split('"traceback"')[0]


def test_schema_lists_every_exit_code_and_error_code(workdir: Path) -> None:
    schema = run("schema", "--json").json["result"]
    assert {e["code"] for e in schema["exit_codes"]} == {int(e) for e in Exit}
    assert {e["code"] for e in schema["error_codes"]} == set(REGISTRY)


def test_schema_marks_cache_key_options(workdir: Path) -> None:
    """An agent must be able to see which flag triggers an expensive re-dock."""
    schema = run("schema", "--json").json["result"]
    by_path = {" ".join(c["path"]): c for c in schema["commands"]}
    assert by_path, "schema produced no commands"
    select = {opt["name"]: opt for opt in by_path["select run"]["options"]}
    assert select["--compare"]["affects_cache_key"] is True
    for cmd in by_path.values():
        for opt in cmd["options"]:
            assert isinstance(opt["affects_cache_key"], bool)


def test_schema_stage_graph_is_a_dag_with_satisfiable_requires(workdir: Path) -> None:
    schema = run("schema", "--json").json["result"]
    provided: set[str] = set()
    for stage in schema["stages"]:
        unmet = set(stage["requires"]) - provided
        assert not unmet, f"{stage['name']} requires unprovided {unmet}"
        provided |= set(stage["provides"])


def test_schema_for_one_command(workdir: Path) -> None:
    res = run("schema", "--command", "config show", "--json")
    cmds = res.json["result"]["commands"]
    assert [c["path"] for c in cmds] == [["config", "show"]]


def test_schema_rejects_unknown_command(workdir: Path) -> None:
    res = run("schema", "--command", "no such thing", "--json")
    assert res.exit_code == int(Exit.USAGE)
    assert res.json["error"]["code"] == "INVALID_ARGUMENT"


def test_timeout_is_enforced_not_just_parsed(workdir: Path, fixtures: Path) -> None:
    """``--timeout`` was stored on the context and never read, so an agent with
    a tool timeout had no way to bound a long run. It is checked between units
    of work, so what finished is still checkpointed and a re-run resumes."""
    from spolia.core.exitcodes import Exit

    # Already past the deadline when the first unit of work completes.
    res = run(
        "library",
        "import",
        "--input",
        str(fixtures / "library" / "fragments40.smi"),
        "--timeout",
        "0.000001",
        "--json",
    )
    assert res.exit_code == int(Exit.TIMEOUT), res.stdout
    err = res.json["error"]
    assert err["code"] == "COMMAND_TIMEOUT"
    assert err["retryable"] is True
    assert "--timeout" in err["hint"]

    # A generous timeout must not interfere.
    ok = run(
        "library",
        "import",
        "--input",
        str(fixtures / "library" / "fragments40.smi"),
        "--timeout",
        "600",
        "--json",
    )
    assert ok.exit_code == 0, ok.stdout

    # 0 means unlimited here as everywhere else in the CLI, so it must not be
    # read as a deadline that has already passed.
    unlimited = run(
        "library",
        "import",
        "--input",
        str(fixtures / "library" / "fragments40.smi"),
        "--timeout",
        "0",
        "--json",
    )
    assert unlimited.exit_code == 0, unlimited.stdout
