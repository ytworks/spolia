"""Every hint has to name something the caller can actually do.

Advice that cannot be followed is worse than no advice: the caller spends a
command finding out, and the loop makes no progress. Two rounds of review
found exactly that -- a hint telling the caller to re-run "without --shard"
when the shard came from the config and no flag can clear it, and a hint
sending them to ``library prepare`` when they had just run it.

So this parses every ``spolia ...`` command appearing in any hint -- the error
registry's, and the ones ``status`` produces in ``blocked[]`` -- and asserts
the CLI accepts that argv. It cannot prove the advice is *wise*, but it proves
it is a command that exists, with flags that exist, in a shape the parser
takes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.cli_harness import run

pytestmark = pytest.mark.chem

#: Placeholders a hint uses where the caller supplies the value.
_PLACEHOLDERS = ("<", ">", "I/N")


def _command_paths() -> list[tuple[str, ...]]:
    """Every command path the CLI has, longest first."""
    schema = run("schema", "--json")
    assert schema.exit_code == 0, schema.stdout
    paths = [
        tuple(p for p in command["path"] if p)
        for command in schema.json["result"]["commands"]
    ]
    return sorted(paths, key=len, reverse=True)


def _commands_in(
    text: str, paths: list[tuple[str, ...]] | None = None
) -> list[list[str]]:
    """The ``spolia ...`` invocations in a hint.

    Anchored on the real command paths and then on flags, because a regex over
    prose happily reads "spolia deliberately has no pocket detection" as a
    command and then reports the English as a bug.
    """
    paths = paths if paths is not None else _command_paths()
    out: list[list[str]] = []
    tokens = text.replace("\n", " ").split()
    for index, token in enumerate(tokens):
        if token != "spolia":
            continue
        rest = tokens[index + 1 :]
        match = next(
            (p for p in paths if tuple(rest[: len(p)]) == p),
            None,
        )
        if match is None:
            continue
        argv = list(match)
        cursor = len(match)
        while cursor < len(rest):
            word = rest[cursor].rstrip(".,;:)")
            if word.startswith("--"):
                argv.append(word)
                cursor += 1
                # A value follows only if it is not prose: no trailing
                # punctuation, not another flag, and not a sentence word.
                if cursor < len(rest):
                    candidate = rest[cursor]
                    if (
                        not candidate.startswith("--")
                        and candidate == candidate.rstrip(".,;:")
                        and ("/" in candidate or candidate.isdigit() or "<" in candidate)
                    ):
                        argv.append(candidate)
                        cursor += 1
                continue
            break
        if any(token in " ".join(argv) for token in _PLACEHOLDERS):
            # The caller fills these in; the docs-contract test checks that
            # the flag names themselves exist.
            argv = [a for a in argv if not any(t in a for t in _PLACEHOLDERS)]
        out.append(argv)
    return out


def _parses(argv: list[str]) -> tuple[bool, str]:
    """Whether the CLI accepts this argv shape, without running it."""
    import click

    from spolia.cli.main import build_cli

    cli = build_cli()
    try:
        # ``resilient_parsing`` stops Click from executing anything while
        # still rejecting unknown commands and options.
        ctx = click.Context(cli, resilient_parsing=False)
        node: Any = cli
        rest = list(argv)
        while rest and isinstance(node, click.Group):
            name = rest[0]
            child = node.get_command(ctx, name)
            if child is None:
                return False, f"no such command: {name}"
            node = child
            rest = rest[1:]
        parser = node.make_parser(ctx)
        parser.parse_args(list(rest))
    except click.NoSuchOption as exc:
        return False, str(exc)
    except click.UsageError as exc:
        message = str(exc)
        # A missing *value* is fine: the hint's placeholder was stripped.
        if "requires an argument" in message or "Missing" in message:
            return True, ""
        return False, message
    except Exception as exc:  # pragma: no cover - parser bug, not a hint bug
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def test_every_error_hint_names_a_command_that_parses() -> None:
    """The whole error registry, not just the ones with tests."""
    from spolia.core.errors import REGISTRY

    failures: list[dict[str, Any]] = []
    checked = 0
    for code, cls in sorted(REGISTRY.items()):
        hint = getattr(cls, "hint_template", "") or ""
        for argv in _commands_in(hint):
            checked += 1
            ok, why = _parses(argv)
            if not ok:
                failures.append({"code": code, "argv": argv, "why": why})
    assert checked > 10, checked
    assert not failures, json.dumps(failures, indent=2, sort_keys=True)


def _states(workdir: Path, fixtures: Path) -> list[str]:
    """Walk a workdir through its states, returning a label per step."""
    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    labels = ["empty"]
    yield_points = [
        (
            "receptor",
            [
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
            ],
        ),
        (
            "imported",
            [
                "library",
                "import",
                "--input",
                str(fixtures / "library" / "fragments40.smi"),
            ],
        ),
        ("prepared", ["library", "prepare"]),
    ]
    for label, argv in yield_points:
        assert run(*argv, "--json").exit_code == 0
        labels.append(label)
    return labels


def test_every_blocked_hint_names_a_command_that_parses(
    workdir: Path, fixtures: Path
) -> None:
    """``status`` composes its hints at runtime, so they are checked against a
    workdir walked through its states, and under the configurations whose
    advice has been wrong before."""
    failures: list[dict[str, Any]] = []
    configs = [
        "",
        '[dock]\nshard = "0/64"\n',
        '[dock]\nstore_poses = "none"\n',
        '[dock]\nshard = "0/64"\nstore_poses = "none"\n',
        "[dock]\nmax_fragments = 1\n",
        '[select]\nsubpockets = "file"\n',
    ]
    for state in _states(workdir, fixtures):
        for config in configs:
            (workdir / "spolia.toml").write_text(config)
            status = run("status", "--json")
            if status.exit_code != 0:
                continue
            result = status.json["result"]
            for entry in result["blocked"] + result["next_commands"]:
                text = entry.get("hint") or entry.get("command") or ""
                for argv in _commands_in(text):
                    ok, why = _parses(argv)
                    if not ok:
                        failures.append(
                            {
                                "state": state,
                                "config": config,
                                "argv": argv,
                                "why": why,
                            }
                        )
    assert not failures, json.dumps(failures[:10], indent=2, sort_keys=True)


def test_a_hint_never_tells_the_caller_to_drop_a_config_only_setting(
    workdir: Path, fixtures: Path
) -> None:
    """``--shard`` cannot be cleared by a flag.

    When the shard comes from the config, "re-run without --shard" is not
    something the caller can do with flags, so the hint has to name the config
    key or a route that works -- which is what the review asked for.
    """
    _states(workdir, fixtures)
    (workdir / "spolia.toml").write_text('[dock]\nshard = "0/64"\nstore_poses = "none"\n')
    hints = [e["hint"] for e in run("status", "--json").json["result"]["blocked"]]
    for hint in hints:
        if "without --shard" in hint:
            raise AssertionError(
                f"no flag clears a config shard, so this cannot be followed: {hint}"
            )
        if "--shard" in hint:
            assert "dock.shard" in hint or "--shard I/" in hint, hint
