"""The documentation must not promise anything that does not exist.

This file exists because the project shipped `AGENTS.md` referencing
`--optimizer` (renamed to `--sampler`), `--detach`, `--log-format`,
`--ignore-tool-versions` and `spolia cache migrate` while four of the five did
not exist. An agent reads AGENTS.md first and acts on it literally, so a stale
reference there is worse than a missing section.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from spolia.schema.build import build_schema

ROOT = Path(__file__).resolve().parent.parent
DOCS = ("AGENTS.md", "README.md", "CLAUDE.md", "docs/errors.md", "docs/cli.md")

#: Groups whose verbs are unambiguous enough to check mechanically.
_GROUPS = (
    "cache",
    "dock",
    "select",
    "library",
    "receptor",
    "report",
    "calibrate",
    "config",
    "subpockets",
)


@pytest.fixture(scope="module")
def surface() -> dict[str, set[str]]:
    schema = build_schema()
    flags = {"--help"}
    for command in schema["commands"]:
        for option in command["options"]:
            flags.add(option["name"])
            flags.update(option.get("aliases") or ())
            # Paired booleans are declared as --x/--no-x, and the negated half
            # is just as real a flag as the positive one.
            flags.update(option.get("negation") or ())
    return {
        "flags": flags,
        "commands": {" ".join(c["path"]) for c in schema["commands"]},
    }


def _mentioned_flags(text: str) -> set[str]:
    """Flags written inside backticks, which is how the docs cite them."""
    return set(re.findall(r"`(--[a-z][a-z0-9-]*)", text))


def _mentioned_commands(text: str) -> set[str]:
    """`spolia <group> <verb>` mentions, restricted to real group names."""
    found = set()
    for group, verb in re.findall(r"spolia ([a-z]+) ([a-z-]+)", text):
        if group in _GROUPS:
            found.add(f"{group} {verb}")
    return found


@pytest.mark.parametrize("doc", DOCS)
def test_docs_mention_no_unknown_flag(doc: str, surface: dict[str, set[str]]) -> None:
    text = (ROOT / doc).read_text()
    mentioned = _mentioned_flags(text)
    # A doc may say a flag does *not* exist; those lines are the exception.
    denied = {
        f
        for f in mentioned
        if re.search(rf"no `{re.escape(f)}`|There is no `{re.escape(f)}`", text)
    }
    unknown = sorted(mentioned - surface["flags"] - denied)
    assert not unknown, (
        f"{doc} cites flags that do not exist: {unknown}. Either implement "
        f"them or correct the document -- an agent will try them verbatim."
    )


@pytest.mark.parametrize("doc", DOCS)
def test_docs_mention_no_unknown_command(doc: str, surface: dict[str, set[str]]) -> None:
    text = (ROOT / doc).read_text()
    unknown = sorted(_mentioned_commands(text) - surface["commands"])
    assert not unknown, f"{doc} cites commands that do not exist: {unknown}"


def test_every_error_hint_cites_only_real_commands(surface: dict[str, set[str]]) -> None:
    """A hint pointing at a command that does not exist is worse than none."""
    from spolia.core.errors import REGISTRY

    bad: dict[str, list[str]] = {}
    for code, cls in REGISTRY.items():
        unknown = sorted(_mentioned_commands(cls.hint_template) - surface["commands"])
        if unknown:
            bad[code] = unknown
    assert not bad, f"error hints cite non-existent commands: {bad}"


def test_every_error_hint_cites_only_real_flags(surface: dict[str, set[str]]) -> None:
    from spolia.core.errors import REGISTRY

    bad: dict[str, list[str]] = {}
    for code, cls in REGISTRY.items():
        mentioned = set(re.findall(r"`(--[a-z][a-z0-9-]*)", cls.hint_template))
        # Hints also name flags in prose without backticks; check those too.
        mentioned |= set(
            re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]{2,})", cls.hint_template)
        )
        unknown = sorted(mentioned - surface["flags"])
        if unknown:
            bad[code] = unknown
    assert not bad, f"error hints cite non-existent flags: {bad}"


def test_the_stage_graph_covers_every_pipeline_command(
    surface: dict[str, set[str]],
) -> None:
    """Every stage in the schema's DAG must be a command that exists."""
    schema = build_schema()
    for stage in schema["stages"]:
        assert stage["command"] in surface["commands"], stage


def test_exit_code_table_in_agents_md_matches_the_registry() -> None:
    """The table an agent branches on must match the frozen enum."""
    from spolia.core.exitcodes import Exit

    text = (ROOT / "AGENTS.md").read_text()
    documented = {
        int(code): name
        for code, name in re.findall(r"^\| (\d+) \| ([A-Z_]+) \|", text, re.M)
    }
    assert documented, "the exit-code table is missing from AGENTS.md"
    for code, name in documented.items():
        assert Exit(code).name == name, f"exit {code} is {Exit(code).name}, not {name}"
    assert set(documented) == {int(e) for e in Exit}, (
        f"AGENTS.md documents {sorted(documented)} but the enum has "
        f"{sorted(int(e) for e in Exit)}"
    )
