"""Drift gates and envelope conformance.

These are deliberately brittle: the agent-facing surface must not change
without a visible diff in the pull request.
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
from tests.cli_harness import run

from spolia.schema.build import build_schema, render_markdown

ROOT = Path(__file__).resolve().parent.parent
COMMITTED_CLI = ROOT / "docs" / "schema" / "cli.v1.json"
COMMITTED_ENVELOPE = ROOT / "docs" / "schema" / "envelope.v1.schema.json"
COMMITTED_CLI_MD = ROOT / "docs" / "cli.md"


def test_committed_cli_schema_is_current() -> None:
    expected = json.loads(json.dumps(build_schema(), indent=2, sort_keys=True))
    actual = json.loads(COMMITTED_CLI.read_text())
    assert actual == expected, (
        "The CLI surface changed. Run `make schema` and review the diff -- "
        "docs/schema/cli.v1.json is the agent-facing contract."
    )


def test_committed_cli_markdown_is_current() -> None:
    assert COMMITTED_CLI_MD.read_text() == render_markdown(build_schema()), (
        "docs/cli.md is stale. Run `make schema`."
    )


@pytest.mark.parametrize(
    "argv",
    [
        ("version",),
        ("status",),
        ("config", "validate"),
        ("config", "show"),
        ("doctor",),
        ("config",),  # error envelope
        ("version", "--nonsuch"),  # error envelope
    ],
    ids=lambda a: " ".join(a),
)
def test_envelope_conforms_to_published_schema(
    argv: tuple[str, ...], workdir: Path
) -> None:
    schema = json.loads(COMMITTED_ENVELOPE.read_text())
    payload = json.loads(run(*argv, "--json").stdout)
    jsonschema.validate(payload, schema)


def test_envelope_schema_rejects_an_envelope_with_both_result_and_error() -> None:
    """The oneOf guard must actually bite."""
    schema = json.loads(COMMITTED_ENVELOPE.read_text())
    bad = {
        "schema_version": "1",
        "spolia_version": "0.1.0",
        "command": "x",
        "status": "ok",
        "exit_code": 0,
        "started_at": "2026-01-01T00:00:00.000Z",
        "artifacts": [],
        "warnings": [],
        "next": [],
        "result": {},
        "error": {
            "code": "X",
            "message": "m",
            "hint": "h",
            "retryable": False,
            "details": {},
        },
    }
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)


def test_envelope_schema_requires_a_non_empty_hint() -> None:
    schema = json.loads(COMMITTED_ENVELOPE.read_text())
    bad = {
        "schema_version": "1",
        "spolia_version": "0.1.0",
        "command": "x",
        "status": "error",
        "exit_code": 2,
        "started_at": "2026-01-01T00:00:00.000Z",
        "artifacts": [],
        "warnings": [],
        "next": [],
        "error": {
            "code": "X",
            "message": "m",
            "hint": "",
            "retryable": False,
            "details": {},
        },
    }
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)
