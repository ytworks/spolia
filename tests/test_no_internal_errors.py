"""No configuration value may produce an INTERNAL error.

Exit 1 means "a bug; report it, do not retry". It is the one code an agent
cannot act on, so reaching it from a *configuration value* is always wrong:
either the value is invalid, which is exit 3 with the offending keys, or it is
valid and must work.

``shard = "0/0"`` matched the ``I/N`` pattern, reached the partition
arithmetic and divided by zero, and came out of ``spolia status`` as exit 1.
It was found in review. This sweeps the boundary values of every option the
schema declares -- zeros, ones, extremes, and the odd shapes of the string
options -- across the read-only commands, and fails on any exit 1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.cli_harness import run

from spolia.core.exitcodes import Exit

pytestmark = pytest.mark.chem

#: Commands that only read, so they can be run against anything without
#: spending real work. ``--dry-run`` keeps the planning paths honest too.
PROBE_COMMANDS: tuple[tuple[str, ...], ...] = (
    ("status",),
    ("doctor",),
    ("config", "show"),
    ("config", "validate"),
    ("dock", "run", "--dry-run"),
    ("dock", "status"),
    ("dock", "ls"),
    ("select", "run", "--dry-run"),
    ("report", "build", "--dry-run"),
    ("run", "--dry-run"),
    ("cache", "stats"),
    ("cache", "ls"),
    ("subpockets", "build", "--dry-run"),
)

#: Boundary values worth trying per option type. Integers and floats get their
#: declared bounds; strings get the shapes that have broken before.
_INT_VALUES = (0, 1, 2)
_SHARD_VALUES = ("0/1", "0/0", "1/1", "5/3", "63/64", "0/64")


def _numeric_cases() -> list[tuple[str, Any]]:
    """``dotted.key`` and value, from the config models' own constraints.

    The models are the authority on what a value may be, so the cases come
    from them rather than from a hand-written list that would go stale the
    moment a field is added.
    """
    from annotated_types import Ge, Gt, Le, Lt
    from pydantic import BaseModel

    from spolia.config.models import SpoliaConfig

    cases: list[tuple[str, Any]] = []

    def walk(model: type[BaseModel], prefix: str) -> None:
        for name, field in model.model_fields.items():
            annotation = field.annotation
            if isinstance(annotation, type) and issubclass(annotation, BaseModel):
                walk(annotation, f"{prefix}{name}.")
                continue
            if annotation not in (int, float, int | None, float | None):
                continue
            values: list[Any] = [0, 1, 2]
            for meta in field.metadata:
                if isinstance(meta, Ge | Le):
                    values.append(meta.ge if isinstance(meta, Ge) else meta.le)
                elif isinstance(meta, Gt | Lt):
                    bound = meta.gt if isinstance(meta, Gt) else meta.lt
                    values.extend([bound, bound + 1 if isinstance(meta, Gt) else bound])
            for value in values:
                cases.append((f"{prefix}{name}", value))

    walk(SpoliaConfig, "")
    assert len(cases) > 30, len(cases)
    return cases


def _write_config(workdir: Path, dotted: str, value: Any) -> None:
    tree: dict[str, Any] = {}
    node = tree
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value
    (workdir / "config.json").write_text(json.dumps({"schema_version": "1", **tree}))


def _prepare(workdir: Path, fixtures: Path) -> None:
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


def _probe(workdir: Path, dotted: str, value: Any) -> list[dict[str, Any]]:
    """Every probe command under one configuration value. Returns the exit-1s."""
    _write_config(workdir, dotted, value)
    failures: list[dict[str, Any]] = []
    for argv in PROBE_COMMANDS:
        res = run(*argv, "--config", str(workdir / "config.json"), "--json")
        if res.exit_code == int(Exit.INTERNAL):
            error = (res.json or {}).get("error") or {}
            failures.append(
                {
                    "command": " ".join(argv),
                    "config": {dotted: value},
                    "message": error.get("message", res.stdout[:300]),
                }
            )
    return failures


def test_no_numeric_boundary_produces_an_internal_error(
    workdir: Path, fixtures: Path
) -> None:
    """Every integer and float option, at its bounds and at 0, 1, 2."""
    _prepare(workdir, fixtures)
    failures: list[dict[str, Any]] = []
    for dotted, value in _numeric_cases():
        failures.extend(_probe(workdir, dotted, value))
    assert not failures, json.dumps(failures[:20], indent=2, sort_keys=True)


@pytest.mark.parametrize("shard", _SHARD_VALUES)
def test_no_shard_shape_produces_an_internal_error(
    workdir: Path, fixtures: Path, shard: str
) -> None:
    """The partition string, including the shapes that are not partitions.

    A value the pattern accepts but the arithmetic cannot use has to come back
    as exit 3 with the key named, never as exit 1.
    """
    _prepare(workdir, fixtures)
    failures = _probe(workdir, "dock.shard", shard)
    assert not failures, json.dumps(failures, indent=2, sort_keys=True)

    # And an unusable partition is reported as the configuration error it is.
    index, _, count = shard.partition("/")
    usable = int(count) >= 1 and int(index) < int(count)
    res = run("status", "--config", str(workdir / "config.json"), "--json")
    if usable:
        assert res.exit_code == 0, res.stdout
    else:
        assert res.exit_code == int(Exit.CONFIG), res.stdout
        assert any(
            "shard" in str(v) for v in res.json["error"]["details"].get("violations", [])
        ), res.stdout


def test_unparseable_and_empty_configs_are_config_errors(
    workdir: Path, fixtures: Path
) -> None:
    """Malformed input is the caller's mistake to fix, not a crash."""
    _prepare(workdir, fixtures)
    config = workdir / "config.json"

    # An empty file is legitimately "no settings", and spolia writes empty
    # spolia.toml files itself, so it is accepted.
    config.write_text("")
    assert run("status", "--config", str(config), "--json").exit_code == 0

    for text in ("{", "[]", "null", "@@@"):
        config.write_text(text)
        res = run("status", "--config", str(config), "--json")
        assert res.exit_code in {int(Exit.CONFIG), int(Exit.INPUT_DATA)}, (
            f"{text!r} -> {res.exit_code}\n{res.stdout}"
        )
        assert res.json["error"]["hint"], res.stdout


def test_a_config_that_would_configure_nothing_is_an_error(
    workdir: Path, fixtures: Path
) -> None:
    """A section with a scalar where a table belongs, or a misspelt section
    name, parsed cleanly and applied nothing: the command then ran with the
    defaults while the caller believed their settings were in force. That is
    the quietest way to get the wrong answer."""
    _prepare(workdir, fixtures)
    config = workdir / "config.json"

    for tree, expected_type in (
        ({"dock": 3}, "section_not_a_table"),
        ({"dock": "x"}, "section_not_a_table"),
        ({"dock": [1]}, "section_not_a_table"),
        ({"select": True}, "section_not_a_table"),
        ({"dokc": {"exhaustiveness": 4}}, "unknown_section"),
        ({"nonsense": 7}, "unknown_section"),
    ):
        config.write_text(json.dumps({"schema_version": "1", **tree}))
        res = run("status", "--config", str(config), "--json")
        assert res.exit_code == int(Exit.CONFIG), (tree, res.stdout)
        violations = res.json["error"]["details"]["violations"]
        assert any(v["type"] == expected_type for v in violations), violations
        assert any(v["loc"] in tree for v in violations), violations

    # JSON has no comments, so an underscored key is the convention for one --
    # spolia's own container smoke config uses it, and rejecting it broke the
    # image smoke test. Ignored on purpose is not the same as dropped by
    # accident, so only the underscored form is accepted.
    config.write_text(
        json.dumps({"_comment": "why this config exists", "schema_version": "1"})
    )
    assert run("status", "--config", str(config), "--json").exit_code == 0
    config.write_text(json.dumps({"comment": "not underscored", "schema_version": "1"}))
    assert run("status", "--config", str(config), "--json").exit_code == int(Exit.CONFIG)

    # And the config spolia ships for the container must stay valid.
    shipped = Path(__file__).resolve().parent.parent / "docker" / "smoke.json"
    if shipped.is_file():
        assert (
            run("config", "validate", "--config", str(shipped), "--json").exit_code == 0
        )

    # A near miss suggests the real name.
    config.write_text(json.dumps({"schema_version": "1", "dokc": {}}))
    violations = run("status", "--config", str(config), "--json").json["error"][
        "details"
    ]["violations"]
    assert "dock" in violations[0]["did_you_mean"], violations

    # Both layouts of a real section still work.
    for tree in (
        {"dock": {"exhaustiveness": 4}},
        {"library": {"import": {"name": "x"}}},
        {"library_import": {"name": "x"}},
    ):
        config.write_text(json.dumps({"schema_version": "1", **tree}))
        assert run("status", "--config", str(config), "--json").exit_code == 0, tree


def test_a_workdir_path_with_reserved_characters_works_end_to_end(
    tmp_path: Path, fixtures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``#`` and ``?`` are URI delimiters, so a workdir named with them made
    SQLite open a different, empty database -- and create a stray file beside
    the workdir. Every read then failed with "no such table"."""
    import shutil

    from tests.cli_harness import rekey_pose_cache

    cache = fixtures / "cache" / "poses.sqlite"
    if not cache.is_file():
        pytest.skip("recorded pose cache fixture is absent")

    for name in ("job#1", "job?1", "job#1?x"):
        work = tmp_path / name
        (work / "db").mkdir(parents=True)
        shutil.copy2(cache, work / "db" / "spolia.sqlite")
        monkeypatch.chdir(work)
        _prepare(work, fixtures)
        rekey_pose_cache(work)

        before = sorted(p.name for p in tmp_path.iterdir())
        res = run("dock", "run", "--dry-run", "--json")
        assert res.exit_code == 0, (name, res.stdout)
        assert res.json["result"]["plan"][0]["cached"] > 0, (name, res.stdout)
        assert run("status", "--json").exit_code == 0, name
        assert sorted(p.name for p in tmp_path.iterdir()) == before, (
            f"working in {name!r} created something beside the workdir"
        )
