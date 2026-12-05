"""Invariants on the error registry -- this is the contract agents act on."""

from __future__ import annotations

import re

import pytest

from spolia.core import errors
from spolia.core.exitcodes import EXIT_MEANINGS, Exit

REGISTRY = errors.REGISTRY

# A hint is actionable if it names a runnable spolia command, names a flag to
# change, or explicitly tells the agent to ask a human / install something.
_ACTIONABLE = re.compile(r"spolia [a-z]|--[a-z][a-z-]+|\bAsk\b|\bInstall\b|\bProvide\b")


def test_registry_is_populated() -> None:
    assert len(REGISTRY) >= 20


@pytest.mark.parametrize("code", sorted(REGISTRY))
def test_code_matches_class_attribute(code: str) -> None:
    assert REGISTRY[code].code == code


@pytest.mark.parametrize("code", sorted(REGISTRY))
def test_code_is_screaming_snake_case(code: str) -> None:
    assert re.fullmatch(r"[A-Z][A-Z0-9_]*", code), code


@pytest.mark.parametrize("code", sorted(REGISTRY))
def test_hint_is_non_empty_and_actionable(code: str) -> None:
    hint = REGISTRY[code].hint_template
    assert hint.strip(), f"{code} has an empty hint"
    assert _ACTIONABLE.search(hint), f"{code} hint is not actionable: {hint!r}"


@pytest.mark.parametrize("code", sorted(REGISTRY))
def test_exit_code_is_a_known_nonzero_exit(code: str) -> None:
    exit_code = REGISTRY[code].exit_code
    assert exit_code in EXIT_MEANINGS
    assert exit_code != Exit.OK, f"{code} cannot succeed"


@pytest.mark.parametrize("code", sorted(REGISTRY))
def test_retryable_errors_are_transient_classes(code: str) -> None:
    """Only genuinely transient conditions may advertise retryability."""
    cls = REGISTRY[code]
    if cls.retryable:
        assert cls.exit_code in {
            Exit.TIMEOUT,
            Exit.CANCELLED,
            Exit.PARTIAL,
            Exit.LOCKED,
            Exit.RESOURCES,
        }, f"{code} claims retryable with exit {cls.exit_code!r}"


def test_to_dict_shape() -> None:
    err = errors.BoxRequired("no box given", details={"pdb": "x.pdb"})
    d = err.to_dict()
    assert set(d) == {
        "code",
        "message",
        "hint",
        "retryable",
        "retry_after_s",
        "details",
        "caused_by",
        "docs_url",
    }
    assert d["code"] == "BOX_REQUIRED"
    assert d["details"] == {"pdb": "x.pdb"}
    assert d["docs_url"].endswith("#box_required")


def test_instance_hint_overrides_template() -> None:
    err = errors.BoxRequired("x", hint="spolia status --json")
    assert err.hint == "spolia status --json"


def test_duplicate_code_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="duplicate"):

        class _Dup(errors.BoxRequired):
            code = "BOX_REQUIRED"


def test_every_exit_code_has_a_meaning() -> None:
    assert set(EXIT_MEANINGS) == set(Exit)


def test_exit_values_are_unique_and_stable() -> None:
    assert len({e.value for e in Exit}) == len(Exit)
    # Frozen contract: these three are relied on most heavily.
    assert (Exit.OK, Exit.USAGE, Exit.PRECONDITION) == (0, 2, 5)
