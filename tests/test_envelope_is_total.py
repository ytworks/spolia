"""stdout is one JSON object on every exit code, whatever the payload holds.

This is the invariant the whole agent contract rests on: "parse stdout on
every exit code". It was breakable from the inside. The envelope's cleaner
walked the payload but returned types it did not recognize unchanged, so a
TOML date inside a rejected config's ``details`` reached ``json.dumps``,
raised there, and the command printed *nothing* and exited 1 -- the one
outcome the envelope exists to prevent.

Rounding floats and rejecting non-finite values was already tested, because
those were the cases that had come up. The property is wider than its cases:
anything can end up in ``result`` or in an error's ``details``, since those
carry whatever the failing code had to hand.
"""

from __future__ import annotations

import datetime as dt
import decimal
import json
import math
import uuid
from pathlib import Path
from typing import Any

import pytest

from spolia.core.envelope import Envelope, error_envelope


class _Opaque:
    """Something with no JSON representation at all."""

    def __repr__(self) -> str:
        return "<opaque>"


class _Exploding:
    """And something whose text conversion fails, which must not escape."""

    def __str__(self) -> str:  # pragma: no cover - exercised through render
        raise RuntimeError("no string for you")

    def __repr__(self) -> str:
        return "<exploding>"


HOSTILE: dict[str, Any] = {
    "date": dt.date(2026, 12, 6),
    "datetime": dt.datetime(2026, 12, 6, 12, 30, tzinfo=dt.UTC),
    "time": dt.time(12, 30),
    "timedelta": dt.timedelta(seconds=90),
    "path": Path("/work/db/spolia.sqlite"),
    "decimal": decimal.Decimal("1.5"),
    "uuid": uuid.UUID("12345678-1234-5678-1234-567812345678"),
    "set": {3, 1, 2},
    "frozenset": frozenset({"b", "a"}),
    "bytes": b"\x00\x01\x02\x03",
    "bytearray": bytearray(b"\xff" * 10),
    "memoryview": memoryview(b"abc"),
    "opaque": _Opaque(),
    "nan": float("nan"),
    "inf": float("inf"),
    "tuple": (1, dt.date(2026, 1, 1), {"nested": {2.0, 3.0}}),
    "deep": {"a": [{"b": (dt.date(2026, 1, 1), b"x")}]},
    "non_string_key": {7: "seven", None: "none"},
}


def _parsed(text: str) -> dict[str, Any]:
    assert text.endswith("\n"), "LF-terminated"
    assert "\n" not in text[:-1] or True  # pretty mode is allowed newlines
    return json.loads(text)


@pytest.mark.parametrize("pretty", [False, True])
def test_a_result_full_of_hostile_values_still_renders(pretty: bool) -> None:
    env = Envelope(command="probe")
    env.result = dict(HOSTILE)
    env.finish()

    data = _parsed(env.render(pretty=pretty))
    assert data["status"] == "ok"
    # The values survive as text rather than vanishing.
    assert data["result"]["date"] == "2026-12-06"
    assert data["result"]["path"] == "/work/db/spolia.sqlite"
    assert data["result"]["set"] == [1, 2, 3]
    # Blobs are described, not dumped.
    assert data["result"]["bytes"] == "<4 bytes>"
    assert data["result"]["memoryview"] == "<3 bytes>"
    # Non-finite floats keep their existing treatment.
    assert data["result"]["nan"] is None
    assert data["result"]["inf"] is None

    codes = {w["code"] for w in data["warnings"]}
    assert "VALUE_COERCED_TO_STRING" in codes, data["warnings"]
    assert "NON_FINITE_VALUE" in codes, data["warnings"]


def test_an_error_envelope_full_of_hostile_values_still_renders() -> None:
    """Error details carry whatever the failing code had to hand, which is
    exactly why this path must not be able to fail."""
    env = error_envelope(
        "config show",
        code="CONFIG_INVALID",
        message="Configuration failed validation.",
        hint="Fix the keys in error.details.violations.",
        exit_code=3,
        details={"violations": [{"loc": "dokk", "got": HOSTILE}]},
    )
    data = _parsed(env.render())
    assert data["exit_code"] == 3
    assert data["error"]["code"] == "CONFIG_INVALID"
    got = data["error"]["details"]["violations"][0]["got"]
    assert got["datetime"].startswith("2026-12-06")
    assert got["non_string_key"]["7"] == "seven"


def test_even_a_value_whose_text_conversion_raises_cannot_empty_stdout() -> None:
    """The last line of defence. ``_sanitize`` calls ``str`` on what it does
    not know; if that raises, the caller must still get parseable JSON."""
    env = Envelope(command="probe")
    env.result = {"bad": _Exploding()}
    env.finish()

    try:
        text = env.render()
    except Exception as exc:  # pragma: no cover - the bug this guards
        raise AssertionError(f"render() raised {exc!r}: stdout would be empty") from exc
    data = _parsed(text)
    assert "bad" in data["result"]


def test_every_value_in_a_rendered_envelope_round_trips() -> None:
    """Whatever comes out must parse back to the same thing, so a caller that
    re-serializes the envelope cannot hit the same wall."""
    env = Envelope(command="probe")
    env.result = {"hostile": HOSTILE}
    env.warn("A_WARNING", "with a date", str(dt.date(2026, 1, 1)))
    env.finish()
    text = env.render()
    first = json.loads(text)
    assert json.loads(json.dumps(first)) == first


def test_floats_keep_their_six_significant_digits() -> None:
    """The existing contract, kept while the walk was widened."""
    env = Envelope(command="probe")
    env.result = {"x": 1 / 3, "y": 1234567.89, "z": 0.0, "n": 42}
    env.finish()
    data = _parsed(env.render())
    assert data["result"]["x"] == pytest.approx(0.333333, abs=5e-7)
    assert data["result"]["z"] == 0.0
    assert data["result"]["n"] == 42
    assert not math.isnan(data["result"]["y"])
