"""The stdout envelope.

Every command prints exactly one compact JSON object on stdout -- on success
*and* on failure -- so an agent has a single parse rule: read stdout as JSON,
whatever the exit code. Human-facing progress and logs go to stderr only.

Invariants enforced by tests:

* ``exit_code`` inside the envelope equals the process exit status.
* ``next`` is present on every non-error success; it is the field that lets an
  agent be told its next move instead of inferring it.
* No NaN/Infinity (which is invalid JSON) -- non-finite floats become ``null``
  plus a warning.
* UTF-8, LF-terminated, never any ANSI on stdout.
* Floats are rounded to 6 significant digits so envelopes diff cleanly.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Self

from spolia.core.exitcodes import Exit

#: The envelope contract version. Callers pin it with ``--schema-version``.
SCHEMA_VERSION = "1"
SUPPORTED_SCHEMA_VERSIONS = ("1",)

_SIGNIFICANT_DIGITS = 6


class Status(StrEnum):
    OK = "ok"
    NOOP = "noop"
    PARTIAL = "partial"
    ERROR = "error"
    STARTED = "started"


def utcnow_iso() -> str:
    return (
        _dt.datetime.now(_dt.UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _sanitize(
    value: Any, nonfinite: list[str], coerced: list[str], path: str = "$"
) -> Any:
    """Make ``value`` JSON-representable, whatever it is.

    The contract is that stdout is one JSON object on *every* exit code, so
    this walk has to be total. It used to return unknown objects unchanged,
    and a TOML date inside an error's details then raised inside
    ``json.dumps``: the command printed nothing at all and exited 1, which is
    the one outcome the envelope exists to prevent. Anything unrecognized
    becomes a string, and the substitution is reported as a warning rather
    than made silently.
    """
    if isinstance(value, bool) or value is None or isinstance(value, int | str):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            nonfinite.append(path)
            return None
        if value == 0.0:
            return 0.0
        exponent = math.floor(math.log10(abs(value)))
        return round(value, max(0, _SIGNIFICANT_DIGITS - 1 - exponent))
    if isinstance(value, StrEnum):
        return str(value)
    if isinstance(value, dict):
        return {
            str(k): _sanitize(v, nonfinite, coerced, f"{path}.{k}")
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [
            _sanitize(v, nonfinite, coerced, f"{path}[{i}]") for i, v in enumerate(value)
        ]
    if isinstance(value, set | frozenset):
        return sorted(
            (_sanitize(v, nonfinite, coerced, f"{path}[]") for v in value),
            key=repr,
        )
    if isinstance(value, bytes | bytearray | memoryview):
        # Pose blobs live in this shape; their contents have no business on
        # stdout even if they could be encoded.
        coerced.append(path)
        return f"<{len(bytes(value))} bytes>"
    coerced.append(path)
    return _as_text(value)


def _as_text(value: Any) -> str:
    """``str(value)``, which is itself allowed to fail.

    A function whose contract is "cannot fail" has to guard its own calls:
    ``__str__`` and ``__repr__`` are arbitrary code, and one of them raising
    would empty stdout just as surely as an unserializable type did.
    """
    for convert in (str, repr):
        try:
            return convert(value)
        except Exception:  # the point is that anything here may raise
            continue
    return f"<unrenderable {type(value).__name__}>"


@dataclass(slots=True)
class Warning_:
    code: str
    message: str
    hint: str
    count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "count": self.count,
            "message": self.message,
            "hint": self.hint,
        }


@dataclass(slots=True)
class NextStep:
    command: str
    why: str

    def to_dict(self) -> dict[str, Any]:
        return {"command": self.command, "why": self.why}


@dataclass(slots=True)
class Artifact:
    role: str
    path: str
    bytes: int | None = None
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "path": self.path}
        if self.bytes is not None:
            d["bytes"] = self.bytes
        if self.sha256 is not None:
            d["sha256"] = self.sha256
        return d


@dataclass(slots=True)
class CacheInfo:
    stage: str
    key: str
    hit: bool
    inputs: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "key": self.key,
            "hit": self.hit,
            "inputs": self.inputs,
        }


@dataclass(slots=True)
class Counts:
    total: int = 0
    done: int = 0
    cached: int = 0
    failed: int = 0
    skipped: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "done": self.done,
            "cached": self.cached,
            "failed": self.failed,
            "skipped": self.skipped,
        }


@dataclass
class Envelope:
    """The one object a command writes to stdout."""

    command: str
    status: Status = Status.OK
    exit_code: Exit = Exit.OK
    run_id: str = ""
    workdir: str = ""
    spolia_version: str = ""
    schema_version: str = SCHEMA_VERSION
    argv_digest: str = ""
    started_at: str = field(default_factory=utcnow_iso)
    finished_at: str | None = None
    duration_s: float | None = None
    cache: CacheInfo | None = None
    counts: Counts | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    partial_result: dict[str, Any] | None = None
    artifacts: list[Artifact] = field(default_factory=list)
    warnings: list[Warning_] = field(default_factory=list)
    next: list[NextStep] = field(default_factory=list)
    _monotonic_start: float = field(default_factory=time.monotonic, repr=False)

    def warn(self, code: str, message: str, hint: str, count: int = 1) -> Self:
        self.warnings.append(Warning_(code=code, message=message, hint=hint, count=count))
        return self

    def suggest(self, command: str, why: str) -> Self:
        self.next.append(NextStep(command=command, why=why))
        return self

    def add_artifact(self, role: str, path: str, **kw: Any) -> Self:
        self.artifacts.append(Artifact(role=role, path=str(path), **kw))
        return self

    def finish(self) -> Self:
        if self.finished_at is None:
            self.finished_at = utcnow_iso()
            self.duration_s = round(time.monotonic() - self._monotonic_start, 3)
        return self

    def to_dict(self) -> dict[str, Any]:
        self.finish()
        raw: dict[str, Any] = {
            "schema_version": self.schema_version,
            "spolia_version": self.spolia_version,
            "command": self.command,
            "argv_digest": self.argv_digest,
            "status": str(self.status),
            "exit_code": int(self.exit_code),
            "run_id": self.run_id,
            "workdir": self.workdir,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": self.duration_s,
        }
        if self.cache is not None:
            raw["cache"] = self.cache.to_dict()
        if self.counts is not None:
            raw["counts"] = self.counts.to_dict()
        if self.error is not None:
            raw["error"] = self.error
            raw["partial_result"] = self.partial_result
        else:
            raw["result"] = self.result if self.result is not None else {}
        raw["artifacts"] = [a.to_dict() for a in self.artifacts]
        raw["warnings"] = [w.to_dict() for w in self.warnings]
        raw["next"] = [n.to_dict() for n in self.next]

        nonfinite: list[str] = []
        coerced: list[str] = []
        cleaned = _sanitize(raw, nonfinite, coerced)
        if coerced:
            cleaned["warnings"].append(
                Warning_(
                    code="VALUE_COERCED_TO_STRING",
                    message=(
                        f"{len(coerced)} value(s) were not JSON types and were "
                        f"rendered as strings to keep stdout valid JSON: "
                        f"{', '.join(coerced[:5])}"
                    ),
                    hint=(
                        "The value is shown as text; if you need it typed, "
                        "report where it came from."
                    ),
                    count=len(coerced),
                ).to_dict()
            )
        if nonfinite:
            cleaned["warnings"].append(
                Warning_(
                    code="NON_FINITE_VALUE",
                    message=(
                        f"{len(nonfinite)} non-finite float(s) were replaced with "
                        f"null to keep stdout valid JSON: {', '.join(nonfinite[:5])}"
                    ),
                    hint=(
                        "This indicates a numerical problem upstream. Re-run with "
                        "--verbose and report it if it persists."
                    ),
                    count=len(nonfinite),
                ).to_dict()
            )
        return cleaned

    def render(self, pretty: bool = False) -> str:
        """Serialize to the exact bytes written to stdout (LF-terminated)."""
        data = self.to_dict()
        # ``default=str`` is the last line of defence: ``_sanitize`` should
        # have handled everything, and if it ever misses a type the caller
        # still gets parseable JSON instead of a traceback and empty stdout.
        if pretty:
            text = json.dumps(
                data, indent=2, ensure_ascii=False, allow_nan=False, default=str
            )
        else:
            text = json.dumps(
                data,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
                default=str,
            )
        return text + "\n"


def error_envelope(
    command: str,
    *,
    code: str,
    message: str,
    hint: str,
    exit_code: Exit,
    details: dict[str, Any] | None = None,
    retryable: bool = False,
    retry_after_s: float | None = None,
    caused_by: str | None = None,
    partial_result: dict[str, Any] | None = None,
    **kw: Any,
) -> Envelope:
    env = Envelope(command=command, status=Status.ERROR, exit_code=exit_code, **kw)
    env.error = {
        "code": code,
        "message": message,
        "hint": hint,
        "retryable": retryable,
        "retry_after_s": retry_after_s,
        "details": details or {},
        "caused_by": caused_by,
        "docs_url": (
            "https://github.com/ytworks/spolia/blob/main/docs/errors.md#" + code.lower()
        ),
    }
    env.partial_result = partial_result
    return env


OutputMode = Literal["auto", "json", "text"]
