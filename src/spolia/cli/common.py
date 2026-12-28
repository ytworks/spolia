"""Shared CLI plumbing: universal options, output routing, the error boundary.

Design notes that matter for agent callers:

* stdout carries exactly one JSON object; everything human goes to stderr.
* ``--json`` is implied whenever stdout is not a TTY, so an agent never has to
  remember the flag.
* Universal options are accepted on the root *and* on every subcommand, which
  avoids the Typer trap where ``spolia dock run --json`` fails because
  ``--json`` was only declared on the root callback.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

import click
import typer

from spolia import __version__
from spolia.config.loader import (
    env_overrides,
    find_config_file,
    read_config_file,
    read_config_stdin,
    resolve,
)
from spolia.config.models import SpoliaConfig
from spolia.core.envelope import (
    SUPPORTED_SCHEMA_VERSIONS,
    Envelope,
    Status,
    error_envelope,
    utcnow_iso,
)
from spolia.core.errors import SchemaVersionUnsupported, SpoliaError
from spolia.core.exitcodes import Exit
from spolia.core.hashing import digest
from spolia.core.paths import WORKDIR_FORMAT_VERSION, Workdir
from spolia.core.runid import new_run_id


@dataclass
class Ctx:
    """Resolved invocation context, attached to the Click context object."""

    command: str = ""
    workdir: Workdir = field(default_factory=lambda: Workdir.resolve("."))
    config_path: Path | None = None
    config: SpoliaConfig = field(default_factory=SpoliaConfig)
    provenance: dict[str, str] = field(default_factory=dict)
    output: str = "auto"
    pretty: bool = False
    quiet: int = 0
    verbose: int = 0
    force: bool = False
    yes: bool = False
    dry_run: bool = False
    ignore_failures: bool = False
    run_id: str = field(default_factory=new_run_id)
    argv_digest: str = ""
    schema_version: str = "1"
    #: ``--timeout`` as given; 0 means unlimited.
    timeout: float | None = None
    log_format: str = "text"
    #: ``time.monotonic()`` value past which the command must stop. Derived
    #: from ``--timeout`` when the context is built.
    deadline: float | None = None

    def time_left(self) -> float | None:
        """Seconds remaining, or None when no --timeout was given."""
        if self.deadline is None:
            return None
        import time

        return self.deadline - time.monotonic()

    def check_deadline(self, *, done: int = 0, total: int = 0) -> None:
        """Stop at the --timeout the caller gave.

        Called between units of work, never inside one: everything finished so
        far is already checkpointed, so a timeout is resumable rather than
        destructive. ``--timeout`` used to be parsed and then ignored, which
        left an agent with a tool timeout no way to bound a long run.
        """
        left = self.time_left()
        if left is None or left > 0:
            return
        from spolia.core.errors import CommandTimeout

        raise CommandTimeout(
            f"The --timeout of {self.timeout}s was exceeded.",
            details={
                "timeout_s": self.timeout,
                "command": self.command,
                "done": done,
                "total": total,
            },
        )

    @property
    def emit_json(self) -> bool:
        if self.output == "json":
            return True
        if self.output == "text":
            return False
        return not sys.stdout.isatty()

    def envelope(self, **kw: Any) -> Envelope:
        return Envelope(
            command=self.command,
            run_id=self.run_id,
            workdir=str(self.workdir.root),
            spolia_version=__version__,
            argv_digest=self.argv_digest,
            schema_version=self.schema_version,
            **kw,
        )

    def log(self, message: str, level: int = 0, **fields: Any) -> None:
        """Write a progress line to stderr. Never to stdout.

        With ``--log-format json`` each line is one JSON object, so a caller
        polling a long run can parse progress instead of scraping prose. No
        carriage returns or ANSI either way: a `\r`-animated bar in a captured
        log is noise the reader pays for.
        """
        if self.quiet > 1 or level > self.verbose:
            return
        if self.log_format == "json":
            payload = {
                "ts": utcnow_iso(),
                "lvl": "debug" if level else "info",
                "ev": fields.pop("ev", "progress"),
                "command": self.command,
                "run_id": self.run_id,
                "message": message,
                **fields,
            }
            print(json.dumps(payload, separators=(",", ":")), file=sys.stderr, flush=True)
            return
        print(message, file=sys.stderr, flush=True)


def _flag_tree(click_ctx: click.Context, mapping: dict[str, str]) -> dict[str, Any]:
    """Collect only *explicitly provided* flags into a nested config tree.

    Uses ``ParameterSource.COMMANDLINE`` rather than comparing against defaults;
    value comparison is how a config silently loses to a matching default.
    """
    tree: dict[str, Any] = {}
    for param, dotted in mapping.items():
        source = click_ctx.get_parameter_source(param)
        if source is not click.core.ParameterSource.COMMANDLINE:
            continue
        value = click_ctx.params.get(param)
        if value is None:
            continue
        if isinstance(value, tuple):
            value = list(value)
        node = tree
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return tree


def build_ctx(
    click_ctx: click.Context,
    *,
    command: str,
    flag_map: dict[str, str] | None = None,
) -> Ctx:
    """Resolve workdir, config and universal options for one invocation."""
    from spolia.cli import options as O

    uni = O.read(click_ctx)

    def pick(name: str, default: Any) -> Any:
        value = uni.get(name, default)
        return default if value is None and default is not None else value

    output = pick("output", "auto")
    if uni.get("json_"):
        output = "json"
    elif uni.get("text"):
        output = "text"

    schema_version = str(pick("schema_version", "1"))
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise SchemaVersionUnsupported(
            f"Unsupported --schema-version {schema_version!r}.",
            details={
                "requested": schema_version,
                "supported": list(SUPPORTED_SCHEMA_VERSIONS),
            },
        )

    workdir_arg = uni.get("workdir") or os.environ.get("SPOLIA_WORKDIR") or "."
    wd = Workdir.resolve(workdir_arg)

    config_arg = uni.get("config")
    if config_arg == "-":
        file_tree, config_path = read_config_stdin(), None
        label = "config:<stdin>"
    else:
        config_path = find_config_file(wd.root, config_arg)
        file_tree = read_config_file(config_path) if config_path else {}
        label = f"config:{config_path}" if config_path else "config"

    # Only explicitly provided flags become overrides.
    flags = _flag_tree(click_ctx, flag_map or {})
    for name, dotted in O.CONFIG_FLAG_MAP.items():
        if O.was_explicit(click_ctx, name) and uni.get(name) is not None:
            node = flags
            parts = dotted.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = uni[name]

    cfg, prov = resolve(
        file_tree=file_tree,
        env_tree=env_overrides(),
        flag_tree=flags,
        file_label=label,
    )

    return Ctx(
        command=command,
        workdir=wd,
        config_path=config_path,
        config=cfg,
        provenance=prov,
        output=output,
        pretty=bool(uni.get("pretty", False)),
        quiet=int(uni.get("quiet") or 0),
        verbose=int(uni.get("verbose") or 0),
        force=bool(uni.get("force", False)),
        yes=bool(uni.get("yes", False)),
        dry_run=bool(uni.get("dry_run", False)),
        ignore_failures=bool(uni.get("ignore_failures", False)),
        argv_digest=digest(sys.argv[1:]),
        schema_version=schema_version,
        timeout=uni.get("timeout"),
        # 0 means unlimited here as everywhere else in the CLI, so it must
        # not become a deadline that has already passed.
        deadline=(
            time.monotonic() + float(uni["timeout"])
            if uni.get("timeout") not in (None, 0, 0.0)
            else None
        ),
        # JSON progress when asked, and by default whenever stdout is JSON:
        # an agent capturing stderr wants structured lines, not a prose log.
        log_format=uni.get("log_format") or ("json" if output == "json" else "text"),
    )


def route_warnings_to_log(ctx: Ctx) -> None:
    """Make Python warnings respect the stderr contract.

    AGENTS.md promises that with ``--log-format json`` every stderr line is one
    JSON object. A dependency (or our own code) emitting a ``DeprecationWarning``
    through the default handler breaks that promise mid-run, and a caller
    parsing stderr as JSONL chokes on it. So warnings are reformatted as log
    records rather than suppressed -- the caller still sees them, in a shape it
    can read.
    """
    if ctx.log_format != "json":
        return

    def _show(message, category, filename, lineno, file=None, line=None):
        ctx.log(
            str(message),
            ev="warning",
            category=getattr(category, "__name__", str(category)),
            where=f"{filename}:{lineno}",
        )

    warnings.showwarning = _show


def emit(ctx: Ctx, env: Envelope) -> None:
    """Write the envelope to stdout and exit with its code."""
    if ctx.config.project.ignore_tool_versions:
        # Promised as "permanent" in the flag's own help, so it belongs on
        # every envelope rather than only on the run that set it: a cache keyed
        # without tool versions stays that way, and a later reader needs to
        # know the reproducibility guarantee has been weakened.
        env.warn(
            "TOOL_VERSION_MISMATCH",
            "Cache keys exclude the rdkit/meeko/gemmi/vina/optuna versions, so results may "
            "mix work produced by different dependency versions.",
            (
                "This is the documented trade-off of --ignore-tool-versions: "
                "it preserves an expensive docking cache across an upgrade at "
                "the cost of the 'same versions, same result' guarantee. Drop "
                "the flag and re-run the affected stages to restore it."
            ),
        )
    env.finish()
    code = int(env.exit_code)
    if ctx.ignore_failures and code == int(Exit.PARTIAL):
        code = int(Exit.OK)
        env.exit_code = Exit.OK
        env.warn(
            "FAILURES_IGNORED",
            "Item failures were present but --ignore-failures mapped exit 10 to 0.",
            "Inspect them with: spolia dock ls --status failed --json",
        )
    if ctx.emit_json:
        sys.stdout.write(env.render(pretty=ctx.pretty))
    else:
        _render_text(ctx, env)
    sys.stdout.flush()
    raise typer.Exit(code)


def _render_text(ctx: Ctx, env: Envelope) -> None:
    """Minimal human rendering. Agents should never parse this."""
    d = env.to_dict()
    if d.get("error"):
        e = d["error"]
        print(f"error [{e['code']}]: {e['message']}")
        print(f"hint: {e['hint']}")
    else:
        print(f"{d['command']}: {d['status']} ({d['duration_s']}s)")
        for k, v in (d.get("result") or {}).items():
            if not isinstance(v, (dict, list)):
                print(f"  {k}: {v}")
    for w in d.get("warnings", []):
        print(f"warning [{w['code']}] x{w['count']}: {w['message']}")
    for n in d.get("next", []):
        print(f"next: {n['command']}   # {n['why']}")


def run_command(
    click_ctx: click.Context,
    command: str,
    body: Callable[[Ctx], Envelope],
    *,
    flag_map: dict[str, str] | None = None,
) -> None:
    """The single exception -> envelope -> exit-code boundary.

    Every agent-facing guarantee funnels through here: one JSON object on
    stdout, the envelope's ``exit_code`` equal to the process status, and no
    traceback ever reaching stdout.
    """
    ctx: Ctx | None = None
    try:
        ctx = build_ctx(click_ctx, command=command, flag_map=flag_map)
        route_warnings_to_log(ctx)
        env = body(ctx)
        emit(ctx, env)
    except typer.Exit:
        raise
    except SpoliaError as exc:
        _emit_error(ctx, command, exc)
    except KeyboardInterrupt:
        from spolia.core.errors import Cancelled

        _emit_error(ctx, command, Cancelled("Interrupted."))
    except Exception as exc:
        details: dict[str, Any] = {"exception": type(exc).__name__}
        if ctx is not None and ctx.verbose:
            details["traceback"] = traceback.format_exc()
        env = error_envelope(
            command,
            code="INTERNAL",
            message=f"Unhandled internal error: {exc}",
            hint=(
                "This is a bug in spolia. Re-run with --verbose to capture a "
                "traceback and report it; do not retry blindly."
            ),
            exit_code=Exit.INTERNAL,
            details=details,
            run_id=ctx.run_id if ctx else "",
            workdir=str(ctx.workdir.root) if ctx else "",
            spolia_version=__version__,
        )
        _write_and_exit(ctx, env)


def _emit_error(ctx: Ctx | None, command: str, exc: SpoliaError) -> NoReturn:
    env = error_envelope(
        command,
        code=exc.code,
        message=exc.message,
        hint=exc.hint,
        exit_code=exc.exit_code,
        details=exc.details,
        retryable=exc.retryable,
        retry_after_s=exc.retry_after_s,
        caused_by=exc.caused_by,
        run_id=ctx.run_id if ctx else "",
        workdir=str(ctx.workdir.root) if ctx else "",
        spolia_version=__version__,
    )
    env.suggest("spolia status --json", "Confirm which stages are complete.")
    _write_and_exit(ctx, env)


def _write_and_exit(ctx: Ctx | None, env: Envelope) -> NoReturn:
    if ctx is not None:
        emit(ctx, env)
    # Failed before the context existed: default to JSON, which is the safe
    # choice for a non-interactive caller.
    sys.stdout.write(env.render())
    sys.stdout.flush()
    raise typer.Exit(int(env.exit_code))


def check_workdir_version(ctx: Ctx) -> None:
    from spolia.core.errors import WorkdirVersionMismatch

    found = ctx.workdir.read_format_version()
    if found is not None and found != WORKDIR_FORMAT_VERSION:
        raise WorkdirVersionMismatch(
            f"Workdir format version {found!r} != expected {WORKDIR_FORMAT_VERSION!r}.",
            details={"found": found, "expected": WORKDIR_FORMAT_VERSION},
        )


def set_status_from_counts(env: Envelope, *, max_failure_rate: float) -> Envelope:
    """Classify an item-wise command as ok / noop / partial."""
    c = env.counts
    if c is None:
        return env
    if c.total and c.cached == c.total and c.done == 0 and c.failed == 0:
        env.status = Status.NOOP
    elif c.failed:
        attempted = c.done + c.failed
        rate = c.failed / attempted if attempted else 0.0
        if rate > max_failure_rate:
            env.status = Status.PARTIAL
            env.exit_code = Exit.PARTIAL
        else:
            env.status = Status.OK
    return env
