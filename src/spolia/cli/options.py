"""Universal options.

Declared once as Click parameters and injected into the root *and* every
subcommand, which avoids the Typer trap where ``spolia dock run --json`` fails
because ``--json`` was only declared on the root callback.

They use ``expose_value=False`` so command callbacks keep clean signatures;
values are stashed in ``ctx.meta`` instead. ``ctx.get_parameter_source`` is
still populated, which is what lets us distinguish "flag explicitly given"
from "equals the default".
"""

from __future__ import annotations

from typing import Any

import click

META_KEY = "spolia.universal"

#: Option name -> dotted config path, for options that override config keys.
CONFIG_FLAG_MAP = {
    "jobs": "project.jobs",
    "seed": "project.seed",
    "ignore_tool_versions": "project.ignore_tool_versions",
}


def _store(ctx: click.Context, param: click.Parameter, value: Any) -> Any:
    """Record a universal option into ``ctx.meta`` on the root context."""
    root = ctx.find_root()
    bucket: dict[str, Any] = root.meta.setdefault(META_KEY, {})
    source = ctx.get_parameter_source(param.name or "")
    explicit = source is click.core.ParameterSource.COMMANDLINE
    # A subcommand's explicit flag must win over the root's default, but the
    # root's explicit flag must not be clobbered by a subcommand default.
    name = param.name or ""
    if explicit or name not in bucket:
        bucket[name] = value
    if explicit:
        bucket.setdefault("_explicit", set()).add(name)
    return value


def _opt(*decls: str, **kw: Any) -> click.Option:
    kw.setdefault("expose_value", False)
    kw.setdefault("callback", _store)
    return click.Option(decls, **kw)


def universal_params() -> list[click.Option]:
    """Fresh Option instances (Click parameters are not safely shared)."""
    return [
        _opt(
            "--workdir",
            envvar="SPOLIA_WORKDIR",
            default=None,
            help="Project directory (default: $SPOLIA_WORKDIR, else '.').",
        ),
        _opt(
            "--config",
            envvar="SPOLIA_CONFIG",
            default=None,
            help="Config file (TOML or JSON). '-' reads JSON from stdin.",
        ),
        _opt(
            "--output",
            type=click.Choice(["auto", "json", "text"]),
            default="auto",
            envvar="SPOLIA_OUTPUT",
            show_default=True,
            help="'auto' emits JSON whenever stdout is not a TTY.",
        ),
        _opt(
            "--json",
            "json_",
            is_flag=True,
            default=False,
            help="Force one JSON envelope on stdout.",
        ),
        _opt(
            "--text",
            is_flag=True,
            default=False,
            help="Force human-readable output (never parse this).",
        ),
        _opt(
            "--pretty/--no-pretty",
            "pretty",
            default=False,
            help="Indent the JSON envelope.",
        ),
        _opt(
            "--quiet",
            "-q",
            "quiet",
            count=True,
            help="-q errors only on stderr, -qq silent.",
        ),
        _opt(
            "--verbose",
            "-v",
            "verbose",
            count=True,
            help="-v debug, -vv trace (stderr only).",
        ),
        _opt(
            "--force",
            is_flag=True,
            default=False,
            help="Ignore the cache for this command's stage only.",
        ),
        _opt(
            "--yes",
            is_flag=True,
            default=False,
            help="Confirm a destructive action that would discard cache.",
        ),
        _opt(
            "--dry-run",
            "dry_run",
            is_flag=True,
            default=False,
            help="Validate and plan; write nothing at all.",
        ),
        _opt(
            "--ignore-failures",
            "ignore_failures",
            is_flag=True,
            default=False,
            help="Map exit 10 (PARTIAL) to 0.",
        ),
        _opt(
            "--jobs",
            type=int,
            default=None,
            envvar="SPOLIA_JOBS",
            help="Worker processes; 0 = auto (cgroup-aware).",
        ),
        _opt("--seed", type=int, default=None, help="Base random seed (default 42)."),
        _opt(
            "--timeout",
            type=float,
            default=None,
            help="Whole-command wall clock in seconds; 0 = unlimited.",
        ),
        _opt(
            "--schema-version",
            "schema_version",
            default="1",
            show_default=True,
            help="Pin the stdout envelope contract.",
        ),
        _opt(
            "--log-format",
            "log_format",
            type=click.Choice(["text", "json"]),
            default=None,
            help=(
                "Progress format on stderr. 'json' emits one JSON object per "
                "line, which is what to parse when polling a long run. "
                "Defaults to json whenever stdout is json."
            ),
        ),
        _opt(
            "--ignore-tool-versions",
            "ignore_tool_versions",
            is_flag=True,
            default=False,
            help=(
                "Exclude rdkit/meeko/gemmi/vina/optuna versions from cache keys, so a "
                "dependency upgrade does not orphan an expensive docking "
                "cache. Adds a permanent TOOL_VERSION_MISMATCH warning."
            ),
        ),
    ]


#: Names of every universal option, for schema generation and tests.
UNIVERSAL_NAMES = tuple((p.name or "") for p in universal_params())


def inject(command: click.Command) -> click.Command:
    """Recursively add the universal options to a command tree."""
    existing = {p.name for p in command.params}
    for opt in universal_params():
        if opt.name not in existing:
            command.params.append(opt)
    if isinstance(command, click.Group):
        for sub in command.commands.values():
            inject(sub)
    return command


def read(ctx: click.Context) -> dict[str, Any]:
    """The universal option values recorded for this invocation."""
    return dict(ctx.find_root().meta.get(META_KEY, {}))


def was_explicit(ctx: click.Context, name: str) -> bool:
    bucket = ctx.find_root().meta.get(META_KEY, {})
    return name in bucket.get("_explicit", set())
