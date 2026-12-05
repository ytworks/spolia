"""Root CLI app.

Rich formatting is disabled on purpose: boxes and ANSI in ``--help`` are
hostile to an agent reading it, and ``NO_COLOR`` is honoured.
"""

from __future__ import annotations

import os
import sys

import click
import typer

from spolia import __version__
from spolia.cli import options as O
from spolia.cli.common import Ctx, run_command
from spolia.core.envelope import Envelope, Status
from spolia.core.errors import IncompleteCommand
from spolia.core.exitcodes import Exit

if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
    os.environ.setdefault("NO_COLOR", "1")
    os.environ.setdefault("TERM", "dumb")


class _GroupRequiringVerb(typer.core.TyperGroup):
    """Emit a repairable JSON error instead of dumping help.

    ``spolia dock`` (or ``spolia dock --json``) with no verb is a mistake an
    agent can fix from ``details.available_verbs``; Click's default "Missing
    command" usage error is a dead end. Hooking ``invoke`` rather than
    ``parse_args`` catches the case where flags are present but no verb is.
    """

    def _fail_incomplete(self, ctx: click.Context) -> None:
        from spolia.cli.common import _emit_error

        path = " ".join(ctx.command_path.split()[1:])
        _emit_error(
            None,
            path or "spolia",
            IncompleteCommand(
                f"`spolia {path}` needs a verb.".strip().replace("`spolia `", "`spolia`"),
                details={
                    "group": path or None,
                    "available_verbs": sorted(self.commands),
                },
            ),
        )

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if not args and not ctx.resilient_parsing:
            self._fail_incomplete(ctx)
        return super().parse_args(ctx, args)

    def invoke(self, ctx: click.Context) -> object:
        remaining = list(getattr(ctx, "protected_args", None) or []) + list(ctx.args)
        if not remaining and not ctx.resilient_parsing:
            self._fail_incomplete(ctx)
        return super().invoke(ctx)


def _app(**kw: object) -> typer.Typer:
    return typer.Typer(
        add_completion=False,
        no_args_is_help=False,
        rich_markup_mode=None,
        pretty_exceptions_enable=False,
        context_settings={"help_option_names": ["--help"]},
        **kw,  # type: ignore[arg-type]
    )


app = _app(
    cls=_GroupRequiringVerb,
    help=(
        "Find a set of 3-5 Enamine fragments that cover a binding pocket, using "
        "AutoDock Vina for docking and a combinatorial solver for set selection.\n"
        "\n"
        "Primary caller is a program: stdout is always exactly one JSON object, "
        "human progress goes to stderr. Start with `spolia status --json`, then "
        "run the command in result.next_commands[0]."
    ),
)


@app.callback(invoke_without_command=True)
def root(ctx: typer.Context) -> None:
    """Universal options are injected into this and every subcommand."""
    if ctx.invoked_subcommand is None:
        from spolia.cli.common import _emit_error

        group = click.get_current_context().command
        _emit_error(
            None,
            "spolia",
            IncompleteCommand(
                "spolia needs a command.",
                details={
                    "available_verbs": sorted(getattr(group, "commands", {})),
                    "suggested": "spolia status --json",
                },
            ),
        )


def _version_body(ctx: Ctx) -> Envelope:
    from spolia.core.hashing import CACHE_KEY_ALGO_VERSION
    from spolia.core.paths import WORKDIR_FORMAT_VERSION
    from spolia.core.provenance import tool_versions

    env = ctx.envelope(status=Status.OK, exit_code=Exit.OK)
    env.result = {
        "spolia": __version__,
        "schema_version": ctx.schema_version,
        "cache_key_algo_version": CACHE_KEY_ALGO_VERSION,
        "workdir_format_version": WORKDIR_FORMAT_VERSION,
        "python": sys.version.split()[0],
        "dependencies": tool_versions(include_optional=True),
    }
    return env


@app.command("version")
def version_cmd() -> None:
    """Print spolia, contract and dependency versions."""
    run_command(click.get_current_context(), "version", _version_body)


@app.command("status")
def status_cmd() -> None:
    """Report project state and the next valid command (read-only)."""
    from spolia.cli import status_cmd as impl

    run_command(click.get_current_context(), "status", impl.body)


@app.command("doctor")
def doctor_cmd() -> None:
    """Check the environment: vina, chemistry deps, cores, disk, SQLite WAL."""
    from spolia.cli import doctor_cmd as impl

    run_command(click.get_current_context(), "doctor", impl.body)


@app.command("schema")
def schema_cmd(
    command: str = typer.Option(
        None, "--command", help="Restrict the dump to one command, e.g. 'dock run'."
    ),
    format_: str = typer.Option(
        "json",
        "--format",
        help="json|markdown",
        click_type=click.Choice(["json", "markdown"]),
    ),
) -> None:
    """Dump the machine-readable capability description of this CLI."""
    from spolia.cli.schema_cmd import _body

    run_command(
        click.get_current_context(),
        "schema",
        lambda ctx: _body(ctx, command, format_),
    )


config_app = _app(
    help="Create, inspect and validate the project config.", cls=_GroupRequiringVerb
)
app.add_typer(config_app, name="config")


@config_app.command("init")
def config_init(
    library_sdf: str = typer.Option(
        None, "--library-sdf", help="Path to a human-supplied Enamine fragment SD file."
    ),
    receptor_pdb: str = typer.Option(
        None, "--receptor-pdb", help="Path to the receptor PDB."
    ),
    center_x: float = typer.Option(
        None, "--center-x", help="Box center X (ask the human; never inferred)."
    ),
    center_y: float = typer.Option(None, "--center-y", help="Box center Y."),
    center_z: float = typer.Option(None, "--center-z", help="Box center Z."),
    size_x: float = typer.Option(None, "--size-x", help="Box size X in Angstrom."),
    size_y: float = typer.Option(None, "--size-y", help="Box size Y in Angstrom."),
    size_z: float = typer.Option(None, "--size-z", help="Box size Z in Angstrom."),
    set_size: int = typer.Option(None, "--set-size", help="Fragments per set (3-5)."),
) -> None:
    """Write spolia.toml from flags."""
    from spolia.cli.config_cmd import init_body

    run_command(
        click.get_current_context(),
        "config init",
        lambda ctx: init_body(
            ctx,
            library_sdf=library_sdf,
            receptor_pdb=receptor_pdb,
            center=(center_x, center_y, center_z),
            size=(size_x, size_y, size_z),
            set_size=set_size,
        ),
    )


@config_app.command("show")
def config_show() -> None:
    """Print the fully resolved config with per-key provenance."""
    from spolia.cli.config_cmd import show_body

    run_command(click.get_current_context(), "config show", show_body)


@config_app.command("validate")
def config_validate() -> None:
    """Validate the config without side effects."""
    from spolia.cli.config_cmd import validate_body

    run_command(click.get_current_context(), "config validate", validate_body)


def build_cli() -> click.Command:
    """Build the Click tree and inject universal options everywhere.

    Exposed so ``spolia schema`` and the tests can introspect the exact tree
    the CLI runs, rather than a reconstruction of it.
    """

    command = typer.main.get_command(app)
    return O.inject(command)


def main() -> None:
    """Entry point.

    ``standalone_mode=False`` so Click's own usage errors (unknown flag, bad
    value) become JSON envelopes carrying a repair hint, instead of a stderr
    message an agent cannot act on. Every path out of here exits with the same
    code the envelope reports.
    """
    try:
        code = _dispatch()
    except click.exceptions.Exit as exc:
        raise SystemExit(exc.exit_code) from None
    except SystemExit:
        raise
    raise SystemExit(code)


def _dispatch() -> int:
    """Run the CLI and return the exit code.

    With ``standalone_mode=False`` Click *returns* the code carried by a
    ``click.exceptions.Exit`` rather than raising it, so the return value must
    be propagated -- dropping it reports success on failure, which is the worst
    possible outcome for a caller that branches on the exit status.
    """
    import difflib

    from spolia.cli.common import _emit_error
    from spolia.core.errors import InvalidArgument, UnknownOption

    cli = build_cli()
    argv = sys.argv[1:]
    try:
        returned = cli.main(args=argv, standalone_mode=False)
        return returned if isinstance(returned, int) else 0
    except click.NoSuchOption as exc:
        path, options = _usage_context(cli, argv)
        where = (
            f"`spolia {path}`".replace("`spolia `", "`spolia`") if path else "`spolia`"
        )
        _emit_error(
            None,
            path or "spolia",
            UnknownOption(
                f"Unknown option {exc.option_name!r} for {where}.",
                details={
                    "option": exc.option_name,
                    # Deliberately strict: a weak guess is worse than none,
                    # because available_options already tells the whole truth.
                    "did_you_mean": difflib.get_close_matches(
                        exc.option_name, options, n=3, cutoff=0.7
                    ),
                    "available_options": options,
                },
            ),
        )
    except click.UsageError as exc:
        path, options = _usage_context(cli, argv)
        _emit_error(
            None,
            path or "spolia",
            InvalidArgument(
                exc.format_message(),
                details={
                    "available_options": options,
                    "param": getattr(getattr(exc, "param", None), "name", None),
                },
            ),
        )
    except click.ClickException as exc:
        _emit_error(None, "spolia", InvalidArgument(exc.format_message()))


def _usage_context(cli: click.Command, argv: list[str]) -> tuple[str, list[str]]:
    """Best-effort resolution of which subcommand the user was aiming at."""
    words = [a for a in argv if not a.startswith("-")]
    node: click.Command = cli
    path: list[str] = []
    for word in words:
        if not isinstance(node, click.Group):
            break
        sub = node.commands.get(word)
        if sub is None:
            break
        node, _ = sub, path.append(word)
    options: list[str] = []
    for param in node.params:
        options.extend(getattr(param, "opts", []) or [])
    return " ".join(path), sorted(set(options))


if __name__ == "__main__":  # pragma: no cover
    main()
