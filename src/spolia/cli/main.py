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

_SELECT_KEY_HELP = (
    "Use the 16-digit lowercase hex selection ID or its full blake2b: key "
    "(32 lowercase hex digits). Older selections support the short ID only."
)

#: Pipeline stages, in dependency order. Mirrors spolia.cli.run_cmd.STAGES,
#: declared here so the CLI surface does not import the stage bodies at
#: startup.
_STAGES = (
    "library-import",
    "library-prepare",
    "receptor-prepare",
    "dock",
    "select",
    "report",
)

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

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        """Catch "no verb given" here rather than by inspecting the context.

        The obvious hook is ``invoke``, but deciding emptiness there means
        reading ``ctx.protected_args``, which is deprecated in Click 8 and gone
        in Click 9 -- and which emitted a ``DeprecationWarning`` onto stderr,
        breaking the JSONL progress contract this CLI advertises.
        ``resolve_command`` is given the remaining tokens directly, so no
        private or deprecated state is involved.
        """
        if not args and not ctx.resilient_parsing:
            self._fail_incomplete(ctx)
        return super().resolve_command(ctx, args)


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


report_app = _app(
    help="Turn a selection into shareable report artifacts.",
    cls=_GroupRequiringVerb,
)
app.add_typer(report_app, name="report")


@report_app.command("build")
def report_build(
    format_: list[str] = typer.Option(
        None,
        "--format",
        click_type=click.Choice(["json", "md", "csv", "html", "sdf", "pdb-complex"]),
        help="Output format (repeatable). json is the machine artifact.",
    ),
    out: str = typer.Option(
        None, "--out", help="Output directory; defaults to reports/<run_id>."
    ),
    top_k: int = typer.Option(None, "--top-k", help="Sets to include."),
    select_key: str = typer.Option(None, "--select-key", help=_SELECT_KEY_HELP),
    title: str = typer.Option(None, "--title", help="Report title."),
    include_poses: bool = typer.Option(
        None,
        "--include-poses/--no-include-poses",
        help="Write pose geometry for sdf/pdb-complex.",
    ),
    embed_images: bool = typer.Option(
        None,
        "--embed-images/--no-embed-images",
        help="Embed 2D structures in the HTML report.",
    ),
) -> None:
    """Build reports for a named or current selection, warning on fallback to the latest."""
    from spolia.cli.report_cmd import build_body

    def body(ctx: Ctx) -> Envelope:
        return build_body(
            ctx,
            formats=list(format_ or []),
            out_dir=out,
            top_k=top_k,
            select_key=select_key,
            title=title,
            include_poses=ctx.config.report.include_poses,
            embed_images=ctx.config.report.embed_images,
        )

    run_command(
        click.get_current_context(),
        "report build",
        body,
        flag_map={
            "top_k": "report.top_k",
            "title": "report.title",
            "include_poses": "report.include_poses",
            "embed_images": "report.embed_images",
        },
    )


select_app = _app(
    help="Select fragment sets that cover the pocket, using Optuna.",
    cls=_GroupRequiringVerb,
)
app.add_typer(select_app, name="select")


@select_app.command("run")
def select_run(
    set_size: int = typer.Option(
        None, "--set-size", help="Fixed number of fragments per set (2-8)."
    ),
    mode: str = typer.Option(
        None,
        "--mode",
        click_type=click.Choice(["link", "merge"]),
        help="'link' forbids overlap; 'merge' rewards interdigitating shells.",
    ),
    sampler: str = typer.Option(
        None,
        "--sampler",
        click_type=click.Choice(["auto", "bruteforce", "tpe", "random"]),
        help="Optuna sampler. 'auto' uses exhaustive search when the space fits --bruteforce-budget.",
    ),
    bruteforce_budget: int = typer.Option(
        None,
        "--bruteforce-budget",
        help="Space size below which 'auto' searches exhaustively.",
    ),
    trials: int = typer.Option(
        None, "--trials", help="Trial budget for non-exhaustive samplers."
    ),
    n_startup_trials: int = typer.Option(
        None, "--n-startup-trials", help="Initial random trials for the TPE sampler."
    ),
    compare: bool = typer.Option(
        False,
        "--compare",
        help="Compare TPE and random search on this shortlist and report the gap.",
    ),
    per_subpocket: int = typer.Option(
        None,
        "--per-subpocket",
        help="Poses kept per sub-pocket. Lower keeps exhaustive search reachable.",
    ),
    shortlist_size: int = typer.Option(
        None, "--shortlist-size", help="Hard cap on shortlist size."
    ),
    max_poses_per_fragment: int = typer.Option(
        None,
        "--max-poses-per-fragment",
        help="Maximum poses per fragment across the entire shortlist.",
    ),
    top_k: int = typer.Option(
        None, "--top-k", help="Diverse sets to return; never just one."
    ),
    diversity_jaccard: float = typer.Option(
        None,
        "--diversity-jaccard",
        help="Sets sharing more than this fraction of fragments are duplicates.",
    ),
    subpockets: str = typer.Option(
        None,
        "--subpockets",
        click_type=click.Choice(["receptor", "poses", "file"]),
        help="How sub-pockets are defined. 'receptor' avoids the circularity of 'poses'.",
    ),
    subpockets_file: str = typer.Option(
        None, "--subpockets-file", help="JSON spheres for --subpockets file."
    ),
    voxel_spacing: float = typer.Option(
        None, "--voxel-spacing", help="Grid pitch in Angstrom."
    ),
    min_blocked_rays: int = typer.Option(
        None,
        "--min-blocked-rays",
        help="Blocked directions required for cavity voxels (1-26, default 20).",
    ),
    max_pockets: int = typer.Option(
        None, "--max-pockets", help="Maximum receptor-derived sub-pockets (default 8)."
    ),
    le_blend: float = typer.Option(
        None,
        "--le-blend",
        help="0 = raw affinity, 1 = pure ligand efficiency, 0.5 = default blend.",
    ),
    overlap_penalty: float = typer.Option(
        None, "--overlap-penalty", help="Soft clash weight."
    ),
    subpocket_weight: float = typer.Option(
        None, "--subpocket-weight", help="Distinct sub-pocket reward."
    ),
    link_weight: float = typer.Option(
        None, "--link-weight", help="Bridgeability reward."
    ),
    merge_bonus: float = typer.Option(
        None, "--merge-bonus", help="Per-pair merge reward (merge mode)."
    ),
    clash_cutoff: float = typer.Option(
        None,
        "--clash-cutoff",
        help="Interpenetration distance in Angstrom. 3.0, not 4.0 -- see docs.",
    ),
    max_clashes: int = typer.Option(
        None, "--max-clashes", help="Clashes above this are a hard conflict."
    ),
    min_centroid_dist: float = typer.Option(
        None, "--min-centroid-dist", help="Minimum pose centroid separation."
    ),
    max_affinity: float = typer.Option(
        None, "--max-affinity", help="Reject poses weaker than this."
    ),
    min_in_pocket_frac: float = typer.Option(
        None,
        "--min-in-pocket-frac",
        help="Minimum fraction of heavy atoms inside the box.",
    ),
    subpocket_exclusive: bool = typer.Option(
        None,
        "--subpocket-exclusive/--no-subpocket-exclusive",
        help="At most one fragment per sub-pocket.",
    ),
    clash_mode: str = typer.Option(
        None,
        "--clash-mode",
        click_type=click.Choice(["hard", "soft"]),
        help="'soft' lets a penalized overlap through when nothing else is feasible.",
    ),
    linkable: str = typer.Option(
        None,
        "--linkable",
        click_type=click.Choice(["off", "soft", "hard"]),
        help="'hard' can easily return nothing, so the default is 'soft'.",
    ),
    max_linked_hac: int = typer.Option(
        None,
        "--max-linked-hac",
        help="Cap the implied linked size; 0 = off but always reported.",
    ),
) -> None:
    """Find the best k-fragment sets from the cached poses."""
    from spolia.cli.select_cmd import run_body

    run_command(
        click.get_current_context(),
        "select run",
        run_body,
        flag_map={
            "compare": "select.compare",
            "set_size": "select.set_size",
            "mode": "select.mode",
            "sampler": "select.sampler",
            "bruteforce_budget": "select.bruteforce_budget",
            "trials": "select.trials",
            "n_startup_trials": "select.n_startup_trials",
            "per_subpocket": "select.per_subpocket",
            "shortlist_size": "select.shortlist_size",
            "max_poses_per_fragment": "select.max_poses_per_fragment",
            "top_k": "select.top_k",
            "diversity_jaccard": "select.diversity_jaccard",
            "subpockets": "select.subpockets",
            "subpockets_file": "select.subpockets_file",
            "voxel_spacing": "select.voxel_spacing",
            "min_blocked_rays": "select.min_blocked_rays",
            "max_pockets": "select.max_pockets",
            "le_blend": "select.score.le_blend",
            "overlap_penalty": "select.score.overlap_penalty",
            "subpocket_weight": "select.score.subpocket_weight",
            "link_weight": "select.score.link_weight",
            "merge_bonus": "select.score.merge_bonus",
            "clash_cutoff": "select.constraints.clash_cutoff",
            "max_clashes": "select.constraints.max_clashes",
            "min_centroid_dist": "select.constraints.min_centroid_dist",
            "max_affinity": "select.constraints.max_affinity",
            "min_in_pocket_frac": "select.constraints.min_in_pocket_frac",
            "subpocket_exclusive": "select.constraints.subpocket_exclusive",
            "clash_mode": "select.constraints.clash_mode",
            "linkable": "select.constraints.linkable",
            "max_linked_hac": "select.constraints.max_linked_hac",
        },
    )


@select_app.command("ls")
def select_ls(
    limit: int = typer.Option(25, "--limit", help="Selections to list."),
) -> None:
    """List selection runs recorded in this workdir."""
    from spolia.cli.select_cmd import ls_body

    run_command(
        click.get_current_context(), "select ls", lambda ctx: ls_body(ctx, limit=limit)
    )


@select_app.command("show")
def select_show(
    rank: int = typer.Option(1, "--rank", help="Which set to show, 1 = best."),
    select_key: str = typer.Option(None, "--select-key", help=_SELECT_KEY_HELP),
) -> None:
    """Show a set from a named or current selection, warning on fallback to the latest."""
    from spolia.cli.select_cmd import show_body

    run_command(
        click.get_current_context(),
        "select show",
        lambda ctx: show_body(ctx, rank=rank, select_key=select_key),
    )


dock_app = _app(
    help="Dock every prepared fragment once and cache all poses.",
    cls=_GroupRequiringVerb,
)
app.add_typer(dock_app, name="dock")


@dock_app.command("run")
def dock_run(
    receptor: str = typer.Option(
        None,
        "--receptor",
        help="Prepared receptor key or PDB path, when more than one exists.",
    ),
    library: str = typer.Option(None, "--library", help="Library name to dock."),
    engine: str = typer.Option(
        None,
        "--engine",
        click_type=click.Choice(["bindings"]),
        help=(
            "Docking backend. Only the python bindings are implemented; the "
            "per-ligand content-derived seeds the reproducibility design "
            "rests on cannot be expressed through the executable's --batch."
        ),
    ),
    score_fn: str = typer.Option(
        None,
        "--score-fn",
        click_type=click.Choice(["vina", "vinardo", "consensus"]),
        help="Consensus ranks fixed poses by the mean of their Vina and Vinardo quality percentiles.",
    ),
    exhaustiveness: int = typer.Option(
        None,
        "--exhaustiveness",
        help="Vina search effort. See docs/benchmarks.md for why 16.",
    ),
    num_modes: int = typer.Option(
        None,
        "--num-modes",
        help="Poses to retain; 20 keeps alternative-site poses the default 9 discards.",
    ),
    energy_range: float = typer.Option(
        None, "--energy-range", help="Max kcal/mol above the best pose to retain."
    ),
    min_rmsd: float = typer.Option(
        None, "--min-rmsd", help="Minimum RMSD between retained poses."
    ),
    store_poses: str = typer.Option(
        None,
        "--store-poses",
        click_type=click.Choice(["best", "all", "none"]),
        help="How many poses to persist.",
    ),
    retries: int = typer.Option(
        None, "--retries", help="Additional attempts per failed ligand."
    ),
    max_failures: int = typer.Option(
        None,
        "--max-failures",
        help="Exit 10 above this many final failures (0 disables).",
    ),
    compress_poses: bool = typer.Option(
        None,
        "--compress-poses/--no-compress-poses",
        help="Use Zstandard for newly stored pose coordinates.",
    ),
    timeout_per_dock: float = typer.Option(
        None, "--timeout-per-dock", help="Per-ligand wall clock in seconds."
    ),
    max_fragments: int = typer.Option(
        None, "--max-fragments", help="Dock at most N fragments; 0 = all."
    ),
    shard: str = typer.Option(
        None,
        "--shard",
        help="Dock shard I/N only, as a stable hash partition (e.g. 3/10).",
    ),
    resume: bool = typer.Option(
        None,
        "--resume/--no-resume",
        help="Skip fragments already docked with the same key.",
    ),
    checkpoint_every: int = typer.Option(
        None, "--checkpoint-every", help="Progress checkpoint interval in ligands."
    ),
    on_error: str = typer.Option(
        None,
        "--on-error",
        click_type=click.Choice(["skip", "fail"]),
        help="Skip a failing ligand or abort the run.",
    ),
    max_failure_rate: float = typer.Option(
        None, "--max-failure-rate", help="Exit 10 above this failure fraction."
    ),
) -> None:
    """Dock all prepared fragments into the prepared receptor box."""
    from spolia.cli.dock_cmd import run_body

    run_command(
        click.get_current_context(),
        "dock run",
        run_body,
        flag_map={
            "receptor": "dock.receptor",
            "library": "dock.library",
            "engine": "dock.engine",
            "score_fn": "dock.score_fn",
            "exhaustiveness": "dock.exhaustiveness",
            "num_modes": "dock.num_modes",
            "energy_range": "dock.energy_range",
            "min_rmsd": "dock.min_rmsd",
            "store_poses": "dock.store_poses",
            "timeout_per_dock": "dock.timeout_per_dock",
            "retries": "dock.retries",
            "max_failures": "dock.max_failures",
            "compress_poses": "dock.compress_poses",
            "max_fragments": "dock.max_fragments",
            "shard": "dock.shard",
            "resume": "dock.resume",
            "checkpoint_every": "dock.checkpoint_every",
            "on_error": "dock.on_error",
            "max_failure_rate": "dock.max_failure_rate",
        },
    )


@dock_app.command("status")
def dock_status() -> None:
    """Report docking progress, readable while a run is in flight."""
    from spolia.cli.dock_cmd import status_body

    run_command(click.get_current_context(), "dock status", status_body)


@dock_app.command("ls")
def dock_ls(
    status: str = typer.Option(
        None,
        "--status",
        click_type=click.Choice(["ok", "failed"]),
        help="Filter before counting and paging. Failed includes every non-ok outcome.",
    ),
    limit: int = typer.Option(50, "--limit", help="Rows to return."),
    offset: int = typer.Option(0, "--offset", help="Rows to skip."),
    order: str = typer.Option(
        "score",
        "--sort-by",
        click_type=click.Choice(["score", "fragment-id", "modes"]),
        help="Score orders by mode 0 intermolecular score, lowest first.",
    ),
) -> None:
    """List per-fragment results for the current library and docking parameters."""
    from spolia.cli.dock_cmd import ls_body

    run_command(
        click.get_current_context(),
        "dock ls",
        lambda ctx: ls_body(ctx, status=status, limit=limit, offset=offset, order=order),
    )


receptor_app = _app(
    help="Prepare a receptor PDBQT from a PDB and a human-supplied box.",
    cls=_GroupRequiringVerb,
)
app.add_typer(receptor_app, name="receptor")


@receptor_app.command("prepare")
def receptor_prepare(
    pdb: str = typer.Option(None, "--pdb", help="Receptor PDB or mmCIF path."),
    name: str = typer.Option(None, "--name", help="Label for this receptor."),
    center_x: float = typer.Option(
        None, "--center-x", help="Box center X. Ask the human; spolia never infers it."
    ),
    center_y: float = typer.Option(None, "--center-y", help="Box center Y."),
    center_z: float = typer.Option(None, "--center-z", help="Box center Z."),
    size_x: float = typer.Option(None, "--size-x", help="Box size X in Angstrom."),
    size_y: float = typer.Option(None, "--size-y", help="Box size Y in Angstrom."),
    size_z: float = typer.Option(None, "--size-z", help="Box size Z in Angstrom."),
    model: int = typer.Option(None, "--model", help="Receptor model number (1-based)."),
    chain: list[str] = typer.Option(
        None, "--chain", help="Keep only this chain (repeatable)."
    ),
    keep_waters: bool = typer.Option(
        None, "--keep-waters/--no-keep-waters", help="Retain water molecules."
    ),
    keep_hetero: list[str] = typer.Option(
        None,
        "--keep-hetero",
        help="Retain this HETATM residue name, e.g. ZN (repeatable).",
    ),
    altloc: str = typer.Option(
        None,
        "--altloc",
        click_type=click.Choice(["first", "A", "B", "none"]),
        help="Alternate-location policy.",
    ),
    charge_model: str = typer.Option(
        None,
        "--charge-model",
        click_type=click.Choice(["gasteiger", "zero", "read"]),
        help="Receptor partial-charge model.",
    ),
    delete_residues: list[str] = typer.Option(
        None,
        "--delete-residue",
        help="Drop this residue, as CHAIN:RESNUM (repeatable). The only recovery that works for a mid-chain residue.",
    ),
    delete_bad_res: bool = typer.Option(
        None,
        "--delete-bad-res/--no-delete-bad-res",
        help="Drop every residue Meeko cannot template. Cannot help a mid-chain residue; prefer --delete-residue.",
    ),
    delete_bad_res_outside_box: float = typer.Option(
        None,
        "--delete-bad-res-outside-box",
        help="Drop unmatched residues more than this many Angstrom outside the box, still failing on ones near it.",
    ),
    add_templates: list[str] = typer.Option(
        None,
        "--add-templates",
        help="Extra Meeko residue template, as a JSON path or RESNAME:file.sdf (repeatable).",
    ),
) -> None:
    """Convert a receptor PDB plus a box into a docking-ready PDBQT."""
    from spolia.cli.receptor_cmd import prepare_body

    run_command(
        click.get_current_context(),
        "receptor prepare",
        prepare_body,
        flag_map={
            "pdb": "receptor.pdb",
            "name": "receptor.name",
            "center_x": "receptor.box.center_x",
            "center_y": "receptor.box.center_y",
            "center_z": "receptor.box.center_z",
            "size_x": "receptor.box.size_x",
            "size_y": "receptor.box.size_y",
            "size_z": "receptor.box.size_z",
            "model": "receptor.model",
            "chain": "receptor.chain",
            "keep_waters": "receptor.keep_waters",
            "keep_hetero": "receptor.keep_hetero",
            "altloc": "receptor.altloc",
            "charge_model": "receptor.charge_model",
            "delete_residues": "receptor.delete_residues",
            "delete_bad_res": "receptor.delete_bad_res",
            "delete_bad_res_outside_box": "receptor.delete_bad_res_outside_box",
            "add_templates": "receptor.add_templates",
        },
    )


@receptor_app.command("ls")
def receptor_ls() -> None:
    """List receptors prepared in this workdir."""
    from spolia.cli.receptor_cmd import ls_body

    run_command(click.get_current_context(), "receptor ls", ls_body)


library_app = _app(
    help="Import an Enamine SD file and prepare fragments for docking.",
    cls=_GroupRequiringVerb,
)
app.add_typer(library_app, name="library")


@library_app.command("import")
def library_import(
    input_: list[str] = typer.Option(
        None, "--input", "-i", help="Input SD/CSV/SMI file (repeatable)."
    ),
    name: str = typer.Option(None, "--name", help="Library name within the workdir."),
    format_: str = typer.Option(
        None,
        "--format",
        click_type=click.Choice(["auto", "sdf", "sdf-gz", "smiles-csv", "smi"]),
        help="Input format; 'auto' sniffs the extension then the content.",
    ),
    smiles_column: str = typer.Option(
        None, "--smiles-column", help="CSV column holding SMILES."
    ),
    id_column: str = typer.Option(
        None, "--id-column", help="CSV column holding the catalogue id."
    ),
    id_property: str = typer.Option(
        None, "--id-property", help="SDF property holding the catalogue id."
    ),
    max_records: int = typer.Option(
        None, "--max-records", help="Read at most N records; 0 = all."
    ),
    sample: int = typer.Option(
        None, "--sample", help="Randomly keep N after filtering; 0 = all."
    ),
    rule_of_three: bool = typer.Option(
        None, "--rule-of-three/--no-rule-of-three", help="Apply Rule-of-Three limits."
    ),
    desalt: bool = typer.Option(
        None, "--desalt/--no-desalt", help="Strip salts and keep the largest fragment."
    ),
    neutralize: bool = typer.Option(
        None, "--neutralize/--no-neutralize", help="Neutralize formal charges."
    ),
    remove_stereo: bool = typer.Option(
        None, "--remove-stereo/--no-remove-stereo", help="Discard stereochemistry."
    ),
    dedupe_by: str = typer.Option(
        None,
        "--dedupe-by",
        click_type=click.Choice(["inchikey", "inchikey-skeleton", "smiles", "none"]),
        help="Duplicate detection key.",
    ),
    mw_min: float = typer.Option(None, "--mw-min", help="Minimum molecular weight."),
    mw_max: float = typer.Option(None, "--mw-max", help="Maximum molecular weight."),
    logp_max: float = typer.Option(None, "--logp-max", help="Maximum cLogP."),
    hbd_max: int = typer.Option(None, "--hbd-max", help="Maximum H-bond donors."),
    hba_max: int = typer.Option(None, "--hba-max", help="Maximum H-bond acceptors."),
    rotb_max: int = typer.Option(None, "--rotb-max", help="Maximum rotatable bonds."),
    tpsa_max: float = typer.Option(None, "--tpsa-max", help="Maximum TPSA."),
    heavy_atoms_min: int = typer.Option(
        None, "--heavy-atoms-min", help="Minimum heavy atoms."
    ),
    heavy_atoms_max: int = typer.Option(
        None, "--heavy-atoms-max", help="Maximum heavy atoms."
    ),
    max_abs_charge: int = typer.Option(
        None, "--max-abs-charge", help="Maximum |formal charge| after neutralization."
    ),
    pains: bool = typer.Option(
        None, "--pains/--no-pains", help="Reject PAINS substructure matches."
    ),
    keep_rejects: bool = typer.Option(
        None, "--keep-rejects/--no-keep-rejects", help="Write rejects.csv."
    ),
) -> None:
    """Standardize, filter and dedupe an input library into a SMILES manifest."""
    from spolia.cli.library_cmd import import_body

    run_command(
        click.get_current_context(),
        "library import",
        import_body,
        flag_map={
            "input_": "library_import.input",
            "name": "library_import.name",
            "format_": "library_import.format",
            "smiles_column": "library_import.smiles_column",
            "id_column": "library_import.id_column",
            "id_property": "library_import.id_property",
            "max_records": "library_import.max_records",
            "sample": "library_import.sample",
            "rule_of_three": "library_import.rule_of_three",
            "desalt": "library_import.desalt",
            "neutralize": "library_import.neutralize",
            "remove_stereo": "library_import.remove_stereo",
            "dedupe_by": "library_import.dedupe_by",
            "mw_min": "library_import.mw_min",
            "mw_max": "library_import.mw_max",
            "logp_max": "library_import.logp_max",
            "hbd_max": "library_import.hbd_max",
            "hba_max": "library_import.hba_max",
            "rotb_max": "library_import.rotb_max",
            "tpsa_max": "library_import.tpsa_max",
            "heavy_atoms_min": "library_import.heavy_atoms_min",
            "heavy_atoms_max": "library_import.heavy_atoms_max",
            "max_abs_charge": "library_import.max_abs_charge",
            "pains": "library_import.pains",
            "keep_rejects": "library_import.keep_rejects",
        },
    )


@library_app.command("prepare")
def library_prepare(
    library: str = typer.Option(
        None, "--library", "--name", help="Library name within the workdir."
    ),
    etkdg_version: int = typer.Option(
        None,
        "--etkdg-version",
        click_type=click.Choice(["1", "2", "3"]),
        help="ETKDG variant.",
    ),
    embed_max_iters: int = typer.Option(
        None, "--embed-max-iters", help="Max ETKDG iterations."
    ),
    forcefield: str = typer.Option(
        None,
        "--forcefield",
        click_type=click.Choice(["mmff94", "mmff94s", "uff", "none"]),
        help="Minimization force field.",
    ),
    ff_max_iters: int = typer.Option(
        None, "--ff-max-iters", help="Max minimization iterations."
    ),
    add_hydrogens: bool = typer.Option(
        None,
        "--add-hydrogens/--no-add-hydrogens",
        help="Add explicit hydrogens before embedding.",
    ),
    rigid_macrocycles: bool = typer.Option(
        None,
        "--rigid-macrocycles/--no-rigid-macrocycles",
        help="Keep macrocycles rigid (Meeko).",
    ),
    merge_nonpolar_hydrogens: bool = typer.Option(
        None,
        "--merge-nonpolar-hydrogens/--no-merge-nonpolar-hydrogens",
        help="Merge non-polar hydrogens into their parent atom (Meeko).",
    ),
    timeout_per_ligand: float = typer.Option(
        None, "--timeout-per-ligand", help="Per-ligand wall clock in seconds."
    ),
    on_error: str = typer.Option(
        None,
        "--on-error",
        click_type=click.Choice(["skip", "fail"]),
        help="Skip a failing ligand or abort.",
    ),
    max_failure_rate: float = typer.Option(
        None, "--max-failure-rate", help="Exit 10 above this failure fraction."
    ),
) -> None:
    """Generate 3D conformers and PDBQT files for an imported library."""
    from spolia.cli.library_cmd import prepare_body

    run_command(
        click.get_current_context(),
        "library prepare",
        prepare_body,
        flag_map={
            "library": "library_prepare.name",
            "etkdg_version": "library_prepare.etkdg_version",
            "embed_max_iters": "library_prepare.embed_max_iters",
            "forcefield": "library_prepare.forcefield",
            "ff_max_iters": "library_prepare.ff_max_iters",
            "add_hydrogens": "library_prepare.add_hydrogens",
            "rigid_macrocycles": "library_prepare.rigid_macrocycles",
            "merge_nonpolar_hydrogens": "library_prepare.merge_nonpolar_hydrogens",
            "timeout_per_ligand": "library_prepare.timeout_per_ligand",
            "on_error": "library_prepare.on_error",
            "max_failure_rate": "library_prepare.max_failure_rate",
        },
    )


@library_app.command("ls")
def library_ls() -> None:
    """List libraries imported into this workdir."""
    from spolia.cli.library_cmd import ls_body

    run_command(click.get_current_context(), "library ls", ls_body)


@app.command("run")
def run_pipeline(
    from_stage: str = typer.Option(
        "library-import",
        "--from",
        click_type=click.Choice(list(_STAGES)),
        help="First stage to execute.",
    ),
    to_stage: str = typer.Option(
        "report",
        "--to",
        click_type=click.Choice(list(_STAGES)),
        help="Last stage to execute.",
    ),
    skip: list[str] = typer.Option(
        None,
        "--skip",
        click_type=click.Choice(list(_STAGES)),
        help="Skip a stage (repeatable).",
    ),
    force_stage: list[str] = typer.Option(
        None,
        "--force-stage",
        click_type=click.Choice(list(_STAGES)),
        help="Force one stage to ignore its cache. --force is never cascaded.",
    ),
    stop_on: str = typer.Option(
        "error",
        "--stop-on",
        click_type=click.Choice(["error", "never"]),
        help="Stop at the first failing stage, or keep going.",
    ),
) -> None:
    """Run six stages from a config file. Selection builds sub-pockets internally.

    Takes no stage-specific flags: stage parameters live in the config, so
    there is one place to look and nothing can shadow anything else.
    """
    from spolia.cli.run_cmd import run_body

    run_command(
        click.get_current_context(),
        "run",
        lambda ctx: run_body(
            ctx,
            from_stage=from_stage,
            to_stage=to_stage,
            skip=list(skip or []),
            stop_on=stop_on,
            force_stage=list(force_stage or []),
        ),
    )


@app.command("describe")
def describe_cmd(
    object_: str = typer.Option(
        ...,
        "--object",
        click_type=click.Choice(
            ["fragment", "receptor", "dock", "set", "run", "subpockets"]
        ),
        help="What kind of record to expand.",
    ),
    identifier: str = typer.Option(
        ...,
        "--id",
        help="Use the rank for a set. For subpockets, use a selection key or latest by modification time.",
    ),
) -> None:
    """Expand one record fully, so you need not stitch it from several listings."""
    from spolia.cli.describe_cmd import body

    run_command(
        click.get_current_context(),
        "describe",
        lambda ctx: body(ctx, object_=object_, identifier=identifier),
    )


subpockets_app = _app(
    help="Decompose the binding site into sub-pockets.", cls=_GroupRequiringVerb
)
app.add_typer(subpockets_app, name="subpockets")


@subpockets_app.command("build")
def subpockets_build(
    subpockets: str = typer.Option(
        None,
        "--subpockets",
        click_type=click.Choice(["receptor", "poses", "file"]),
        help="Source of sub-pocket definitions.",
    ),
    subpockets_file: str = typer.Option(
        None, "--subpockets-file", help="User-supplied sphere definitions."
    ),
    voxel_spacing: float = typer.Option(
        None, "--voxel-spacing", help="Grid spacing in Angstrom."
    ),
    min_blocked_rays: int = typer.Option(
        None,
        "--min-blocked-rays",
        help="Blocked directions required for cavity voxels (1-26, default 20).",
    ),
    max_pockets: int = typer.Option(
        None, "--max-pockets", help="Maximum receptor-derived sub-pockets (default 8)."
    ),
) -> None:
    """Build and inspect the sub-pocket decomposition on its own."""
    from spolia.cli.subpockets_cmd import body

    run_command(
        click.get_current_context(),
        "subpockets build",
        body,
        flag_map={
            "subpockets": "select.subpockets",
            "subpockets_file": "select.subpockets_file",
            "voxel_spacing": "select.voxel_spacing",
            "min_blocked_rays": "select.min_blocked_rays",
            "max_pockets": "select.max_pockets",
        },
    )


cache_app = _app(
    help="Inspect and reclaim the workdir's caches.", cls=_GroupRequiringVerb
)
app.add_typer(cache_app, name="cache")


@cache_app.command("ls")
def cache_ls() -> None:
    """Show what each cache stage holds, and what is expensive to rebuild."""
    from spolia.cli.cache_cmd import ls_body

    run_command(click.get_current_context(), "cache ls", ls_body)


@cache_app.command("stats")
def cache_stats() -> None:
    """Cache sizes plus database counts and the compute the pose cache represents."""
    from spolia.cli.cache_cmd import stats_body

    run_command(click.get_current_context(), "cache stats", stats_body)


@cache_app.command("gc")
def cache_gc(
    older_than: float = typer.Option(
        30.0, "--older-than-days", help="Collect regenerable artifacts older than this."
    ),
) -> None:
    """Reclaim derived views, reports and logs. Never touches the pose cache."""
    from spolia.cli.cache_cmd import gc_body

    run_command(
        click.get_current_context(),
        "cache gc",
        lambda ctx: gc_body(ctx, older_than_days=older_than),
    )


@cache_app.command("clear")
def cache_clear(
    stage: list[str] = typer.Option(
        None,
        "--stage",
        click_type=click.Choice(
            [
                "library",
                "ligands",
                "receptors",
                "poses",
                "derived",
                "results",
                "reports",
                "logs",
            ]
        ),
        help="Which cache to clear (repeatable). Required: nothing is cleared by default.",
    ),
) -> None:
    """Clear named caches. Expensive stages need --yes; use --dry-run to preview."""
    from spolia.cli.cache_cmd import clear_body

    run_command(
        click.get_current_context(),
        "cache clear",
        lambda ctx: clear_body(ctx, stages=list(stage or [])),
    )


@cache_app.command("migrate")
def cache_migrate() -> None:
    """Bring a workdir written by an older spolia up to the current format."""
    from spolia.cli.cache_cmd import migrate_body

    run_command(click.get_current_context(), "cache migrate", migrate_body)


@dock_app.command("export")
def dock_export(
    fragment_id: list[str] = typer.Option(
        None, "--fragment-id", help="Export this fragment's poses (repeatable)."
    ),
    top_k: int = typer.Option(10, "--top-k", help="Export the best N poses instead."),
    mode_index: int = typer.Option(
        None, "--mode-index", help="Only this pose index, counting from 0."
    ),
    out: str = typer.Option(None, "--out", help="Output SDF path."),
) -> None:
    """Export poses from the configured library and dock settings as a bonded SDF."""
    from spolia.cli.export_cmd import dock_export_body

    run_command(
        click.get_current_context(),
        "dock export",
        lambda ctx: dock_export_body(
            ctx,
            fragment_ids=list(fragment_id or []),
            top_k=top_k,
            mode_index=mode_index,
            out=out,
        ),
    )


@select_app.command("export")
def select_export(
    rank: int = typer.Option(1, "--rank", help="Which set to export, 1 = best."),
    select_key: str = typer.Option(None, "--select-key", help=_SELECT_KEY_HELP),
    format_: str = typer.Option(
        "sdf",
        "--format",
        click_type=click.Choice(["sdf", "pdb-complex", "pymol"]),
        help="sdf for the fragments, pdb-complex with the receptor, pymol for a viewer script.",
    ),
    out: str = typer.Option(None, "--out", help="Output path or directory."),
) -> None:
    """Export a set from a named or current selection, warning on fallback to the latest."""
    from spolia.cli.export_cmd import select_export_body

    run_command(
        click.get_current_context(),
        "select export",
        lambda ctx: select_export_body(
            ctx, rank=rank, select_key=select_key, fmt=format_, out=out
        ),
    )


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
        path, options, _ = _usage_context(cli, argv)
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
        path, options, node = _usage_context(cli, argv)
        message = exc.format_message()
        # Click fails a group with "Missing command." from inside invoke(),
        # before resolve_command is reached, so this is where a group given no
        # verb has to be turned into a repairable answer. Reading
        # ctx.protected_args to detect it earlier is not an option: it is
        # deprecated in Click 8, gone in Click 9, and emitted a warning onto
        # stderr that broke the JSONL progress contract.
        if "Missing command" in message and isinstance(node, click.Group):
            _emit_error(
                None,
                path or "spolia",
                IncompleteCommand(
                    f"`spolia {path}` needs a verb.".strip().replace(
                        "`spolia `", "`spolia`"
                    ),
                    details={
                        "group": path or None,
                        "available_verbs": sorted(node.commands),
                    },
                ),
            )
        _emit_error(
            None,
            path or "spolia",
            InvalidArgument(
                message,
                details={
                    "available_options": options,
                    "param": getattr(getattr(exc, "param", None), "name", None),
                },
            ),
        )
    except click.ClickException as exc:
        _emit_error(None, "spolia", InvalidArgument(exc.format_message()))


def _usage_context(
    cli: click.Command, argv: list[str]
) -> tuple[str, list[str], click.Command]:
    """Resolve which command the caller was aiming at, and its options."""
    words = [a for a in argv if not a.startswith("-")]
    node: click.Command = cli
    path: list[str] = []
    for word in words:
        if not isinstance(node, click.Group):
            break
        sub = node.commands.get(word)
        if sub is None:
            break
        node = sub
        path.append(word)
    options: list[str] = []
    for param in node.params:
        options.extend(getattr(param, "opts", []) or [])
    return " ".join(path), sorted(set(options)), node


if __name__ == "__main__":  # pragma: no cover
    main()
