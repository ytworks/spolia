"""``spolia config`` -- init, show (with provenance), validate."""

from __future__ import annotations

from spolia.cli.common import Ctx
from spolia.core.envelope import Envelope, Status
from spolia.core.errors import DestructiveConfirmationRequired


def _toml_str(key: str, value: str | None, comment: str) -> str:
    """Emit ``key = "value"`` or a commented placeholder.

    TOML has no null literal, so an unset value must be a comment -- writing
    ``pdb = null`` produces a config that will not parse on the next read.
    """
    if value is None:
        return f'# {key} = ""   # {comment}'
    return f'{key} = "{value}"'


def _toml_triple(key: str, values: tuple[float | None, ...], comment: str) -> str:
    if any(v is None for v in values):
        return f"# {key} = {{ x = 0.0, y = 0.0, z = 0.0 }}   # {comment}"
    x, y, z = values
    return f"{key} = {{ x = {x}, y = {y}, z = {z} }}"


def _render_config(
    *,
    name: str,
    library_sdf: str | None,
    receptor_pdb: str | None,
    center: tuple[float | None, float | None, float | None],
    size: tuple[float | None, float | None, float | None],
    set_size: int,
) -> str:
    library_line = (
        f'input = ["{library_sdf}"]'
        if library_sdf
        else '# input = ["/path/to/enamine_fragments.sdf"]   # ask the human'
    )
    return f"""\
# spolia project configuration.
# Precedence, highest first: CLI flag > SPOLIA_* env var > this file > default.
# `spolia config show --json` reports where every value came from.
schema_version = "1"

[project]
name = "{name}"
seed = 42
jobs = 0          # 0 = auto (cgroup-aware)

[library.import]
# Enamine fragment SD files are never fetched automatically: an unattended
# download yields an HTML login page saved as .sdf. Ask a human for the path.
{library_line}
name = "default"
rule_of_three = true
mw_max = 300.0

[library.prepare]
forcefield = "mmff94s"

[receptor]
{_toml_str("pdb", receptor_pdb, "path to the receptor PDB")}
chain = []
keep_waters = false

[receptor.box]
# Supplied by a human. spolia has no pocket detection and never guesses a box.
{_toml_triple("center", center, "box center, ask the human")}
{_toml_triple("size", size, "box size in Angstrom, ask the human")}

[dock]
engine = "bindings"       # long-lived workers; per-ligand content-derived seeds
exhaustiveness = 16       # measured: 32 buys ~0.001 kcal/mol for 3.9x cost
num_modes = 20            # not Vina's default 9: keeps alternative-site poses
energy_range = 5.0        # not Vina's default 3.0
score_fn = "vina"         # or "vinardo" / "consensus"

[select]
set_size = {set_size}
mode = "link"             # or "merge"
sampler = "auto"          # exhaustive when the space fits, else TPE
per_subpocket = 16        # lower to reduce the search space
min_blocked_rays = 20     # out of 26 directions, lower for shallower cavities
max_pockets = 8           # upper bound for receptor-derived regions
top_k = 30                # never a single winning set

[select.score]
le_blend = 0.5            # 0 = raw affinity, 1 = pure ligand efficiency
voxel_coverage_weight = 0.0   # reported, not optimized -- see docs

[select.constraints]
clash_cutoff = 3.0
max_clashes = 2

[report]
format = ["json", "md"]
top_k = 10
"""


def init_body(
    ctx: Ctx,
    *,
    library_sdf: str | None,
    receptor_pdb: str | None,
    center: tuple[float | None, float | None, float | None],
    size: tuple[float | None, float | None, float | None],
    set_size: int | None,
) -> Envelope:
    env = ctx.envelope()
    target = ctx.workdir.config_file
    if target.exists() and not (ctx.force or ctx.yes):
        raise DestructiveConfirmationRequired(
            f"{target} already exists.",
            details={"path": str(target), "invalidated_count": 1},
            hint=(
                "Refusing to overwrite an existing config. Inspect it with "
                "`spolia config show --json`, or pass --force to replace it."
            ),
        )
    text = _render_config(
        name=ctx.config.project.name,
        library_sdf=library_sdf,
        receptor_pdb=receptor_pdb,
        center=center,
        size=size,
        set_size=set_size if set_size is not None else ctx.config.select.set_size,
    )

    missing: list[str] = []
    if not library_sdf:
        missing.append("library.import.input")
    if not receptor_pdb:
        missing.append("receptor.pdb")
    if any(v is None for v in (*center, *size)):
        missing.append("receptor.box")

    if ctx.dry_run:
        env.result = {
            "dry_run": True,
            "would_write": str(target),
            "missing_required": missing,
            "preview": text,
        }
        return env

    ctx.workdir.ensure()
    target.write_text(text)
    env.result = {"written": str(target), "missing_required": missing}
    env.add_artifact("config", str(target), bytes=len(text.encode()))
    if missing:
        env.warn(
            "CONFIG_INCOMPLETE",
            f"The config needs values a human must supply: {', '.join(missing)}.",
            (
                "Ask the human for the Enamine SD file path and the docking box "
                "(center x/y/z and size x/y/z), then edit spolia.toml or pass "
                "them as flags. Never infer the box from the PDB."
            ),
            count=len(missing),
        )
    env.suggest("spolia status --json", "See which stage can run next.")
    return env


def show_body(ctx: Ctx) -> Envelope:
    env = ctx.envelope()
    env.result = {
        "config_found": str(ctx.config_path) if ctx.config_path else None,
        "config": ctx.config.model_dump(),
        "provenance": ctx.provenance,
    }
    return env


def validate_body(ctx: Ctx) -> Envelope:
    # Reaching here means the models already validated during context build.
    env = ctx.envelope(status=Status.OK)
    env.result = {
        "valid": True,
        "config_found": str(ctx.config_path) if ctx.config_path else None,
        "schema_version": ctx.config.schema_version,
        "box_complete": ctx.config.receptor.box.is_complete,
        "missing_box_axes": ctx.config.receptor.box.missing,
    }
    if not ctx.config.receptor.box.is_complete:
        env.warn(
            "BOX_INCOMPLETE",
            "The docking box is not fully specified.",
            (
                "Ask the human for center x/y/z and size x/y/z. spolia will not "
                "infer them."
            ),
        )
    return env
