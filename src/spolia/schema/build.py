"""Capability dump, generated from the live Click tree and the pydantic models.

Never hand-written, and snapshot-tested so a flag change shows up as a
reviewable diff. Three fields make this *planable* rather than merely
documentary:

``requires``/``provides``
    A dependency DAG the agent can topologically sort.
``affects_cache_key`` (per option)
    Tells the agent which change triggers an expensive re-dock.
``long_running``
    Tells the agent to background the command and poll.
"""

from __future__ import annotations

from typing import Any

import click

from spolia import __version__
from spolia.config.models import SpoliaConfig
from spolia.core.envelope import SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS
from spolia.core.errors import REGISTRY
from spolia.core.exitcodes import EXIT_MEANINGS, Exit

#: Stage graph. ``requires``/``provides`` names are capability tokens, not paths.
STAGES: tuple[dict[str, Any], ...] = (
    {
        "name": "library-import",
        "command": "library import",
        "requires": [],
        "provides": ["library_imported"],
        "idempotent": True,
        "long_running": False,
    },
    {
        "name": "library-prepare",
        "command": "library prepare",
        "requires": ["library_imported"],
        "provides": ["ligands_prepared"],
        "idempotent": True,
        "long_running": True,
    },
    {
        "name": "receptor-prepare",
        "command": "receptor prepare",
        "requires": [],
        "provides": ["receptor_prepared"],
        "idempotent": True,
        "long_running": False,
    },
    {
        "name": "dock",
        "command": "dock run",
        "requires": ["receptor_prepared", "ligands_prepared"],
        "provides": ["poses_cached"],
        "idempotent": True,
        "long_running": True,
    },
    {
        "name": "subpockets",
        "command": "subpockets build",
        "implicit_in": "select",
        "requires": ["receptor_prepared"],
        "provides": ["subpockets_defined"],
        "idempotent": True,
        "long_running": False,
    },
    {
        "name": "select",
        "command": "select run",
        "requires": ["poses_cached", "subpockets_defined"],
        "provides": ["sets_selected"],
        "idempotent": True,
        "long_running": False,
    },
    {
        "name": "report",
        "command": "report build",
        "requires": ["sets_selected"],
        "provides": ["report_built"],
        "idempotent": True,
        "long_running": False,
    },
)

#: Options whose value enters a cache key, by command path prefix.
_CACHE_KEY_OPTIONS: dict[str, frozenset[str]] = {
    "library import": frozenset(
        {
            "input",
            "format",
            "standardize",
            "desalt",
            "neutralize",
            "remove_stereo",
            "dedupe_by",
            "rule_of_three",
            "mw_min",
            "mw_max",
            "logp_max",
            "hbd_max",
            "hba_max",
            "rotb_max",
            "tpsa_max",
            "heavy_atoms_min",
            "heavy_atoms_max",
            "allow_elements",
            "max_abs_charge",
            "pains",
        }
    ),
    "library prepare": frozenset(
        {
            "etkdg_version",
            "embed_max_iters",
            "forcefield",
            "ff_max_iters",
            "add_hydrogens",
            "rigid_macrocycles",
            "merge_nonpolar_hydrogens",
            "seed",
        }
    ),
    "receptor prepare": frozenset(
        {
            "pdb",
            "chain",
            "keep_waters",
            "keep_hetero",
            "altloc",
            "model",
            "charge_model",
            "delete_residues",
            "delete_bad_res",
            "delete_bad_res_outside_box",
            "add_templates",
            "center_x",
            "center_y",
            "center_z",
            "size_x",
            "size_y",
            "size_z",
        }
    ),
    "dock run": frozenset(
        {
            "receptor",
            "library",
            "engine",
            "score_fn",
            "exhaustiveness",
            "num_modes",
            "energy_range",
            "min_rmsd",
            "seed",
        }
    ),
    "subpockets build": frozenset(
        {
            "subpockets",
            "subpockets_file",
            "voxel_spacing",
            "min_blocked_rays",
            "max_pockets",
        }
    ),
    "select run": frozenset(
        {
            "set_size",
            "mode",
            "sampler",
            "compare",
            "n_startup_trials",
            "bruteforce_budget",
            "top_k",
            "diversity_jaccard",
            "max_linked_hac",
            "subpockets_file",
            "trials",
            "shortlist_size",
            "per_subpocket",
            "max_poses_per_fragment",
            "subpockets",
            "voxel_spacing",
            "min_blocked_rays",
            "max_pockets",
            "seed",
            "le_blend",
            "heavy_atom_ref",
            "overlap_penalty",
            "subpocket_weight",
            "link_weight",
            "merge_bonus",
            "voxel_coverage_weight",
            "clash_cutoff",
            "max_clashes",
            "contact_lo",
            "contact_hi",
            "min_centroid_dist",
            "max_affinity",
            "min_in_pocket_frac",
            "subpocket_exclusive",
            "clash_mode",
            "linkable",
        }
    ),
}

_STAGE_BY_COMMAND = {s["command"]: s for s in STAGES}


def _param_type(param: click.Parameter) -> dict[str, Any]:
    t = param.type
    out: dict[str, Any] = {}
    name = getattr(t, "name", "string")
    if isinstance(t, click.Choice):
        out["type"] = "string"
        out["enum"] = list(t.choices)
    elif name in {"integer", "int"}:
        out["type"] = "integer"
    elif name in {"float", "number"}:
        out["type"] = "number"
    elif name == "boolean" or getattr(param, "is_flag", False):
        out["type"] = "boolean"
    else:
        out["type"] = "string"
    for attr, key in (("min", "minimum"), ("max", "maximum")):
        if (v := getattr(t, attr, None)) is not None:
            out[key] = v
    return out


def _option_dict(cmd_path: str, param: click.Parameter) -> dict[str, Any] | None:
    if param.name in {"help"} or isinstance(param, click.Argument):
        return None
    opts = list(getattr(param, "opts", []) or [])
    if not opts:
        return None
    primary = max((o for o in opts if o.startswith("--")), key=len, default=opts[0])
    cache_keys = _CACHE_KEY_OPTIONS.get(cmd_path, frozenset())
    d: dict[str, Any] = {
        "name": primary,
        "aliases": sorted(o for o in opts if o != primary),
        **_param_type(param),
        "default": param.default if not callable(param.default) else None,
        "required": bool(param.required),
        "repeatable": bool(getattr(param, "multiple", False)),
        "help": (getattr(param, "help", "") or "").strip(),
        "affects_cache_key": (param.name or "") in cache_keys
        or (
            param.name == "ignore_tool_versions"
            and cmd_path
            in {
                "library prepare",
                "receptor prepare",
                "dock run",
                "select run",
                "subpockets build",
                "run",
            }
        ),
    }
    if env := getattr(param, "envvar", None):
        d["env"] = env if isinstance(env, str) else list(env)
    secondary = list(getattr(param, "secondary_opts", None) or [])
    if secondary:
        d["negation"] = secondary
    return d


def _walk(cmd: click.Command, path: list[str], out: list[dict[str, Any]]) -> None:
    if isinstance(cmd, click.Group):
        for name in sorted(cmd.commands):
            _walk(cmd.commands[name], [*path, name], out)
        return
    cmd_path = " ".join(path)
    stage = _STAGE_BY_COMMAND.get(cmd_path)
    entry: dict[str, Any] = {
        "path": path,
        "command": f"spolia {cmd_path}".strip(),
        "summary": (cmd.short_help or (cmd.help or "").strip().split("\n")[0] or ""),
        "stage": stage["name"] if stage else None,
        "requires": stage["requires"] if stage else [],
        "provides": stage["provides"] if stage else [],
        "idempotent": stage["idempotent"] if stage else True,
        "long_running": stage["long_running"] if stage else False,
        "options": [
            o for p in cmd.params if (o := _option_dict(cmd_path, p)) is not None
        ],
    }
    entry["options"].sort(key=lambda o: o["name"])
    out.append(entry)


def build_schema(cli: click.Command | None = None) -> dict[str, Any]:
    """The full capability dump."""
    if cli is None:
        from spolia.cli.main import build_cli

        cli = build_cli()
    commands: list[dict[str, Any]] = []
    _walk(cli, [], commands)
    commands.sort(key=lambda c: c["path"])
    return {
        "schema_version": SCHEMA_VERSION,
        "supported_schema_versions": list(SUPPORTED_SCHEMA_VERSIONS),
        "spolia_version": __version__,
        "exit_codes": [
            {
                "code": int(code),
                "name": code.name,
                "meaning": meaning,
                "agent_action": action,
            }
            for code, (meaning, action) in sorted(
                EXIT_MEANINGS.items(), key=lambda kv: int(kv[0])
            )
        ],
        "error_codes": [
            {
                "code": code,
                "exit_code": int(cls.exit_code),
                "exit_name": Exit(cls.exit_code).name,
                "retryable": cls.retryable,
                "hint_template": cls.hint_template,
            }
            for code, cls in sorted(REGISTRY.items())
        ],
        "stages": [dict(s) for s in STAGES],
        "commands": commands,
        "definitions": {"SpoliaConfig": SpoliaConfig.model_json_schema()},
    }


def render_markdown(schema: dict[str, Any]) -> str:
    """The same data as the agent-facing reference, so docs never drift."""
    lines: list[str] = [
        "# spolia CLI reference",
        "",
        "<!-- GENERATED by `spolia schema --format markdown`. Do not edit. -->",
        "",
        f"spolia {schema['spolia_version']}, envelope schema {schema['schema_version']}.",
        "",
        "## Exit codes",
        "",
        "| Code | Name | Meaning | What an agent should do |",
        "|---|---|---|---|",
    ]
    for e in schema["exit_codes"]:
        lines.append(
            f"| {e['code']} | `{e['name']}` | {e['meaning']} | {e['agent_action']} |"
        )
    lines += [
        "",
        "## Error codes",
        "",
        "| Code | Exit | Retryable | Hint |",
        "|---|---|---|---|",
    ]
    for e in schema["error_codes"]:
        hint = e["hint_template"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{e['code']}` | {e['exit_code']} `{e['exit_name']}` | "
            f"{'yes' if e['retryable'] else 'no'} | {hint} |"
        )
    lines += [
        "",
        "## Stages",
        "",
        "| Stage | Command | Requires | Provides | Long running |",
        "|---|---|---|---|---|",
    ]
    for s in schema["stages"]:
        lines.append(
            f"| `{s['name']}` | `spolia {s['command']}` | "
            f"{', '.join(f'`{r}`' for r in s['requires']) or '-'} | "
            f"{', '.join(f'`{p}`' for p in s['provides'])} | "
            f"{'yes' if s['long_running'] else 'no'} |"
        )
    lines += ["", "## Commands", ""]
    for c in schema["commands"]:
        lines += [f"### `{c['command']}`", "", c["summary"] or "_No summary._", ""]
        if c["requires"]:
            lines += [f"Requires: {', '.join(f'`{r}`' for r in c['requires'])}", ""]
        if c["long_running"]:
            lines += [
                "Long running: background it and poll with `spolia dock status --json`.",
                "",
            ]
        lines += [
            "| Option | Type | Default | Cache key | Help |",
            "|---|---|---|---|---|",
        ]
        for o in c["options"]:
            default = "" if o["default"] is None else f"`{o['default']}`"
            enum = f" ({'/'.join(o['enum'])})" if o.get("enum") else ""
            lines.append(
                f"| `{o['name']}` | {o['type']}{enum} | {default} | "
                f"{'yes' if o['affects_cache_key'] else ''} | "
                f"{o['help'].replace('|', chr(92) + '|')} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"
