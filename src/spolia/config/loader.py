"""Config resolution: flag > env > file > default, with provenance.

``spolia config show --json`` reports where every key's value came from, which
is what makes a misbehaving run debuggable by an agent.

One subtlety worth the extra code: "a flag was given" means *explicitly
provided on the command line*, not "differs from the default". Click's
``ParameterSource.COMMANDLINE`` is the correct test; using value comparison is
the classic way a config silently loses to a default that happens to match.
"""

from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from spolia.config.models import TOML_SECTIONS, SpoliaConfig
from spolia.core.errors import ConfigInvalid, ConfigNotFound, InputUnreadable

ENV_PREFIX = "SPOLIA_"

#: Globals that do not follow the SPOLIA_<SECTION>_<KEY> pattern.
ENV_GLOBALS = {
    "SPOLIA_WORKDIR": "project.workdir",
    "SPOLIA_JOBS": "project.jobs",
    "SPOLIA_SEED": "project.seed",
    "SPOLIA_VINA_BIN": "dock.vina_bin",
}

#: TOML section -> config attribute path, for env var naming.
_ENV_SECTION_TO_PATH = {
    "PROJECT": "project",
    "DOCK": "dock",
    "SELECT": "select",
    "RECEPTOR": "receptor",
    "REPORT": "report",
}


def _deep_set(tree: dict[str, Any], dotted: str, value: Any) -> None:
    node = tree
    parts = dotted.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _flatten(tree: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for k, v in tree.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(_flatten(v, f"{key}."))
        else:
            flat[key] = v
    return flat


def _check_top_level(raw: dict[str, Any], label: str) -> None:
    """Reject top-level keys that cannot take effect.

    A section with a scalar where a table belongs, or a misspelt section name,
    used to be skipped: the file parsed, the command ran, and not one of its
    settings applied. A configuration that configures nothing is the quietest
    way to get the wrong answer, so it is an error naming the key -- the same
    treatment an unknown key *inside* a section already got.
    """
    import difflib

    known = (
        {"schema_version"}
        | {part.split(".")[0] for part in TOML_SECTIONS}
        | _MODEL_SECTIONS
    )
    violations: list[dict[str, Any]] = []
    for key, value in raw.items():
        if key.startswith("_"):
            # JSON has no comments, so a leading underscore is the convention
            # for annotating one -- spolia's own container smoke config uses
            # it. These are ignored on purpose, which is different from being
            # dropped by accident.
            continue
        if key not in known:
            suggestions = difflib.get_close_matches(key, sorted(known), n=3)
            violations.append(
                {
                    "loc": key,
                    "got": _jsonable(value),
                    "constraint": "unknown configuration section",
                    "type": "unknown_section",
                    "did_you_mean": suggestions,
                }
            )
        elif key != "schema_version" and not isinstance(value, dict):
            violations.append(
                {
                    "loc": key,
                    "got": _jsonable(value),
                    "constraint": f"{key!r} must be a table/object of settings",
                    "type": "section_not_a_table",
                }
            )
    if violations:
        raise ConfigInvalid(
            f"Configuration has {len(violations)} key(s) that would not take "
            f"effect: {label}",
            details={"path": label, "violations": violations},
            hint=(
                "Fix the keys in error.details.violations; "
                "spolia config init --json writes a valid skeleton, and "
                "spolia schema --json lists every section."
            ),
        )


def _normalize_toml(raw: dict[str, Any], label: str = "config") -> dict[str, Any]:
    """Map the TOML layout onto the model layout.

    TOML uses ``[library.import]`` and ``[receptor.box]`` with ``center``/``size``
    tables; the models use ``library_import`` and flat ``center_x`` style keys.
    """
    _check_top_level(raw, label)
    out: dict[str, Any] = {}
    if "schema_version" in raw:
        out["schema_version"] = raw["schema_version"]

    for toml_path, model_path in TOML_SECTIONS.items():
        section = _lookup(raw, toml_path)
        if not isinstance(section, dict):
            continue
        # Keys belonging to a *nested* declared section are handled by that
        # section's own iteration, so drop them here.
        nested = {
            part.split(".")[-1]
            for part in TOML_SECTIONS
            if part.startswith(toml_path + ".")
        }
        own = {k: v for k, v in section.items() if k not in nested}
        if model_path == "receptor.box":
            own = _flatten_box(own)
        if own:
            _deep_set(out, model_path, _deep_merge(_lookup(out, model_path) or {}, own))

    # Also accept the *model* layout directly, e.g. {"library_import": {...}}
    # alongside TOML's [library.import]. An agent writing JSON will reach for
    # the field names it sees in `spolia schema`, and silently ignoring them
    # produced a config that parsed cleanly and configured nothing.
    for model_path in set(TOML_SECTIONS.values()):
        head = model_path.split(".")[0]
        if head not in raw or not isinstance(raw[head], dict):
            continue
        if head in {part.split(".")[0] for part in TOML_SECTIONS}:
            # A TOML-layout section of the same name was already handled.
            continue
        _deep_set(out, head, _deep_merge(_lookup(out, head) or {}, raw[head]))
    for key, value in raw.items():
        if key in _MODEL_SECTIONS and isinstance(value, dict):
            node = _flatten_box(value) if key == "receptor" else value
            _deep_set(out, key, _deep_merge(_lookup(out, key) or {}, node))
    return out


#: Top-level model field names, accepted as an alternative to TOML sections.
_MODEL_SECTIONS = {
    "project",
    "library_import",
    "library_prepare",
    "receptor",
    "dock",
    "select",
    "report",
}


def _lookup(tree: dict[str, Any], dotted: str) -> Any:
    node: Any = tree
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _flatten_box(section: dict[str, Any]) -> dict[str, Any]:
    """Accept ``center = {x=..}``, ``center = [x,y,z]`` or flat ``center_x``.

    Given a whole ``receptor`` mapping, its nested ``box`` is normalized in
    place so the model layout and the TOML layout agree.
    """
    if "box" in section and isinstance(section["box"], dict):
        return {**section, "box": _flatten_box(section["box"])}
    flat: dict[str, Any] = {}
    for group in ("center", "size"):
        node = section.get(group)
        if isinstance(node, dict):
            for axis in "xyz":
                if axis in node:
                    flat[f"{group}_{axis}"] = node[axis]
        elif isinstance(node, (list, tuple)) and len(node) == 3:
            for axis, val in zip("xyz", node, strict=True):
                flat[f"{group}_{axis}"] = val
        elif node is not None:
            raise ConfigInvalid(
                f"receptor.box.{group} must be a table {{x=..,y=..,z=..}} or a "
                f"3-element list, got {type(node).__name__}.",
                details={"key": f"receptor.box.{group}", "got": repr(node)},
            )
    for k, v in section.items():
        if k not in {"center", "size"}:
            flat[k] = v
    return flat


def _coerce(text: str) -> Any:
    """Parse an env var value into a JSON-ish scalar."""
    low = text.strip().lower()
    if low in {"true", "yes", "1", "on"}:
        return True
    if low in {"false", "no", "0", "off"}:
        return False
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    if text.startswith(("[", "{")):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return text


def read_config_file(path: Path) -> dict[str, Any]:
    """Read and normalize a TOML (or JSON) config file."""
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise InputUnreadable(
            f"Cannot read config file: {path}", details={"path": str(path)}
        ) from exc
    text = raw_bytes.decode("utf-8", errors="replace").lstrip()
    try:
        raw = json.loads(text) if text.startswith("{") else tomllib.loads(text)
    except (tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ConfigInvalid(
            f"Config file is not valid TOML or JSON: {path}",
            details={"path": str(path), "parse_error": str(exc)},
        ) from exc
    if not isinstance(raw, dict):
        raise ConfigInvalid(
            f"Config root must be a table/object: {path}", details={"path": str(path)}
        )
    return _normalize_toml(raw, str(path))


def read_config_stdin() -> dict[str, Any]:
    """Read a JSON config from stdin (``--config -``)."""
    text = sys.stdin.read().strip()
    if not text:
        raise ConfigInvalid(
            "--config - was given but stdin was empty.",
            details={"source": "stdin"},
            hint=(
                "Pipe the config in, e.g. `spolia run --config - --json "
                "< config.json`. Inside a container stdin must be attached "
                "too: `docker run -i ... --config -`. To read a file instead, "
                "pass its path: --config <path>."
            ),
        )
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        try:
            raw = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            raise ConfigInvalid(
                "Config on stdin is not valid JSON.",
                details={"source": "stdin", "parse_error": str(exc)},
            ) from exc
    if not isinstance(raw, dict):
        raise ConfigInvalid("Config on stdin must be a JSON object.")
    return _normalize_toml(raw, "stdin")


def env_overrides(environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Collect ``SPOLIA_*`` overrides as a nested tree."""
    env = dict(os.environ if environ is None else environ)
    tree: dict[str, Any] = {}
    for name, dotted in ENV_GLOBALS.items():
        if name in env:
            _deep_set(tree, dotted, _coerce(env[name]))
    for name, value in env.items():
        if not name.startswith(ENV_PREFIX) or name in ENV_GLOBALS:
            continue
        rest = name[len(ENV_PREFIX) :]
        for section, path in _ENV_SECTION_TO_PATH.items():
            if rest.startswith(section + "_"):
                key = rest[len(section) + 1 :].lower()
                _deep_set(tree, f"{path}.{key}", _coerce(value))
                break
    return tree


def resolve(
    *,
    file_tree: dict[str, Any] | None = None,
    env_tree: dict[str, Any] | None = None,
    flag_tree: dict[str, Any] | None = None,
    file_label: str = "config",
) -> tuple[SpoliaConfig, dict[str, str]]:
    """Merge the four sources and return ``(config, provenance)``.

    ``provenance`` maps each dotted key to ``flag:--x`` / ``env:SPOLIA_X`` /
    ``config:<path>#section.key`` / ``default``.
    """
    file_tree = file_tree or {}
    env_tree = env_tree or {}
    flag_tree = flag_tree or {}

    merged = _deep_merge(_deep_merge(file_tree, env_tree), flag_tree)
    try:
        cfg = SpoliaConfig(**merged)
    except ValidationError as exc:
        raise ConfigInvalid(
            "Configuration failed validation.",
            details={
                "violations": [
                    {
                        "loc": ".".join(str(p) for p in e["loc"]),
                        "got": _jsonable(e.get("input")),
                        "constraint": e["msg"],
                        "type": e["type"],
                    }
                    for e in exc.errors()
                ]
            },
        ) from exc

    env_by_path = {dotted: name for name, dotted in ENV_GLOBALS.items()}
    flat_file, flat_env, flat_flag = (
        _flatten(file_tree),
        _flatten(env_tree),
        _flatten(flag_tree),
    )
    provenance: dict[str, str] = {}
    for key in _flatten(cfg.model_dump()):
        if key in flat_flag:
            provenance[key] = f"flag:--{key.split('.')[-1].replace('_', '-')}"
        elif key in flat_env:
            provenance[key] = f"env:{env_by_path.get(key, _env_name_for(key))}"
        elif key in flat_file:
            provenance[key] = f"{file_label}#{key}"
        else:
            provenance[key] = "default"
    return cfg, provenance


def _env_name_for(dotted: str) -> str:
    head, _, tail = dotted.partition(".")
    return f"{ENV_PREFIX}{head.upper()}_{tail.replace('.', '_').upper()}"


def _jsonable(value: Any) -> Any:
    """A JSON-representable copy of ``value``, recursively.

    TOML has dates and times, so a rejected section can hold values JSON does
    not know. Converting only the top level let one of them reach
    ``json.dumps`` inside the envelope, where it raised -- so the config error
    could not be reported at all.
    """
    if isinstance(value, bool) or value is None or isinstance(value, int | float | str):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_jsonable(v) for v in value]
    return str(value)


def find_config_file(workdir: Path, explicit: str | None) -> Path | None:
    """Locate the config file, honouring ``--config`` then the workdir default."""
    if explicit and explicit != "-":
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise ConfigNotFound(f"Config file not found: {p}", details={"path": str(p)})
        return p
    env = os.environ.get("SPOLIA_CONFIG")
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise ConfigNotFound(
                f"SPOLIA_CONFIG points at a missing file: {p}",
                details={"path": str(p), "source": "env:SPOLIA_CONFIG"},
            )
        return p
    default = workdir / "spolia.toml"
    return default if default.is_file() else None
