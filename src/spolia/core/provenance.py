"""Tool and version discovery, for cache keys and ``spolia doctor``.

Versions participate in cache keys so a run is reproducible, with
``--ignore-tool-versions`` as the escape hatch for when a dependency upgrade
would otherwise orphan an expensive docking cache.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import shutil
import subprocess
from functools import cache

#: Packages whose versions enter cache keys.
KEY_PACKAGES = ("rdkit", "meeko", "vina")
#: Reported but not hashed.
INFO_PACKAGES = ("numpy", "scipy", "optuna", "pydantic", "typer", "gemmi")


@cache
def package_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        pass
    try:
        mod = importlib.import_module(name)
    except Exception:
        return None
    return getattr(mod, "__version__", None)


def tool_versions(*, include_optional: bool = False) -> dict[str, str]:
    """Versions of the scientific stack; missing packages are omitted."""
    names = KEY_PACKAGES + (INFO_PACKAGES if include_optional else ())
    out = {}
    for n in names:
        v = package_version(n)
        if v:
            out[n] = v
    if include_optional:
        from spolia import __version__

        out["spolia"] = __version__
    return out


def key_tool_versions(*, ignore: bool = False) -> dict[str, str]:
    """The subset hashed into cache keys."""
    if ignore:
        return {"ignored": "true"}
    return {n: v for n in KEY_PACKAGES if (v := package_version(n))}


@cache
def vina_binary(path: str | None = None) -> str | None:
    return path if path and shutil.which(path) else shutil.which("vina")


@cache
def vina_binary_version(path: str | None = None) -> str | None:
    exe = vina_binary(path)
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--version"], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = (out.stdout or out.stderr).strip().splitlines()
    return text[0].strip() if text else None


def bindings_available() -> bool:
    try:
        importlib.import_module("vina")
    except Exception:
        return False
    return True
