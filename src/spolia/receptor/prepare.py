"""Receptor preparation: PDB + a human-supplied box -> receptor PDBQT.

Runs ``mk_prepare_receptor.py`` from Meeko as a subprocess rather than through
the Python API: it is the supported entry point, it isolates the C++ layer, and
its stderr is the most informative diagnostic available when template matching
fails.

Template mismatch is the single most common real-world failure here -- a
non-standard residue, a metal, an alternate location or a missing atom -- so its
error is parsed into the residue list an agent (or a human) needs to act on.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spolia.config.models import ReceptorConfig
from spolia.core.errors import (
    BoxRequired,
    DependencyMissing,
    ExternalToolFailed,
    InputUnreadable,
    ReceptorTemplateMismatch,
)
from spolia.core.hashing import file_digest, receptor_key
from spolia.core.provenance import package_version

SCRIPT = "mk_prepare_receptor.py"

#: Parameters that enter ``receptor_key`` (the box has its own key).
KEY_PARAMS = (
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
    "flex_residue",
)

#: Meeko reports unmatched residues as a dict, e.g.
#: ``Input residues {'A:271': 'XYZ'} not in residue_templates``.
_RES_DICT_RE = re.compile(r"'([A-Za-z0-9]+:-?\d+[A-Za-z]?)'\s*:\s*'([^']+)'")
#: Some paths instead print "A:LYS:271".
_RES_TRIPLE_RE = re.compile(r"\b([A-Za-z0-9]):([A-Z][A-Z0-9]{1,3}):(-?\d+[A-Za-z]?)\b")
#: Markers that identify a template-matching failure rather than some other
#: Meeko error.
_TEMPLATE_MARKERS = (
    "not in residue_templates",
    "PolymerCreationError",
    "did not match any template",
    "residue_templates",
    "delete_bad_res",
)


@dataclass(slots=True)
class PreparedReceptor:
    receptor_key: str
    box_key: str
    pdbqt: str
    clean_pdb: str | None
    flex_pdbqt: str | None
    atoms: int
    command: list[str]
    stderr_tail: str


def find_script() -> str | None:
    """Locate ``mk_prepare_receptor.py``.

    Checks PATH first, then the directory holding the running interpreter:
    inside a virtualenv that is not "activated", console scripts live next to
    ``sys.executable`` but are absent from PATH.
    """
    if exe := shutil.which(SCRIPT):
        return exe
    candidate = Path(sys.executable).parent / SCRIPT
    return str(candidate) if candidate.is_file() else None


def _require_script() -> str:
    exe = find_script()
    if exe is None:
        raise DependencyMissing(
            f"{SCRIPT} was not found on PATH or beside {sys.executable}.",
            details={
                "script": SCRIPT,
                "package": "meeko",
                "extra": "chem",
                "searched": [str(Path(sys.executable).parent)],
            },
        )
    return exe


def clean_params(cfg: ReceptorConfig) -> dict[str, Any]:
    return {k: getattr(cfg, k) for k in KEY_PARAMS}


def keys_for(cfg: ReceptorConfig, pdb: Path) -> tuple[str, str]:
    """``(receptor_key, box_key)``. The box is keyed separately so that moving
    the box does not invalidate the cleaned structure."""
    from spolia.core.hashing import box_key as make_box_key

    rk = receptor_key(
        pdb_digest=file_digest(pdb),
        clean_params=clean_params(cfg),
        tool_versions={"meeko": package_version("meeko") or "unknown"},
    )
    bk = make_box_key(center=cfg.box.center, size=cfg.box.size)
    return rk, bk


def _build_command(exe: str, cfg: ReceptorConfig, pdb: Path, out_base: Path) -> list[str]:
    cmd = [
        exe,
        # --read_pdb uses RDKit's parser, so ProDy is not required.
        "--read_pdb",
        str(pdb),
        "-o",
        str(out_base),
        "-p",
        "--box_center",
        *(f"{v}" for v in cfg.box.center),
        "--box_size",
        *(f"{v}" for v in cfg.box.size),
        "--charge_model",
        cfg.charge_model,
    ]
    if cfg.altloc in {"A", "B"}:
        cmd += ["--default_altloc", cfg.altloc]
    if cfg.delete_residues:
        cmd += ["--delete_residues", ",".join(cfg.delete_residues)]
    if cfg.delete_bad_res:
        # Meeko's working flag is -x/--delete_bad_res; --allow_bad_res is a
        # hidden alias that does not delete anything.
        cmd += ["--delete_bad_res"]
    if cfg.delete_bad_res_outside_box is not None:
        cmd += [
            "--delete_bad_res_from_box_radius",
            str(cfg.delete_bad_res_outside_box),
        ]
    for spec in cfg.add_templates:
        cmd += ["--add_templates", spec]
    for spec in cfg.flex_residue:
        cmd += ["-f", spec]
    return cmd


def prepare(
    cfg: ReceptorConfig,
    *,
    out_dir: Path,
    timeout: float = 600.0,
) -> PreparedReceptor:
    """Produce a receptor PDBQT. Raises a structured error on failure."""
    if cfg.pdb is None:
        raise InputUnreadable(
            "No receptor PDB is configured.",
            details={"config_key": "receptor.pdb"},
            hint=(
                "Pass --pdb <receptor.pdb>, or set receptor.pdb in spolia.toml. "
                "Ask the human which structure to use."
            ),
        )
    pdb = Path(cfg.pdb).expanduser()
    if not pdb.is_file():
        raise InputUnreadable(
            f"Receptor PDB not found: {pdb}",
            details={"path": str(pdb)},
            hint="Check the path, or ask the human for the correct receptor file.",
        )
    if not cfg.box.is_complete:
        raise BoxRequired(
            "The docking box is incomplete.",
            details={"missing": cfg.box.missing, "pdb": str(pdb)},
        )

    exe = _require_script()
    rk, bk = keys_for(cfg, pdb)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_base = out_dir / "receptor"
    cmd = _build_command(exe, cfg, pdb, out_base)

    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise ExternalToolFailed(
            f"{SCRIPT} timed out after {timeout}s.",
            details={"command": cmd, "timeout_s": timeout},
        ) from exc

    pdbqt = out_base.with_suffix(".pdbqt")
    if proc.returncode != 0 or not pdbqt.is_file():
        _raise_prep_failure(cmd, proc, pdb)

    text = pdbqt.read_text()
    atoms = sum(1 for line in text.splitlines() if line.startswith(("ATOM", "HETATM")))
    flex = out_dir / "receptor_flex.pdbqt"
    return PreparedReceptor(
        receptor_key=rk,
        box_key=bk,
        pdbqt=str(pdbqt),
        clean_pdb=None,
        flex_pdbqt=str(flex) if flex.is_file() else None,
        atoms=atoms,
        command=cmd,
        stderr_tail="\n".join((proc.stderr or "").strip().splitlines()[-20:]),
    )


def _raise_prep_failure(
    cmd: list[str], proc: subprocess.CompletedProcess[str], pdb: Path
) -> None:
    blob = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    tail = "\n".join(blob.strip().splitlines()[-30:])
    residues = _residue_candidates(blob)
    if any(marker in blob for marker in _TEMPLATE_MARKERS):
        # Classify on the marker alone: the residue list is a convenience, and
        # a parse miss must not downgrade a template failure into a generic one.
        count = f"{len(residues)} residue(s)" if residues else "one or more residues"
        advice = _meeko_recommendations(blob)
        raise ReceptorTemplateMismatch(
            f"Meeko could not match {count} to its residue templates.",
            details={
                "pdb": str(pdb),
                "bad_residues": residues,
                "residues_parsed": bool(residues),
                "meeko_recommendations": advice,
                "command": cmd,
                "stderr_tail": tail,
            },
            hint=_mismatch_hint(residues, advice),
        )
    raise ExternalToolFailed(
        f"{SCRIPT} failed with exit code {proc.returncode}.",
        details={"command": cmd, "returncode": proc.returncode, "stderr_tail": tail},
    )


def _mismatch_hint(residues: list[str], advice: list[str]) -> str:
    """Lead with Meeko's own recommendation; it is failure-specific."""
    named = ", ".join(residues[:5]) if residues else "the residues in the output"
    return (
        f"Meeko could not parameterize {named}. "
        "Meeko's own recommendations for this failure are in "
        "details.meeko_recommendations"
        + (f": {' '.join(advice)}" if advice else "")
        + " Options, in order of preference: `--delete-residue "
        "<CHAIN:RESNUM>` drops exactly the residues you name and is the only "
        "one that works for a residue in the middle of a chain; "
        "`--add-templates <RESNAME>:<file.sdf>` parameterizes it properly; "
        "`--delete-bad-res-outside-box <A>` drops unmatched residues that far "
        "outside the box while still failing on ones near it; "
        "`--delete-bad-res` drops every unmatched residue and cannot help a "
        "mid-chain one. Ask the human before deleting anything that lines the "
        "binding site."
    )


def _meeko_recommendations(blob: str) -> list[str]:
    """Meeko's own recovery advice, which is specific to the failure.

    Worth surfacing verbatim: Meeko knows things we cannot infer from the
    residue list alone. A mid-chain unmatched residue, for instance, cannot be
    skipped with ``-x`` at all -- deleting it would break the backbone -- and
    Meeko says so.
    """
    lines = blob.splitlines()
    out: list[str] = []
    for i, line in enumerate(lines):
        if "Recommendation" not in line:
            continue
        for follow in lines[i + 1 :]:
            text = follow.strip()
            if not text:
                break
            out.append(text)
        break
    return out[:8]


def _residue_candidates(blob: str) -> list[str]:
    """Residue ids from Meeko's failure output, normalized to CHAIN:RESNAME:NUM."""
    seen: dict[str, None] = {}
    for locator, resname in _RES_DICT_RE.findall(blob):
        chain, _, resnum = locator.partition(":")
        seen.setdefault(f"{chain}:{resname}:{resnum}", None)
    for chain, resname, resnum in _RES_TRIPLE_RE.findall(blob):
        seen.setdefault(f"{chain}:{resname}:{resnum}", None)
    return list(seen)[:50]


def write_meta(path: Path, prepared: PreparedReceptor, cfg: ReceptorConfig) -> None:
    payload = {
        "receptor_key": prepared.receptor_key,
        "box_key": prepared.box_key,
        "pdb": cfg.pdb,
        "pdbqt": prepared.pdbqt,
        "atoms": prepared.atoms,
        "box": {"center": list(cfg.box.center), "size": list(cfg.box.size)},
        "clean_params": clean_params(cfg),
        "meeko_version": package_version("meeko"),
        "command": prepared.command,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def read_meta(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
