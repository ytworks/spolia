"""Project state discovery.

Backs ``spolia status``: read-only, never takes the lock, and works on a
workdir being written by another process or another container.

An agent's standing loop is: ``spolia status --json`` -> run
``result.next_commands[0].command`` -> repeat.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from spolia.config.models import SpoliaConfig
from spolia.core.paths import Workdir
from spolia.schema.build import STAGES


class StageState(StrEnum):
    MISSING = "missing"
    PARTIAL = "partial"
    STALE = "stale"
    RUNNING = "running"
    READY = "ready"
    FAILED = "failed"


@dataclass
class StageStatus:
    name: str
    state: StageState = StageState.MISSING
    key: str | None = None
    reason: str | None = None
    changed_params: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"state": str(self.state)}
        if self.key:
            d["key"] = self.key
        if self.reason:
            d["reason"] = self.reason
        if self.changed_params:
            d["changed_params"] = self.changed_params
        d.update(self.detail)
        return d


def read_lock(wd: Workdir) -> dict[str, Any]:
    """Describe the workdir lock without acquiring it."""
    import time

    path = wd.lock_file
    if not path.is_file():
        return {"held": False}
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {"held": False, "unreadable": True}
    heartbeat = data.get("heartbeat_at")
    age = None
    if isinstance(heartbeat, (int, float)):
        age = round(max(0.0, time.time() - float(heartbeat)), 1)
    return {
        "held": True,
        "pid": data.get("pid"),
        "host": data.get("host"),
        "command": data.get("command"),
        "since": data.get("started_at"),
        "heartbeat_age_s": age,
        # A heartbeat older than 60 s means the holder probably died.
        "stale": age is not None and age > 60.0,
    }


def _library_status(wd: Workdir, cfg: SpoliaConfig) -> StageStatus:
    """Readiness of ``library import``, including staleness.

    ``stale`` means the artifacts exist but the key recomputed from the current
    inputs and parameters differs -- and the agent is told *which* parameters
    changed, so it can decide whether re-running is worth it.
    """
    name = cfg.library_import.name
    meta_path = wd.library_meta(name)
    st = StageStatus(name="library-import")
    if not meta_path.is_file():
        return st
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        st.state = StageState.FAILED
        st.reason = "manifest.json is unreadable"
        return st
    st.key = meta.get("key")
    st.state = StageState.READY
    st.detail = {"library": name, "counts": meta.get("counts", {})}

    stored = meta.get("params") or {}
    current = {
        k: getattr(cfg.library_import, k)
        for k in stored
        if hasattr(cfg.library_import, k)
    }
    changed = sorted(k for k, v in current.items() if stored.get(k) != v)
    if changed:
        st.state = StageState.STALE
        st.reason = "params_changed"
        st.changed_params = changed
    return st


def _prepare_status(wd: Workdir, cfg: SpoliaConfig, library: StageStatus) -> StageStatus:
    """Readiness of ``library prepare``: how many ligand PDBQTs are cached.

    Reports ``partial`` with the exact shortfall so an agent can tell a genuine
    gap from a handful of molecules Meeko could not parameterize.
    """
    from spolia.chem.manifest import read_manifest
    from spolia.chem.preparer import prep_params
    from spolia.core.hashing import ligand_key
    from spolia.core.provenance import key_tool_versions

    st = StageStatus(name="library-prepare")
    name = cfg.library_import.name
    manifest_path = wd.library_manifest(name)
    if library.state is StageState.MISSING or not manifest_path.is_file():
        return st

    params = prep_params(cfg.library_prepare)
    tool_versions = key_tool_versions(ignore=cfg.project.ignore_tool_versions)
    expected = present = 0
    for entry in read_manifest(manifest_path):
        expected += 1
        lk = ligand_key(
            inchikey=entry.fragment_id,
            prep_params=params,
            tool_versions=tool_versions,
        )
        if wd.ligand_pdbqt(lk).is_file():
            present += 1

    st.detail = {"library": name, "present": present, "expected": expected}
    if expected == 0:
        return st
    if present == 0:
        st.state = StageState.MISSING
    elif present < expected:
        st.state = StageState.PARTIAL
        st.reason = f"{expected - present} of {expected} ligand(s) not yet prepared"
    else:
        st.state = StageState.READY
    return st


def collect(
    wd: Workdir,
    cfg: SpoliaConfig,
    *,
    config_path: str | None = None,
) -> dict[str, Any]:
    """Assemble the full status payload."""
    stages: dict[str, StageStatus] = {
        s["name"]: StageStatus(name=s["name"]) for s in STAGES
    }
    stages["library-import"] = _library_status(wd, cfg)
    stages["library-prepare"] = _prepare_status(wd, cfg, stages["library-import"])

    # Receptor readiness is a file question until M2 lands the real prep.
    rec = stages["receptor-prepare"]
    if not cfg.receptor.box.is_complete:
        rec.state = StageState.MISSING
        rec.reason = "box_not_provided"
    elif wd.receptor_cache.is_dir() and any(wd.receptor_cache.glob("*/receptor.pdbqt")):
        rec.state = StageState.READY

    lock = read_lock(wd)
    provided = {
        token
        for s in STAGES
        if stages[s["name"]].state is StageState.READY
        for token in s["provides"]
    }

    next_commands: list[dict[str, str]] = []
    blocked: list[dict[str, str]] = []
    for s in STAGES:
        st = stages[s["name"]]
        if st.state is StageState.READY:
            continue
        unmet = [r for r in s["requires"] if r not in provided]
        cmd = f"spolia {s['command']} --json"
        if unmet:
            blocked.append(
                {
                    "stage": s["name"],
                    "reason": f"requires {', '.join(unmet)}",
                    "hint": f"Complete the earlier stage, then: {cmd}",
                }
            )
        elif st.reason == "box_not_provided":
            blocked.append(
                {
                    "stage": s["name"],
                    "reason": "box_not_provided",
                    "hint": (
                        "Ask the human for the docking box, then: spolia receptor "
                        "prepare --pdb <file> --center-x <X> --center-y <Y> "
                        "--center-z <Z> --size-x <A> --size-y <B> --size-z <C> --json. "
                        "Do not infer the box from the PDB."
                    ),
                }
            )
        elif s["name"] == "library-import" and not cfg.library_import.input:
            blocked.append(
                {
                    "stage": s["name"],
                    "reason": "no_input_configured",
                    "hint": (
                        "Ask the human for the path to a downloaded Enamine "
                        "fragment SD file, then: spolia library import --input "
                        "<file.sdf> --json"
                    ),
                }
            )
        else:
            next_commands.append({"command": cmd, "why": f"{s['name']} is {st.state}."})

    if lock.get("held") and not lock.get("stale"):
        next_commands.insert(
            0,
            {
                "command": "spolia dock status --follow --json",
                "why": (
                    f"A spolia process is running "
                    f"(pid {lock.get('pid')}, {lock.get('command')})."
                ),
            },
        )

    return {
        "workdir": str(wd.root),
        "initialized": wd.is_initialized,
        "written_by": wd.read_format_version(),
        "config_found": config_path,
        "lock": lock,
        "stages": {name: st.to_dict() for name, st in stages.items()},
        "next_commands": next_commands,
        "blocked": blocked,
    }
