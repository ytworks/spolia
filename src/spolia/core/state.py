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
from pathlib import Path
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


def _receptor_status(wd: Workdir, cfg: SpoliaConfig) -> StageStatus:
    """Readiness of ``receptor prepare``, read from disk rather than config.

    A receptor prepared earlier -- possibly with the box passed as flags rather
    than written to spolia.toml -- is still prepared, so this reports what
    exists on disk and only calls it stale when the configured box genuinely
    does not match any of it.
    """
    from spolia.receptor.prepare import read_meta

    st = StageStatus(name="receptor-prepare")
    prepared: list[dict[str, object]] = []
    for d in wd.iter_prepared_receptors():
        meta = read_meta(d / "meta.json")
        if meta:
            prepared.append(meta)

    if not prepared:
        if not cfg.receptor.box.is_complete:
            st.reason = "box_not_provided"
        elif cfg.receptor.pdb is None:
            st.reason = "pdb_not_configured"
        return st

    st.detail = {
        "prepared": len(prepared),
        "receptors": [
            {
                "receptor_key": m.get("receptor_key"),
                "box_key": m.get("box_key"),
                "pdb": m.get("pdb"),
                "atoms": m.get("atoms"),
            }
            for m in prepared[:5]
        ],
    }
    st.key = str(prepared[0].get("receptor_key") or "")
    st.state = StageState.READY

    # If the current config names a complete box, check it matches something.
    if cfg.receptor.box.is_complete and cfg.receptor.pdb is not None:
        from spolia.core.hashing import box_key as make_box_key

        wanted = make_box_key(center=cfg.receptor.box.center, size=cfg.receptor.box.size)
        if not any(m.get("box_key") == wanted for m in prepared):
            st.state = StageState.STALE
            st.reason = "box_changed"
            st.changed_params = ["receptor.box"]
    return st


def _resolved_receptor(wd: Workdir, cfg: SpoliaConfig) -> dict[str, Any] | None:
    """The prepared receptor the later stages would use, if it is unambiguous."""
    from spolia.receptor.prepare import read_meta

    prepared = [
        m for d in wd.iter_prepared_receptors() if (m := read_meta(d / "meta.json"))
    ]
    if not prepared:
        return None
    if cfg.receptor.box.is_complete:
        from spolia.core.hashing import box_key as make_box_key

        want = make_box_key(center=cfg.receptor.box.center, size=cfg.receptor.box.size)
        prepared = [m for m in prepared if m.get("box_key") == want]
    return prepared[0] if len(prepared) == 1 else None


def _dock_status(
    wd: Workdir, cfg: SpoliaConfig, prepare: StageStatus, receptor: StageStatus
) -> StageStatus:
    """Readiness of ``dock run``, read from the pose database.

    Without this the stage stayed ``missing`` on a workdir holding every pose
    it needs, so ``next_commands[0]`` kept saying ``dock run`` -- which was a
    full cache hit -- and the documented status loop never advanced.
    """
    st = StageStatus(name="dock")
    if prepare.state is StageState.MISSING or receptor.state is StageState.MISSING:
        return st
    meta = _resolved_receptor(wd, cfg)
    if meta is None:
        st.reason = "receptor_ambiguous"
        return st

    from spolia.core import db
    from spolia.docking.plan import plan_docks

    rk, bk = str(meta.get("receptor_key")), str(meta.get("box_key"))
    try:
        full_plan = plan_docks(cfg, wd, receptor_key=rk, box_key=bk)
        plan = full_plan.limited(
            shard=cfg.dock.shard, max_fragments=cfg.dock.max_fragments
        )
    except Exception:
        # status must never fail: an unreadable manifest is the library
        # stage's problem to report, not this one's.
        return st

    # ``selectable`` is counted over the *whole* library, not this shard:
    # selection ignores --shard, so whether it can run is a different
    # question from whether this shard is finished.
    counts: dict[str, Any] = {}
    selectable = 0
    if wd.db.is_file():
        con = db.connect(wd.db, read_only=True)
        try:
            counts = db.dock_pose_counts(
                con, receptor_key=rk, box_key=bk, dock_keys=plan.dock_keys
            )
            selectable = sum(
                state.poses
                for state in db.dock_pose_counts(
                    con, receptor_key=rk, box_key=bk, dock_keys=full_plan.dock_keys
                ).values()
            )
        finally:
            con.close()

    # Before the database: an empty shard has nothing to dock and therefore
    # never creates one, so requiring a database first left a new workdir
    # being told to run the same empty shard for ever.
    if full_plan.docks and not plan.docks:
        st.state = StageState.READY
        st.reason = "no ligand falls in this shard"
        st.detail = {
            "library": plan.library,
            "receptor_key": rk,
            "box_key": bk,
            "expected": 0,
            "docked": 0,
            "poses": 0,
            "poses_selectable": selectable,
        }
        return st

    if not wd.db.is_file():
        return st

    expected = len(plan.docks)
    # The same predicate dock run uses, so status cannot say "ready" about a
    # stage that would immediately recompute.
    done = sum(1 for state in counts.values() if state.satisfies(cfg.dock.store_poses))
    st.detail = {
        "library": plan.library,
        "receptor_key": rk,
        "box_key": bk,
        "expected": expected,
        "docked": done,
        "poses": sum(state.poses for state in counts.values()),
        "poses_selectable": selectable,
    }
    if expected == 0:
        return st
    if done == 0:
        return st
    if done < expected:
        st.state = StageState.PARTIAL
        st.reason = f"{expected - done} of {expected} ligand(s) not yet docked"
    else:
        st.state = StageState.READY
    return st


def _subpockets_status(
    wd: Workdir, cfg: SpoliaConfig, receptor: StageStatus
) -> StageStatus:
    """Sub-pockets are derived inside ``select``, so the stage is ready as soon
    as the route it is configured to use is available."""
    st = StageStatus(name="subpockets")
    if receptor.state is StageState.MISSING:
        return st
    st.detail = {"method": cfg.select.subpockets}
    if cfg.select.subpockets == "file":
        from pathlib import Path as _Path

        if not cfg.select.subpockets_file:
            st.reason = "subpockets_file_not_configured"
            return st
        if not _Path(cfg.select.subpockets_file).is_file():
            st.reason = "subpockets_file_missing"
            return st
    st.state = StageState.READY
    return st


def _current_select_key(wd: Workdir, cfg: SpoliaConfig) -> str | None:
    """The selection key this configuration implies, or None if unknowable."""
    if not wd.db.is_file():
        return None
    meta = _resolved_receptor(wd, cfg)
    if meta is None:
        return None
    from spolia.core import db
    from spolia.select.keys import select_key_for, shortlist_identity

    try:
        con = db.connect(wd.db, read_only=True)
        try:
            identity = shortlist_identity(
                cfg,
                wd,
                receptor_key=str(meta.get("receptor_key")),
                box_key=str(meta.get("box_key")),
                con=con,
            )
        finally:
            con.close()
    except Exception:
        return None
    if identity is None:
        return None
    digest_of_file = None
    if cfg.select.subpockets == "file" and cfg.select.subpockets_file:
        from pathlib import Path as _Path

        from spolia.core.hashing import file_digest

        path = _Path(cfg.select.subpockets_file)
        if not path.is_file():
            return None
        digest_of_file = file_digest(path)
    return select_key_for(
        cfg, shortlist_key=identity[0], subpockets_digest=digest_of_file
    )


def _select_status(wd: Workdir, cfg: SpoliaConfig, dock: StageStatus) -> StageStatus:
    """Readiness of ``select run`` for the *current* configuration.

    Reporting ready because some selection exists meant a changed set size
    read as done while the real ``select run`` was a cache miss, and
    next_commands came back empty with work still to do.
    """
    st = StageStatus(name="select")
    root = wd.root / "results" / "select"
    found = sorted(root.glob("*/sets.json")) if root.is_dir() else []
    st.detail = {"selections": len(found)}
    key = _current_select_key(wd, cfg)
    if key is None:
        if found:
            st.state = StageState.STALE
            st.reason = "the current configuration's selection key is unknown"
        return st
    st.key = key
    wanted = wd.select_dir(key) / "sets.json"
    if wanted.is_file():
        st.state = StageState.READY
        if dock.state is StageState.PARTIAL:
            st.reason = "docking is incomplete, so the shortlist may change"
        return st
    if found:
        st.state = StageState.STALE
        st.reason = "params_changed"
        st.changed_params = ["select"]
    return st


def _covered_formats(manifest: dict[str, Any]) -> set[str] | None:
    """Which formats this report still has files for, or None if unverifiable.

    Only an artifact that exists counts: a manifest can outlive its files.
    A manifest written before each file's format was recorded by the writer
    cannot be checked at all -- its ``formats`` list claimed an SDF that was
    never produced -- so it is treated as needing a rebuild rather than
    believed.
    """
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return None
    return {
        str(a.get("format"))
        for a in artifacts
        if isinstance(a, dict)
        and a.get("format")
        and a.get("path")
        and Path(str(a["path"])).is_file()
    }


def _report_status(wd: Workdir, cfg: SpoliaConfig, select: StageStatus) -> StageStatus:
    """Readiness of ``report build`` for the current selection and formats.

    A report is only done if it describes the selection the configuration
    implies and covers every format asked for: otherwise asking for one more
    format, or changing the selection, read as ready.
    """
    st = StageStatus(name="report")
    root = wd.root / "reports"
    manifests = sorted(root.glob("*/report.manifest.json")) if root.is_dir() else []
    st.detail = {"reports": len(manifests)}
    if not manifests:
        return st
    wanted_formats = set(cfg.report.format)
    for path in reversed(manifests):
        try:
            manifest = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        # Compare the shortened form on both sides: the directory name and
        # the --select-key the select stage suggests are both short.
        from spolia.core.hashing import short

        if select.key is not None and manifest.get("select_key") != short(select.key):
            continue
        covered = _covered_formats(manifest)
        if covered is None:
            st.state = StageState.PARTIAL
            st.reason = (
                "the report does not record which file each format produced, "
                "so it cannot be verified; rebuild it"
            )
            st.detail["latest"] = str(path.parent)
            return st
        if not wanted_formats <= covered:
            st.state = StageState.PARTIAL
            st.reason = (
                "the latest report does not cover "
                f"{', '.join(sorted(wanted_formats - covered))}"
            )
            st.detail["latest"] = str(path.parent)
            return st
        st.state = StageState.READY
        st.detail["latest"] = str(path.parent)
        return st
    st.state = StageState.STALE
    st.reason = "no report describes the current selection"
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

    stages["receptor-prepare"] = _receptor_status(wd, cfg)
    stages["dock"] = _dock_status(
        wd, cfg, stages["library-prepare"], stages["receptor-prepare"]
    )
    stages["subpockets"] = _subpockets_status(wd, cfg, stages["receptor-prepare"])
    stages["select"] = _select_status(wd, cfg, stages["dock"])
    stages["report"] = _report_status(wd, cfg, stages["select"])

    lock = read_lock(wd)
    provided = {
        token
        for s in STAGES
        if stages[s["name"]].state is StageState.READY
        for token in s["provides"]
    }
    # A shard with no ligands in it is finished, but it has not produced any
    # poses: claiming poses_cached from that sent the loop to `select run`,
    # which failed with POSES_NOT_CACHED and was then suggested again.
    if not stages["dock"].detail.get("poses_selectable"):
        provided.discard("poses_cached")

    next_commands: list[dict[str, str]] = []
    blocked: list[dict[str, str]] = []
    for s in STAGES:
        st = stages[s["name"]]
        if st.state is StageState.READY:
            continue
        unmet = [r for r in s["requires"] if r not in provided]
        cmd = f"spolia {s['command']} --json"
        if unmet == ["poses_cached"] and stages["dock"].state is StageState.READY:
            # The dock stage is done for what it was asked to do, but there
            # are no poses to select: this is the empty-shard case, and
            # "complete the earlier stage" would be a lie.
            blocked.append(
                {
                    "stage": s["name"],
                    "reason": "no_poses_cached",
                    "hint": (
                        "This shard holds no ligands, so it produced no poses. "
                        "Dock the other shards -- spolia dock run --shard I/N "
                        "--json for each I -- or drop --shard, then: " + cmd
                    ),
                }
            )
        elif unmet:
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
