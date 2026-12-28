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
    from spolia.chem.manifest import read_manifest, work_entries
    from spolia.chem.preparer import prep_params
    from spolia.core.hashing import ligand_key
    from spolia.core.provenance import key_tool_versions

    st = StageStatus(name="library-prepare")
    name = cfg.library_prepare.name
    if name == "default":
        name = cfg.library_import.name
    st.detail = {"library": name}
    manifest_path = wd.library_manifest(name)
    if not manifest_path.is_file():
        st.reason = "manifest_missing"
        return st

    params = prep_params(cfg.library_prepare)
    tool_versions = key_tool_versions(ignore=cfg.project.ignore_tool_versions)
    expected = present = 0
    for entry in work_entries(read_manifest(manifest_path)):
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
    """Check the same receptor, box and cleaning policy as docking."""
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
    from spolia.core.errors import InputUnreadable, ReceptorAmbiguous, ReceptorNotPrepared
    from spolia.receptor.resolve import resolve_receptor

    try:
        resolved = resolve_receptor(wd, cfg)
    except ReceptorAmbiguous:
        st.state = StageState.STALE
        st.reason = "receptor_ambiguous"
    except InputUnreadable:
        st.state = StageState.STALE
        st.reason = "receptor_input_unreadable"
    except ReceptorNotPrepared as exc:
        st.state = StageState.STALE
        if "wanted_box_key" in exc.details:
            st.reason = "box_changed"
            st.changed_params = ["receptor.box"]
        else:
            st.reason = "params_changed"
            from spolia.receptor.prepare import clean_params

            old = prepared[0].get("clean_params") or {}
            st.changed_params = [
                f"receptor.{k}"
                for k, v in clean_params(cfg.receptor).items()
                if isinstance(old, dict) and old.get(k) != v
            ] or ["receptor.pdb"]
    else:
        st.state = StageState.READY
        st.key = str(resolved["receptor_key"])
    return st


def _resolved_receptor(wd: Workdir, cfg: SpoliaConfig) -> dict[str, Any] | None:
    from spolia.core.errors import SpoliaError
    from spolia.receptor.resolve import resolve_receptor

    try:
        return resolve_receptor(wd, cfg)
    except SpoliaError:
        return None


@dataclass
class _Facts:
    """What the later stages would see, computed once from the real helpers.

    Every round of review on this module came from the same mistake: status
    re-derived, in its own approximate way, a decision some command already
    makes, and the two drifted. So the facts come from the helpers the
    commands themselves use -- ``plan_docks`` for which docks a run implies,
    ``DockState.satisfies`` for whether a cached dock answers the current
    --store-poses, ``shortlist_identity`` for whether selection has anything
    to work with -- and the stage statuses below only interpret them.
    """

    receptor: dict[str, Any] | None = None
    #: Every dock the configuration implies, before --shard/--max-fragments.
    full_plan: Any = None
    #: The docks this invocation would actually execute.
    plan: Any = None
    #: dock_key -> DockState, over ``plan``.
    dock_states: dict[str, Any] = field(default_factory=dict)
    #: Poses selection could load, counted the way selection counts them.
    selectable_poses: int = 0
    #: ``shortlist_identity`` over the whole library, or None when selection
    #: has no poses in scope. This *is* select run's own precondition.
    selection: Any = None
    #: The select key the current configuration implies.
    select_key: str | None = None
    spheres_error: str | None = None

    @property
    def receptor_keys(self) -> tuple[str, str]:
        meta = self.receptor or {}
        return str(meta.get("receptor_key")), str(meta.get("box_key"))

    @property
    def shard_is_empty(self) -> bool:
        return bool(self.full_plan and self.full_plan.docks and not self.plan.docks)

    @property
    def docks_satisfied(self) -> int:
        return sum(1 for state in self.dock_states.values() if state.satisfied)


def _unusable_workdir_errors() -> tuple[type[BaseException], ...]:
    from spolia.core.errors import WorkdirDatabaseCorrupt, WorkdirVersionMismatch

    return (WorkdirVersionMismatch, WorkdirDatabaseCorrupt)


#: Errors that mean "this workdir cannot be used", as opposed to "this stage
#: has nothing yet". status swallows the second kind and surfaces the first.
_UNUSABLE_WORKDIR = _unusable_workdir_errors()


def gather(wd: Workdir, cfg: SpoliaConfig, *, preview: bool = False) -> _Facts:
    """Read the workdir once, through the commands' own helpers."""
    facts = _Facts()
    facts.receptor = _resolved_receptor(wd, cfg)
    if facts.receptor is None:
        return facts

    from spolia.core import db
    from spolia.core.errors import InputFormatInvalid, InputUnreadable, InvalidArgument
    from spolia.docking.plan import plan_docks
    from spolia.select.keys import (
        select_key_for,
        shortlist_identity,
        subpockets_file_digest,
    )

    digest_of_file = None
    try:
        digest_of_file = subpockets_file_digest(cfg.select)
    except InvalidArgument:
        facts.spheres_error = "subpockets_file_not_configured"
    except InputUnreadable:
        facts.spheres_error = "subpockets_file_missing"
    except InputFormatInvalid:
        facts.spheres_error = "subpockets_file_invalid"

    rk, bk = facts.receptor_keys
    try:
        facts.full_plan = plan_docks(cfg, wd, receptor_key=rk, box_key=bk)
    except Exception:
        # status never fails: an unreadable manifest is the library stage's
        # problem to report, not this one's.
        return facts
    facts.plan = facts.full_plan.limited(
        shard=cfg.dock.shard, max_fragments=cfg.dock.max_fragments
    )

    try:
        with db.read_transaction(wd.db, preview=preview) as con:
            if con is None:
                return facts
            states = db.dock_pose_counts(
                con, receptor_key=rk, box_key=bk, dock_keys=facts.plan.dock_keys
            )
            facts.dock_states = {
                key: _Satisfaction(state, cfg.dock.store_poses)
                for key, state in states.items()
            }
            facts.selection = shortlist_identity(
                cfg, wd, receptor_key=rk, box_key=bk, con=con, plan=facts.full_plan
            )
    except _UNUSABLE_WORKDIR:
        # Directing the user to dock would just return schema mismatch again.
        raise
    except Exception:
        return facts

    if facts.selection is not None:
        facts.selectable_poses = facts.selection.n_poses
        if facts.spheres_error is None:
            facts.select_key = select_key_for(
                cfg, shortlist_key=facts.selection.key, subpockets_digest=digest_of_file
            )
    return facts


@dataclass(frozen=True, slots=True)
class _Satisfaction:
    """A stored dock, and whether it answers the current request."""

    state: Any
    store_poses: str

    @property
    def satisfied(self) -> bool:
        return bool(self.state.satisfies(self.store_poses))

    @property
    def poses(self) -> int:
        return int(self.state.poses)

    @property
    def status(self) -> str:
        return str(self.state.status)


def _dock_status(
    cfg: SpoliaConfig, facts: _Facts, prepare: StageStatus, receptor: StageStatus
) -> StageStatus:
    """Readiness of ``dock run``: does this invocation have work left?

    The question is deliberately narrow -- it is about the docks this
    invocation would execute, which --shard and --max-fragments bound. Whether
    *selection* can run is a different question, answered by the select stage
    from selection's own precondition.
    """
    st = StageStatus(name="dock")
    if receptor.state is not StageState.READY:
        return st
    if facts.receptor is None:
        st.reason = "receptor_ambiguous"
        return st
    if facts.plan is None:
        return st

    rk, bk = facts.receptor_keys
    expected = len(facts.plan.docks)
    done = facts.docks_satisfied
    st.detail = {
        "library": facts.plan.library,
        "receptor_key": rk,
        "box_key": bk,
        "expected": expected,
        "docked": done,
        "poses": sum(sat.poses for sat in facts.dock_states.values()),
        "poses_selectable": facts.selectable_poses,
    }

    # An empty shard has nothing to dock and so never writes a database:
    # requiring one first left a fresh workdir being told to run it for ever.
    if facts.shard_is_empty:
        st.state = StageState.READY
        st.reason = "no ligand falls in this shard"
        return st
    if expected == 0 or done == 0:
        return st
    if done < expected:
        st.state = StageState.PARTIAL
        st.reason = f"{expected - done} of {expected} ligand(s) not yet docked"
    else:
        st.state = StageState.READY
    return st


def _subpockets_status(
    cfg: SpoliaConfig, receptor: StageStatus, facts: _Facts
) -> StageStatus:
    """Sub-pockets are derived inside ``select``, so the stage is ready as soon
    as the route it is configured to use is available."""
    st = StageStatus(name="subpockets")
    if receptor.state is not StageState.READY:
        return st
    st.detail = {"method": cfg.select.subpockets}
    if facts.spheres_error:
        st.reason = facts.spheres_error
        return st
    st.state = StageState.READY
    return st


def _select_status(cfg: SpoliaConfig, facts: _Facts, wd: Workdir) -> StageStatus:
    """Readiness of ``select run`` for the *current* configuration.

    ``facts.selection`` is select run's own precondition, so this cannot say
    a selection is possible where the command would refuse, nor call a stored
    selection current when the key has moved.
    """
    from spolia.core.errors import StageNotReady

    st = StageStatus(name="select")
    found = wd.selection_files("sets.json")
    st.detail = {"selections": len(found), "poses_selectable": facts.selectable_poses}

    if facts.selection is None:
        # Nothing to select from. Which is a precondition, not staleness.
        st.reason = "no_poses_in_scope"
        return st
    if facts.select_key is None:
        if found:
            st.state = StageState.STALE
            st.reason = "the current configuration's selection key is unknown"
        return st

    st.key = facts.select_key
    try:
        saved = wd.read_selection(facts.select_key, allow_legacy=True)
    except StageNotReady:
        st.state = StageState.FAILED
        st.reason = "invalid_saved_selection"
        return st
    if saved is not None:
        st.state = StageState.READY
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
    if select.state is not StageState.READY or select.key is None:
        st.state = StageState.STALE
        st.reason = "no current selection"
        return st
    wanted_formats = set(cfg.report.format)
    if not cfg.report.include_poses:
        wanted_formats -= {"sdf", "pdb-complex"}
    for path in reversed(manifests):
        try:
            manifest = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        # Compare the shortened form on both sides: the directory name and
        # the --select-key the select stage suggests are both short.
        from spolia.core.hashing import short

        if manifest.get("select_key") != short(select.key):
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


def _no_poses_hint(cfg: SpoliaConfig, facts: _Facts, cmd: str) -> str:
    """Why nothing is selectable, and the command that fixes *all* of it.

    The causes compose: an empty shard and ``--store-poses none`` can both be
    true, and advising only the first left the caller running docking again
    for nothing, because the re-run still kept no poses. So every cause that
    applies is named, and the suggested command carries every flag they need.
    """
    causes: list[str] = []
    flags: list[str] = []

    if facts.shard_is_empty:
        causes.append("this shard holds no ligands, so it produced no poses")
        # Dropping --shard is the single-command route; docking the other
        # shards is the alternative, and is mentioned below.
        flags.append("--shard-less")
    if cfg.dock.store_poses == "none":
        causes.append("--store-poses none keeps no poses to select from")
        flags.append("--store-poses all")
    elif facts.dock_states and not facts.selectable_poses:
        causes.append(
            "the cached docks hold no poses selection can read -- a re-dock "
            "that failed leaves its old rows behind"
        )
    if not causes:
        causes.append("no poses are cached for this library and these dock parameters")

    run_flags = [f for f in flags if f != "--shard-less"]
    tail = (" " + " ".join(run_flags)) if run_flags else ""
    if "--shard-less" in flags and cfg.dock.shard:
        # A shard set in the config cannot be cleared by a flag, so the
        # followable route is to run every shard -- a flag overrides the
        # config -- and the config edit is the alternative. Advising
        # "without --shard" was not a thing the caller could do.
        count = int(cfg.dock.shard.partition("/")[2])
        advice = (
            f"Dock every shard: spolia dock run --shard I/{count}{tail} --json "
            f"for I = 0..{count - 1}; or remove dock.shard from the config and "
            f"run: spolia dock run{tail} --json"
        )
    else:
        advice = f"Re-run docking: spolia dock run{tail} --json"
    return f"{', and '.join(causes)}. {advice}, then: {cmd}"


def collect(
    wd: Workdir,
    cfg: SpoliaConfig,
    *,
    config_path: str | None = None,
    preview: bool = False,
) -> dict[str, Any]:
    """Assemble the full status payload."""
    stages: dict[str, StageStatus] = {
        s["name"]: StageStatus(name=s["name"]) for s in STAGES
    }
    stages["library-import"] = _library_status(wd, cfg)
    stages["library-prepare"] = _prepare_status(wd, cfg, stages["library-import"])

    stages["receptor-prepare"] = _receptor_status(wd, cfg)
    facts = gather(wd, cfg, preview=preview)
    stages["dock"] = _dock_status(
        cfg, facts, stages["library-prepare"], stages["receptor-prepare"]
    )
    stages["subpockets"] = _subpockets_status(cfg, stages["receptor-prepare"], facts)
    if cfg.select.subpockets == "poses" and facts.selection is None:
        stages["subpockets"].state = StageState.MISSING
        stages["subpockets"].reason = "no_poses_in_scope"
    stages["select"] = _select_status(cfg, facts, wd)
    stages["report"] = _report_status(wd, cfg, stages["select"])

    lock = read_lock(wd)
    provided = {
        token
        for s in STAGES
        if stages[s["name"]].state is StageState.READY
        for token in s["provides"]
    }
    # ``poses_cached`` means selection can load poses, which is not the same
    # as the dock stage having finished what it was asked: an empty shard is
    # finished and has none, and a failed re-dock leaves rows selection will
    # not read. The authority is selection's own precondition.
    if facts.selection is None:
        provided.discard("poses_cached")

    next_commands: list[dict[str, str]] = []
    blocked: list[dict[str, str]] = []
    for s in STAGES:
        st = stages[s["name"]]
        if st.state is StageState.READY:
            continue
        unmet = [r for r in s["requires"] if r not in provided]
        cmd = f"spolia {s['command']} --json"
        if (
            s["name"] == "library-prepare"
            and st.detail.get("library") != cfg.library_import.name
        ):
            unmet = []
        if s["name"] == "dock" and facts.plan is not None:
            # Docking may target a different manifest from library prepare.
            # Only unsatisfied docks need a ligand file. Otherwise we would
            # keep recommending a no-op after docking the prepared subset.
            missing = [
                d
                for d in facts.plan.docks
                if not d.prepared
                and (
                    d.dock_key not in facts.dock_states
                    or not facts.dock_states[d.dock_key].satisfied
                )
            ]
            if not missing:
                unmet = [name for name in unmet if name != "ligands_prepared"]
            elif facts.plan.library != stages["library-prepare"].detail["library"]:
                import shlex

                library = shlex.quote(facts.plan.library)
                next_commands.append(
                    {
                        "command": f"spolia library prepare --library {library} --json",
                        "why": f"{len(missing)} ligand(s) needed for docking are missing.",
                    }
                )
                continue
        if (
            s["name"] == "subpockets"
            and st.reason == "no_poses_in_scope"
            and "poses_cached" not in unmet
        ):
            unmet.append("poses_cached")
        if unmet == ["poses_cached"] and stages["dock"].state is StageState.READY:
            # The dock stage is done for what it was asked to do, yet there
            # are no poses to select. Why decides what to advise, so it is
            # read off the facts rather than assumed.
            blocked.append(
                {
                    "stage": s["name"],
                    "reason": "no_poses_cached",
                    "hint": _no_poses_hint(cfg, facts, cmd),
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
        elif s["name"] == "select" and st.reason == "invalid_saved_selection":
            blocked.append(
                {
                    "stage": "select",
                    "reason": st.reason,
                    "hint": "Check spolia select ls --json and restore the saved selection that matches the current key.",
                }
            )
        elif s["name"] == "receptor-prepare" and st.reason == "receptor_ambiguous":
            blocked.append(
                {
                    "stage": s["name"],
                    "reason": st.reason,
                    "hint": "Choose dock.receptor from spolia receptor ls --json.",
                }
            )
        elif s["name"] == "receptor-prepare" and (
            st.reason == "box_not_provided" or not cfg.receptor.box.is_complete
        ):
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
        elif s["name"] == "receptor-prepare" and (
            not cfg.receptor.pdb
            or not Path(cfg.receptor.pdb).expanduser().is_file()
            or st.reason == "receptor_input_unreadable"
        ):
            blocked.append(
                {
                    "stage": s["name"],
                    "reason": st.reason or "pdb_not_configured",
                    "hint": "Ask the human for a readable receptor PDB and templates, then run spolia receptor prepare --json.",
                }
            )
        elif s["name"] == "subpockets" and cfg.select.subpockets == "file":
            blocked.append(
                {
                    "stage": s["name"],
                    "reason": st.reason or "subpockets_file_missing",
                    "hint": "Ask the human for a non-empty select.subpockets_file with finite centers and positive radii, then run spolia subpockets build --json.",
                }
            )
        elif (
            s["name"] == "report"
            and not cfg.report.include_poses
            and set(cfg.report.format) <= {"sdf", "pdb-complex"}
        ):
            blocked.append(
                {
                    "stage": "report",
                    "reason": "no_enabled_report_formats",
                    "hint": "Enable report.include_poses or run spolia report build --format json --json.",
                }
            )
        elif s["name"] == "library-prepare" and st.reason == "manifest_missing":
            blocked.append(
                {
                    "stage": s["name"],
                    "reason": st.reason,
                    "hint": f"Ask the human for the source and run spolia library import --name {st.detail['library']} --input <file.sdf> --json.",
                }
            )
        elif s["name"] == "dock" and (
            facts.plan is None or (facts.plan.docks and not facts.plan.prepared_docks)
        ):
            blocked.append(
                {
                    "stage": "dock",
                    "reason": "library_not_prepared",
                    "hint": "Check dock.library with spolia library ls --json and prepare that library with spolia library prepare --library <name> --json.",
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
        next_commands = [
            {
                "command": "spolia dock status --json",
                "why": (
                    f"A spolia process is running "
                    f"(pid {lock.get('pid')}, {lock.get('command')})."
                ),
            },
        ]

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
