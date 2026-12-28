"""The selection cache key, computed in one place.

Three callers need the same answer:

* ``select run`` decides whether to recompute;
* ``report build`` decides which selection to describe -- falling back to the
  newest ``sets.json`` on disk reported a different selection than the one the
  current configuration would produce;
* ``status`` decides whether the select and report stages are done, which can
  only be answered against the current configuration rather than against the
  existence of any result at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from spolia.config.models import SelectConfig, SpoliaConfig
from spolia.core.paths import Workdir

if TYPE_CHECKING:
    from spolia.docking.plan import DockPlan
    from spolia.spheres import Spheres


class ShortlistIdentity(NamedTuple):
    key: str
    n_poses: int
    n_docks: int
    plan: DockPlan
    generations: dict[str, tuple[str | None, float]]


def shortlist_identity(
    cfg: SpoliaConfig,
    wd: Workdir,
    *,
    receptor_key: str,
    box_key: str,
    con: Any,
    plan: DockPlan | None = None,
) -> ShortlistIdentity | None:
    """Identify the stored portion of this plan within the caller's snapshot."""
    from spolia.core import db
    from spolia.core.hashing import digest
    from spolia.docking.plan import plan_docks

    if plan is None:
        plan = plan_docks(cfg, wd, receptor_key=receptor_key, box_key=box_key)
    modes = db.stored_modes(
        con, receptor_key=receptor_key, box_key=box_key, dock_keys=plan.dock_keys
    )
    if not modes:
        return None
    key = digest("poseset.v3", receptor_key, box_key, plan.identity(), modes)
    generations = {dk: (run, created) for dk, _, run, created in modes}
    return ShortlistIdentity(
        key,
        sum(1 + ids.count(",") for _, ids, _, _ in modes),
        len(modes),
        plan,
        generations,
    )


def configured_spheres(cfg: SelectConfig) -> Spheres | None:
    """Validate and hash the same bytes that will define the regions."""
    from spolia.core.errors import InvalidArgument

    if cfg.subpockets != "file":
        return None
    if not cfg.subpockets_file:
        raise InvalidArgument(
            "--subpockets file needs --subpockets-file <path>.",
            details={"subpockets": cfg.subpockets},
            hint=(
                "Pass the sphere definitions with: spolia select run "
                "--subpockets file --subpockets-file <path.json> --json"
            ),
        )
    from spolia.spheres import read_spheres

    try:
        path = Path(cfg.subpockets_file).expanduser()
    except RuntimeError as exc:
        from spolia.core.errors import InputUnreadable

        raise InputUnreadable(
            "Cannot resolve the sub-pocket file path.",
            details={"path": cfg.subpockets_file},
        ) from exc
    return read_spheres(path)


def subpockets_file_digest(cfg: SelectConfig) -> str | None:
    spheres = configured_spheres(cfg)
    return spheres.digest if spheres is not None else None


def select_key_for(
    cfg: SpoliaConfig,
    *,
    shortlist_key: str,
    subpockets_digest: str | None,
) -> str:
    from spolia.core.hashing import select_key
    from spolia.core.provenance import package_version

    sel = cfg.select
    return select_key(
        shortlist_key=shortlist_key,
        score_params=sel.score.model_dump(),
        set_size=sel.set_size,
        constraints=sel.constraints.model_dump(),
        mode=sel.mode,
        sampler=sel.sampler,
        sampler_params={
            "selection_version": 4,
            "compare": sel.compare,
            "n_startup_trials": sel.n_startup_trials,
            "trials": sel.trials,
            "bruteforce_budget": sel.bruteforce_budget,
            "per_subpocket": sel.per_subpocket,
            "shortlist_size": sel.shortlist_size,
            "max_poses_per_fragment": sel.max_poses_per_fragment,
            "subpockets": sel.subpockets,
            "subpockets_digest": subpockets_digest,
            "voxel_spacing": sel.voxel_spacing,
            "min_blocked_rays": sel.min_blocked_rays,
            "max_pockets": sel.max_pockets if sel.subpockets == "receptor" else None,
            "top_k": sel.top_k,
            "diversity_jaccard": sel.diversity_jaccard,
        },
        seed=cfg.project.seed,
        tool_versions={}
        if cfg.project.ignore_tool_versions
        else {"optuna": package_version("optuna") or "unknown"},
    )
