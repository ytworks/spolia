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

from typing import Any

from spolia.config.models import SpoliaConfig
from spolia.core.paths import Workdir


def shortlist_identity(
    cfg: SpoliaConfig,
    wd: Workdir,
    *,
    receptor_key: str,
    box_key: str,
    con: Any,
) -> tuple[str, int, int, Any] | None:
    """``(shortlist_key, n_poses, n_docks, plan)`` or None when nothing is in scope."""
    from spolia.core import db
    from spolia.core.hashing import digest
    from spolia.docking.plan import plan_docks

    plan = plan_docks(cfg, wd, receptor_key=receptor_key, box_key=box_key)
    scope = plan.dock_keys
    n_poses = db.count_poses(
        con, receptor_key=receptor_key, box_key=box_key, dock_keys=scope
    )
    if n_poses == 0:
        return None
    n_docks = db.count_docks(
        con, receptor_key=receptor_key, box_key=box_key, status="ok", dock_keys=scope
    )
    key = digest("poseset.v1", receptor_key, box_key, n_poses, n_docks, plan.identity())
    return key, n_poses, n_docks, plan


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
            "trials": sel.trials,
            "bruteforce_budget": sel.bruteforce_budget,
            "per_subpocket": sel.per_subpocket,
            "shortlist_size": sel.shortlist_size,
            "max_poses_per_fragment": sel.max_poses_per_fragment,
            "subpockets": sel.subpockets,
            "subpockets_digest": subpockets_digest,
            "voxel_spacing": sel.voxel_spacing,
            "top_k": sel.top_k,
            "diversity_jaccard": sel.diversity_jaccard,
        },
        seed=cfg.project.seed,
        tool_versions={"optuna": package_version("optuna") or "unknown"},
    )
