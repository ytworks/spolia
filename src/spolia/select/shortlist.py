"""Shortlist construction.

This is what makes Stage B tractable, and getting it wrong breaks the product
*silently*: the obvious choice -- the globally best-scoring poses -- is
catastrophic, because the top couple of hundred poses in a pocket are nearly
all in the single deepest hot spot. The shortlist would then contain no
candidate at all for the sub-pockets the coverage objective exists to fill, and
the objective becomes unsatisfiable while still returning a plausible-looking
answer.

So the shortlist is built per sub-pocket, which guarantees representation
everywhere by construction.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spolia.geometry import Pose


@dataclass(slots=True)
class ShortlistStats:
    poses_considered: int = 0
    rejected_by_filter: dict[str, int] = field(default_factory=dict)
    collapsed_duplicate_modes: int = 0
    capped_per_fragment: int = 0
    per_subpocket_kept: dict[int, int] = field(default_factory=dict)
    unlabelled_kept: int = 0
    selected: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "poses_considered": self.poses_considered,
            "rejected_by_filter": self.rejected_by_filter,
            "collapsed_duplicate_modes": self.collapsed_duplicate_modes,
            "capped_per_fragment": self.capped_per_fragment,
            "per_subpocket_kept": {str(k): v for k, v in self.per_subpocket_kept.items()},
            "unlabelled_kept": self.unlabelled_kept,
            "selected": self.selected,
        }


def collapse_duplicate_modes(
    poses: list[Pose], *, centroid_tol: float = 1.5, rmsd_tol: float = 1.0
) -> tuple[list[Pose], int]:
    """Drop poses of the same fragment that are the same hypothesis twice.

    Vina's ``min_rmsd`` is computed on its own terms and still leaves near
    duplicates in practice. Collapsing them typically turns 9 retained modes
    into 4-6 real ones, which shrinks the search space for free.
    """
    by_fragment: dict[str, list[Pose]] = defaultdict(list)
    for p in poses:
        by_fragment[p.fragment_id].append(p)

    kept: list[Pose] = []
    dropped = 0
    for group in by_fragment.values():
        # Best first, so the survivor of a duplicate pair is the better pose.
        group.sort(key=lambda p: (p.inter, p.mode_index))
        chosen: list[Pose] = []
        for cand in group:
            duplicate = False
            for seen in chosen:
                if float(np.linalg.norm(cand.centroid - seen.centroid)) > centroid_tol:
                    continue
                if _heavy_rmsd(cand, seen) <= rmsd_tol:
                    duplicate = True
                    break
            if duplicate:
                dropped += 1
            else:
                chosen.append(cand)
        kept.extend(chosen)
    return kept, dropped


def _heavy_rmsd(a: Pose, b: Pose) -> float:
    """RMSD in stored atom order; the same fragment has the same ordering."""
    if a.heavy_coords.shape != b.heavy_coords.shape:
        return float("inf")
    diff = a.heavy_coords.astype(np.float64) - b.heavy_coords.astype(np.float64)
    return float(np.sqrt((diff**2).sum(axis=1).mean()))


def build(
    poses: list[Pose],
    *,
    admissible: Any,
    per_subpocket: int,
    max_poses_per_fragment: int,
    shortlist_size: int,
    n_subpockets: int,
    collapse: bool = True,
) -> tuple[list[Pose], ShortlistStats]:
    """Select shortlist candidates, bucketed by sub-pocket.

    ``admissible(pose_index) -> reason | None`` applies the pose-level hard
    filters. Ordering is deterministic and, critically, **sub-pocket first**:
    index locality then means geometric locality, which is what makes the
    integer rank axis learnable for a sampler instead of arbitrary.
    """
    stats = ShortlistStats(poses_considered=len(poses))

    surviving: list[Pose] = []
    for idx, pose in enumerate(poses):
        reason = admissible(idx)
        if reason is not None:
            rule = reason.split(":", 1)[0]
            stats.rejected_by_filter[rule] = stats.rejected_by_filter.get(rule, 0) + 1
            continue
        surviving.append(pose)

    if collapse:
        surviving, dropped = collapse_duplicate_modes(surviving)
        stats.collapsed_duplicate_modes = dropped

    buckets: dict[int, list[Pose]] = defaultdict(list)
    for pose in surviving:
        buckets[pose.subpocket].append(pose)

    selected: list[Pose] = []
    for label in sorted(buckets):
        group = buckets[label]
        # Deterministic: quality desc, then stable identifiers.
        group.sort(key=lambda p: (-p.quality, p.fragment_id, p.mode_index))
        seen_fragment: dict[str, int] = defaultdict(int)
        kept = 0
        budget = per_subpocket if label >= 0 else max(1, per_subpocket // 2)
        for pose in group:
            if kept >= budget:
                break
            # One promiscuous fragment must not own a whole bucket.
            if seen_fragment[pose.fragment_id] >= max_poses_per_fragment:
                stats.capped_per_fragment += 1
                continue
            seen_fragment[pose.fragment_id] += 1
            selected.append(pose)
            kept += 1
        if label >= 0:
            stats.per_subpocket_kept[label] = kept
        else:
            stats.unlabelled_kept = kept

    # Sub-pocket first, quality second: index locality == geometric locality.
    selected.sort(key=lambda p: (p.subpocket, -p.quality, p.fragment_id, p.mode_index))
    if len(selected) > shortlist_size:
        selected = _trim_evenly(selected, shortlist_size)
    stats.selected = len(selected)
    return selected, stats


def _trim_evenly(poses: list[Pose], limit: int) -> list[Pose]:
    """Trim to ``limit`` while keeping every sub-pocket represented.

    Trimming by global quality would reintroduce exactly the hot-spot bias the
    buckets exist to prevent, so each bucket gives up its worst poses instead.
    """
    buckets: dict[int, list[Pose]] = defaultdict(list)
    for p in poses:
        buckets[p.subpocket].append(p)
    order = sorted(buckets)
    out: list[Pose] = []
    depth = 0
    while len(out) < limit:
        added = False
        for label in order:
            if depth < len(buckets[label]) and len(out) < limit:
                out.append(buckets[label][depth])
                added = True
        if not added:
            break
        depth += 1
    out.sort(key=lambda p: (p.subpocket, -p.quality, p.fragment_id, p.mode_index))
    return out


def group_by_subpocket(poses: list[Pose]) -> dict[int, list[int]]:
    """Shortlist indices grouped by sub-pocket label."""
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, pose in enumerate(poses):
        groups[pose.subpocket].append(idx)
    return dict(groups)


def alternatives_by_fragment(poses: list[Pose]) -> dict[int, list[int]]:
    """For each shortlist index, the indices of that fragment's other poses.

    Used by the coordinate-ascent polish, which re-chooses a slot's pose
    without changing which fragment occupies it.
    """
    by_fragment: dict[str, list[int]] = defaultdict(list)
    for idx, pose in enumerate(poses):
        by_fragment[pose.fragment_id].append(idx)
    return {idx: by_fragment[pose.fragment_id] for idx, pose in enumerate(poses)}
