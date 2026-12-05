"""Stage B orchestration: cached poses in, ranked fragment sets out.

No docking happens here. Everything is arithmetic over the pose cache, which
is what lets a scoring weight or ``--set-size`` change re-run in seconds
instead of hours.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from spolia.config.models import SelectConfig, SpoliaConfig
from spolia.core import db
from spolia.geometry import Grid, PairIndex, Pose, heavy_from_pose_row
from spolia.scoring import SetScorer
from spolia.select import shortlist as sl
from spolia.select.search import SearchResult, compare_against_random, run_search
from spolia.select.space import (
    DEFAULT_BRUTEFORCE_BUDGET,
    build_space,
    choose_sampler,
)
from spolia.subpockets import Subpockets, from_file, from_poses, from_receptor

#: Exit-vector geometry for the bridgeability graph (Angstrom).
LINK_MIN, LINK_MAX = 3.0, 6.0


@dataclass(slots=True)
class SelectOutcome:
    poses_loaded: int
    subpockets: Subpockets
    shortlist: list[Pose]
    shortlist_stats: sl.ShortlistStats
    pairs: PairIndex
    scorer: SetScorer
    space_description: dict[str, Any]
    search: SearchResult
    comparison: dict[str, Any] | None = None
    warnings: list[dict[str, str]] = field(default_factory=list)


def load_poses(
    con: Any,
    *,
    receptor_key: str,
    box_key: str,
    limit: int = 0,
    dock_keys: Collection[str] | None = None,
) -> list[Pose]:
    """Materialize cached poses with heavy-atom geometry.

    Heavy atoms are recovered by PDBQT atom type, not array length: the stored
    array includes polar hydrogens because Meeko merges only non-polar ones.
    """
    out: list[Pose] = []
    for row in db.load_poses(
        con, receptor_key=receptor_key, box_key=box_key, dock_keys=dock_keys
    ):
        heavy = heavy_from_pose_row(row)
        if heavy.size == 0:
            continue
        centroid = heavy.mean(axis=0).astype(np.float32)
        out.append(
            Pose(
                pose_uid=len(out),
                dock_key=row["dock_key"],
                fragment_id=row["fragment_id"],
                mode_index=int(row["mode_index"]),
                inter=float(row["inter"]),
                total=float(row["total"]),
                vinardo=row["vinardo"],
                heavy_coords=heavy,
                centroid=centroid,
                radius_max=float(row["radius_max"]),
                in_pocket=float(row["in_pocket"] or 0.0),
            )
        )
        if limit and len(out) >= limit:
            break
    return out


def receptor_heavy_atoms(pdbqt: Path) -> np.ndarray:
    """Heavy-atom coordinates of the prepared receptor."""
    coords: list[tuple[float, float, float]] = []
    for line in pdbqt.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom_type = line[77:79].strip() or line[76:78].strip() or "C"
        if atom_type in {"H", "HD", "HS"}:
            continue
        try:
            coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError:
            continue
    return np.asarray(coords, dtype=np.float64) if coords else np.empty((0, 3))


def build_subpockets(
    cfg: SelectConfig,
    *,
    poses: list[Pose],
    receptor_pdbqt: Path | None,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> Subpockets:
    """Pick a sub-pocket route, preferring the non-circular one."""
    if cfg.subpockets == "file":
        if not cfg.subpockets_file:
            from spolia.core.errors import InvalidArgument

            raise InvalidArgument(
                "--subpockets file needs --subpockets-file <path>.",
                details={"subpockets": "file"},
            )
        return from_file(Path(cfg.subpockets_file))
    if cfg.subpockets == "receptor" and receptor_pdbqt is not None:
        found = from_receptor(
            receptor_heavy=receptor_heavy_atoms(receptor_pdbqt),
            center=center,
            size=size,
            pitch=cfg.voxel_spacing,
        )
        if found.count:
            return found
        # Fall through rather than returning an empty decomposition.
    return from_poses(poses)


def bridgeable_pairs(
    poses: list[Pose], receptor_heavy: np.ndarray, *, blocked_clearance: float = 2.5
) -> set[tuple[int, int]]:
    """Pose pairs a short linker could plausibly join.

    Uses heavy-atom proximity as a proxy for exit vectors, plus the check most
    tools omit and which matters more than the distance: whether the straight
    path between them is **blocked by the receptor**. Two groups pointing at
    each other through a wall of protein are not linkable.
    """
    out: set[tuple[int, int]] = set()
    n = len(poses)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = poses[i], poses[j]
            if a.fragment_id == b.fragment_id:
                continue
            gap = float(np.linalg.norm(a.centroid - b.centroid))
            if gap > a.radius_max + b.radius_max + LINK_MAX:
                continue
            pair = _closest_pair(a.heavy_coords, b.heavy_coords)
            if pair is None:
                continue
            dist, pa, pb = pair
            if not (LINK_MIN <= dist <= LINK_MAX):
                continue
            if _path_blocked(pa, pb, receptor_heavy, clearance=blocked_clearance):
                continue
            out.add((i, j))
    return out


def _closest_pair(
    a: np.ndarray, b: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray] | None:
    if a.size == 0 or b.size == 0:
        return None
    diff = a[:, None, :].astype(np.float64) - b[None, :, :].astype(np.float64)
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    flat = int(np.argmin(d2))
    i, j = divmod(flat, d2.shape[1])
    return float(np.sqrt(d2[i, j])), a[i].astype(np.float64), b[j].astype(np.float64)


def _path_blocked(
    start: np.ndarray,
    end: np.ndarray,
    receptor_heavy: np.ndarray,
    *,
    clearance: float,
    step: float = 0.5,
) -> bool:
    if receptor_heavy.size == 0:
        return False
    length = float(np.linalg.norm(end - start))
    n = max(2, int(length / step))
    samples = start + np.linspace(0.0, 1.0, n)[:, None] * (end - start)
    diff = samples[:, None, :] - receptor_heavy[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    return bool(np.sqrt(d2.min()) < clearance)


def run(
    config: SpoliaConfig,
    *,
    con: Any,
    receptor_key: str,
    box_key: str,
    receptor_pdbqt: Path | None,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    compare: bool = False,
    bruteforce_budget: int = DEFAULT_BRUTEFORCE_BUDGET,
    storage: str | None = None,
    study_name: str | None = None,
    dock_keys: Collection[str] | None = None,
    check: Callable[[int], None] | None = None,
) -> SelectOutcome:
    """Run Stage B end to end.

    ``dock_keys`` restricts the candidate poses to the docks the caller asked
    for. Without it every pose stored for the receptor and box is a candidate,
    including fragments from another library and poses computed under other
    dock parameters.
    """
    from spolia.core.errors import NoFeasibleSet, NoPosesInPocket, PosesNotCached

    cfg = config.select
    poses = load_poses(
        con, receptor_key=receptor_key, box_key=box_key, dock_keys=dock_keys
    )
    if not poses:
        raise PosesNotCached(
            "No cached poses for this receptor and box.",
            details={"receptor_key": receptor_key, "box_key": box_key},
        )

    subpockets = build_subpockets(
        cfg,
        poses=poses,
        receptor_pdbqt=receptor_pdbqt,
        center=center,
        size=size,
    )
    subpockets.label_all(poses)

    grid = Grid.for_box(center, size, pitch=cfg.voxel_spacing)
    receptor_heavy = (
        receptor_heavy_atoms(receptor_pdbqt)
        if receptor_pdbqt is not None
        else np.empty((0, 3))
    )

    # A scorer over all poses first, purely so the pose-level filters and the
    # quality values exist before the shortlist is built.
    prelim = SetScorer(
        poses,
        PairIndex([], clash_cutoff=cfg.constraints.clash_cutoff),
        score=cfg.score,
        constraints=cfg.constraints,
        mode=cfg.mode,
        n_subpockets=subpockets.count,
        set_size=cfg.set_size,
    )
    candidates, stats = sl.build(
        poses,
        admissible=prelim.pose_is_admissible,
        per_subpocket=cfg.per_subpocket,
        max_poses_per_fragment=cfg.max_poses_per_fragment,
        shortlist_size=cfg.shortlist_size,
        n_subpockets=subpockets.count,
    )
    if not candidates:
        raise NoPosesInPocket(
            "Every pose was rejected by the pose-level filters.",
            details={
                "poses_considered": stats.poses_considered,
                "rejected_by_filter": stats.rejected_by_filter,
            },
        )

    pairs = PairIndex(
        candidates,
        clash_cutoff=cfg.constraints.clash_cutoff,
        contact_lo=cfg.constraints.contact_lo,
        contact_hi=cfg.constraints.contact_hi,
        max_clashes=cfg.constraints.max_clashes,
        grid=grid,
    )
    masks = (
        [grid.dilated_mask(p.heavy_coords, 1.8) for p in candidates]
        if cfg.score.voxel_coverage_weight > 0
        else None
    )
    bridge = (
        bridgeable_pairs(candidates, receptor_heavy)
        if cfg.constraints.linkable != "off"
        else set()
    )
    scorer = SetScorer(
        candidates,
        pairs,
        score=cfg.score,
        constraints=cfg.constraints,
        mode=cfg.mode,
        # Coverage is scored against the sub-pockets that are reachable, so a
        # set cannot be marked incomplete for failing to fill an empty lobe.
        n_subpockets=subpockets.occupied(candidates),
        set_size=cfg.set_size,
        voxel_masks=masks,
        pocket_voxels=grid.n_voxels,
        bridgeable=bridge,
    )

    space = build_space(
        candidates,
        set_size=cfg.set_size,
        exclusive=cfg.constraints.subpocket_exclusive,
        per_subpocket=cfg.per_subpocket,
    )
    warnings_out: list[dict[str, str]] = []
    occupied = subpockets.occupied(candidates)
    if space.is_empty:
        raise NoFeasibleSet(
            f"No set of {cfg.set_size} poses can be formed from the shortlist.",
            details={
                "shortlist": len(candidates),
                "set_size": cfg.set_size,
                "subpockets": subpockets.count,
                "max_feasible_k": max(0, min(len(candidates), subpockets.count)),
            },
        )
    # ``occupied`` counts sub-pockets that actually hold a shortlist candidate,
    # not the number the decomposition found: five lobes with poses in only two
    # of them cannot support an exclusive 3-set, and reporting 5 would hide the
    # reason the encoding fell back to a pooled search.
    if occupied <= 1:
        warnings_out.append(
            {
                "code": "SUBPOCKETS_NOT_RESOLVED",
                "message": (
                    f"Only {occupied} sub-pocket holds shortlisted poses "
                    f"({subpockets.method} route, {subpockets.count} found), so "
                    f"the coverage term cannot distinguish between sets and the "
                    f"shortlist is drawn from a single region."
                ),
                "hint": (
                    "Use --subpockets receptor, which decomposes the cavity "
                    "independently of the scoring function and resolves more "
                    "regions than clustering pose hot spots does. Raise "
                    "--per-subpocket so one region still offers enough "
                    "non-clashing candidates, or lower --set-size."
                ),
            }
        )
    if cfg.constraints.subpocket_exclusive and occupied < cfg.set_size:
        warnings_out.append(
            {
                "code": "FEWER_SUBPOCKETS_THAN_SET_SIZE",
                "message": (
                    f"{subpockets.count} sub-pocket(s) were found but only "
                    f"{occupied} of them hold any shortlisted pose, while "
                    f"--set-size is {cfg.set_size}. Sub-pocket exclusivity "
                    f"could not be enforced, so the shortlist was pooled and "
                    f"two fragments may share a sub-pocket."
                ),
                "hint": (
                    "Lower --set-size to the number of sub-pockets, pass "
                    "--no-subpocket-exclusive to allow several fragments per "
                    "sub-pocket, or supply your own regions with "
                    "--subpockets file --subpockets-file <spheres.json>."
                ),
            }
        )

    # Answer feasibility before optimality. Without this the search burns its
    # whole budget only to report that nothing was feasible -- measured at 64
    # seconds for k=8 on the fixture, versus well under a second here.
    feasible_k, witness = scorer.largest_feasible(
        list(range(len(candidates))), cfg.set_size
    )
    if 0 <= feasible_k < cfg.set_size:
        raise NoFeasibleSet(
            f"The hard constraints admit at most {feasible_k} fragment(s), but "
            f"--set-size is {cfg.set_size}.",
            details={
                "shortlist": len(candidates),
                "set_size": cfg.set_size,
                "max_feasible_k": feasible_k,
                "proof": "exhaustive over the conflict graph",
                "largest_feasible_example": [candidates[i].fragment_id for i in witness],
                "subpockets_found": subpockets.count,
                "subpockets_occupied": occupied,
            },
        )

    sampler, reason = choose_sampler(
        space,
        requested=cfg.sampler,
        budget=bruteforce_budget,
    )
    search = run_search(
        scorer,
        space,
        sampler=sampler,
        sampler_reason=reason,
        seed=config.project.seed,
        trials=cfg.trials,
        top_k=cfg.top_k,
        diversity_jaccard=cfg.diversity_jaccard,
        storage=storage,
        study_name=study_name,
        check=check,
    )
    warnings_out.extend(search.warnings)

    comparison = None
    if compare:
        primary = "tpe" if sampler in {"bruteforce", "auto"} else sampler
        comparison = compare_against_random(
            scorer,
            space,
            seed=config.project.seed,
            trials=cfg.trials,
            top_k=cfg.top_k,
            diversity_jaccard=cfg.diversity_jaccard,
            primary=primary,
        )
        if (extra := comparison.get("warning")) is not None:
            warnings_out.append(extra)

    if not search.top:
        raise NoFeasibleSet(
            f"No feasible set of {cfg.set_size} fragments was found.",
            details={
                "shortlist": len(candidates),
                "space_size": space.size,
                "trials": search.trials,
                "infeasible_trials": search.infeasible_trials,
                "max_feasible_k": _largest_feasible_k(scorer, candidates, cfg.set_size),
            },
        )

    return SelectOutcome(
        poses_loaded=len(poses),
        subpockets=subpockets,
        shortlist=candidates,
        shortlist_stats=stats,
        pairs=pairs,
        scorer=scorer,
        space_description=space.describe(),
        search=search,
        comparison=comparison,
        warnings=warnings_out,
    )


def _largest_feasible_k(scorer: SetScorer, candidates: list[Pose], wanted: int) -> int:
    """Largest set the hard constraints actually admit.

    Returned in the error so the CLI can say "3 is impossible but 2 works"
    rather than just "no solution", which is the worst answer for a caller.
    """
    members: list[int] = []
    order = sorted(range(len(candidates)), key=lambda i: -scorer.quality[i])
    for i in order:
        if scorer.pose_is_admissible(i) is not None:
            continue
        if scorer.feasible(members, i):
            members.append(i)
        if len(members) >= wanted:
            break
    return len(members)


def write_results(
    path: Path, outcome: SelectOutcome, *, top_k: int, library: str | None = None
) -> None:
    """Persist the ranked sets next to the study.

    ``library`` travels with the result because the report needs the library
    the selection was actually about: reading the configured import name
    instead reported ``default`` for a selection over another library, and
    looked up the SMILES in the wrong manifest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "library": library,
        "search": outcome.search.describe(),
        "space": outcome.space_description,
        "subpockets": {
            **outcome.subpockets.to_dict(),
            "occupied": outcome.subpockets.occupied(outcome.shortlist),
            "pose_counts": {
                str(k): v
                for k, v in sorted(
                    outcome.subpockets.labelled_counts(outcome.shortlist).items()
                )
            },
        },
        "shortlist": outcome.shortlist_stats.to_dict(),
        "pair_pipeline": outcome.pairs.stats,
        "sets": [s.to_dict(outcome.shortlist) for s in outcome.search.top[:top_k]],
        "comparison": outcome.comparison,
        "warnings": outcome.warnings,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
