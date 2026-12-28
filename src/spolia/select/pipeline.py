"""Stage B orchestration: cached poses in, ranked fragment sets out.

No docking happens here. Everything is arithmetic over the pose cache, which
is what lets a scoring weight or ``--set-size`` change re-run in seconds
instead of hours.
"""

from __future__ import annotations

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
from spolia.spheres import Spheres
from spolia.subpockets import (
    Cavity,
    Subpockets,
    from_file,
    from_poses,
    from_receptor,
    from_spheres,
    receptor_cavity,
)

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
    receptor_heavy: np.ndarray | None = None,
    spheres: Spheres | None = None,
) -> Subpockets:
    """Use exactly the requested route, even when it finds no regions."""
    if cfg.subpockets == "file":
        if spheres is not None:
            return from_spheres(spheres)
        if not cfg.subpockets_file:
            from spolia.core.errors import InvalidArgument

            raise InvalidArgument(
                "--subpockets file needs --subpockets-file <path>.",
                details={"subpockets": "file"},
            )
        return from_file(Path(cfg.subpockets_file).expanduser())
    if cfg.subpockets == "receptor":
        if receptor_heavy is None:
            receptor_heavy = (
                receptor_heavy_atoms(receptor_pdbqt)
                if receptor_pdbqt is not None
                else np.empty((0, 3))
            )
        return from_receptor(
            receptor_heavy=receptor_heavy,
            center=center,
            size=size,
            pitch=cfg.voxel_spacing,
            min_blocked_rays=cfg.min_blocked_rays,
            max_pockets=cfg.max_pockets,
        )
    return from_poses(poses)


def _coverage_masks(
    grid: Grid, cavity: Subpockets | Cavity, poses: list[Pose]
) -> tuple[list[np.ndarray], int]:
    """Pack every cavity voxel in grid order, independent of the labels."""
    indices = cavity.indices
    if not indices.size:
        return [], 0
    masks = []
    for pose in poses:
        full = grid.dilated_mask(pose.heavy_coords, 1.8)
        masks.append(np.packbits(np.unpackbits(full)[indices]))
    return masks, int(indices.size)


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
            # The nearest atoms may be too close or blocked while another
            # pair offers an unobstructed route within the allowed distance.
            left, right = a.heavy_coords.astype(float), b.heavy_coords.astype(float)
            delta = left[:, None, :] - right[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", delta, delta)
            rows, cols = np.nonzero((d2 >= LINK_MIN**2) & (d2 <= LINK_MAX**2))
            for index in np.argsort(d2[rows, cols]):
                if not _path_blocked(
                    left[rows[index]],
                    right[cols[index]],
                    receptor_heavy,
                    clearance=blocked_clearance,
                ):
                    out.add((i, j))
                    break
    return out


def _path_blocked(
    start: np.ndarray,
    end: np.ndarray,
    receptor_heavy: np.ndarray,
    *,
    clearance: float,
) -> bool:
    """Check the linker interior by exact point-to-segment distances.

    The first and last Angstrom lie within the endpoint atoms. A receptor
    contact at one of those atoms need not obstruct the intervening space.
    """
    if receptor_heavy.size == 0:
        return False
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length <= 2.0:
        return False
    direction = axis / length
    relative = receptor_heavy - start
    distances = np.einsum("ij,j->i", relative, direction)
    closest = distances.clip(1.0, length - 1.0)
    diff = relative - closest[:, None] * direction
    return bool(np.any(np.einsum("ij,ij->i", diff, diff) < clearance**2))


def build_shortlist(
    config: SpoliaConfig,
    poses: list[Pose],
    subpockets: Subpockets,
) -> tuple[list[Pose], sl.ShortlistStats]:
    """Score the eligible pose population before applying shortlist budgets."""
    cfg = config.select
    # A scorer over all poses first, purely so the pose-level filters and the
    # quality values exist before the shortlist is built.
    prelim = SetScorer(
        poses,
        PairIndex([], clash_cutoff=cfg.constraints.clash_cutoff),
        score=cfg.score,
        score_fn=config.dock.score_fn,
        constraints=cfg.constraints,
        mode=cfg.mode,
        n_subpockets=subpockets.count,
        set_size=cfg.set_size,
    )
    return sl.build(
        poses,
        admissible=prelim.pose_is_admissible,
        per_subpocket=cfg.per_subpocket,
        max_poses_per_fragment=cfg.max_poses_per_fragment,
        shortlist_size=cfg.shortlist_size,
        n_subpockets=subpockets.count,
    )


def run(
    config: SpoliaConfig,
    *,
    con: Any = None,
    poses: list[Pose] | None = None,
    spheres: Spheres | None = None,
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
    from spolia.core.errors import (
        NoFeasibleSet,
        NoPosesInPocket,
        NoSubpockets,
        PosesNotCached,
    )

    cfg = config.select
    # CLI callers materialize the same snapshot that supplied the cache key
    # and release the reader before geometry and search begin.
    if poses is None:
        poses = load_poses(
            con, receptor_key=receptor_key, box_key=box_key, dock_keys=dock_keys
        )
    if not poses:
        raise PosesNotCached(
            "No cached poses for this receptor and box.",
            details={"receptor_key": receptor_key, "box_key": box_key},
        )

    grid = Grid.for_box(center, size, pitch=cfg.voxel_spacing)
    receptor_heavy = (
        receptor_heavy_atoms(receptor_pdbqt)
        if receptor_pdbqt is not None
        else np.empty((0, 3))
    )
    subpockets = build_subpockets(
        cfg,
        poses=poses,
        receptor_pdbqt=receptor_pdbqt,
        spheres=spheres,
        receptor_heavy=receptor_heavy,
        center=center,
        size=size,
    )
    # The choice of labels should never change what voxel coverage measures.
    cavity = (
        subpockets
        if cfg.subpockets == "receptor"
        else receptor_cavity(
            receptor_heavy=receptor_heavy,
            center=center,
            size=size,
            pitch=grid.pitch,
            min_blocked_rays=cfg.min_blocked_rays,
        )
    )
    warnings_out: list[dict[str, str]] = []
    if not cavity.count:
        if cfg.subpockets == "receptor" or cfg.score.voxel_coverage_weight > 0:
            raise NoSubpockets(
                "No buried receptor cavity was found inside the box.",
                details={"subpockets": cfg.subpockets, "cavity": cavity.params},
            )
        warnings_out.append(
            {
                "code": "VOXEL_COVERAGE_UNAVAILABLE",
                "message": "No receptor cavity was found. Voxel coverage is null.",
                "hint": "Ask the human to verify the receptor and docking box.",
            }
        )
    subpockets.label_all(poses)

    candidates, stats = build_shortlist(config, poses, subpockets)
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
    masks, pocket_voxels = _coverage_masks(grid, cavity, candidates)
    bridge = (
        bridgeable_pairs(candidates, receptor_heavy)
        if cfg.constraints.linkable != "off"
        else set()
    )
    occupied = subpockets.occupied(candidates)
    scorer = SetScorer(
        candidates,
        pairs,
        score=cfg.score,
        score_fn=config.dock.score_fn,
        # A rank over the shortlist would change the reference population.
        use_precomputed_quality=True,
        constraints=cfg.constraints,
        mode=cfg.mode,
        n_subpockets=subpockets.count,
        occupied_subpockets=occupied,
        set_size=cfg.set_size,
        voxel_masks=masks,
        pocket_voxels=pocket_voxels,
        bridgeable=bridge,
    )

    space = build_space(
        candidates,
        set_size=cfg.set_size,
        exclusive=cfg.constraints.subpocket_exclusive,
        per_subpocket=cfg.per_subpocket,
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
                "proof": "exhaustive over the shortlist under all hard constraints",
                "largest_feasible_example": [candidates[i].fragment_id for i in witness],
                "subpockets_found": subpockets.count,
                "subpockets_occupied": occupied,
            },
        )
    if space.is_empty:
        raise NoFeasibleSet(
            f"No set of {cfg.set_size} poses can be formed from the shortlist.",
            details={
                "shortlist": len(candidates),
                "set_size": cfg.set_size,
                "subpockets": subpockets.count,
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
        n_startup_trials=cfg.n_startup_trials,
        top_k=cfg.top_k,
        diversity_jaccard=cfg.diversity_jaccard,
        storage=storage,
        study_name=study_name,
        check=check,
    )
    warnings_out.extend(search.warnings)

    comparison = None
    if compare:
        comparison = compare_against_random(
            scorer,
            space,
            seed=config.project.seed,
            trials=cfg.trials,
            n_startup_trials=cfg.n_startup_trials,
            top_k=cfg.top_k,
            diversity_jaccard=cfg.diversity_jaccard,
            check=check,
            completed=search.trials,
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
                **({"max_feasible_k": feasible_k} if feasible_k >= 0 else {}),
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


def write_results(
    path: Path,
    outcome: SelectOutcome,
    *,
    select_key: str,
    top_k: int,
    library: str,
    receptor_key: str,
    box_key: str,
    dock_generations: dict[str, tuple[str | None, float]],
) -> dict[str, Any]:
    """Persist the exact inputs for later reporting and structural export."""
    from spolia.core.atomic import write_json

    sets = [s.to_dict(outcome.shortlist) for s in outcome.search.top[:top_k]]
    referenced = {f["dock_key"] for entry in sets for f in entry["fragments"]}
    payload = {
        "select_key": select_key,
        "library": library,
        "receptor_key": receptor_key,
        "box_key": box_key,
        "dock_generations": {key: dock_generations[key] for key in referenced},
        "score_fn": outcome.scorer.score_fn,
        "quality_method": outcome.scorer.quality_method,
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
        "sets": sets,
        "comparison": outcome.comparison,
        "warnings": outcome.warnings,
    }
    write_json(path, payload)
    return payload
