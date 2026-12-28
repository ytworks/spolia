"""The set objective.

One module, one formula, shared by every sampler so that no two code paths can
disagree about what a set is worth::

    F(S) = sum_i q_i(lambda)
         - w_c * sum_{i<j} Phi(i,j)          # soft clash, hard mode uses filters
         + w_s * C_sub(S)                    # distinct sub-pockets occupied
         + w_l * C_link(S)                   # bridgeability graph connectivity
         + w_m * sum_{i<j} [n_contact >= t]  # merge mode only
         + w_v * V(S)                        # voxel union, weight 0 by default

Reported as ``F(S)/k`` per fragment. Consensus quality is a dimensionless
rank relative to the eligible poses in the current docking scope.

**The score is not a predicted affinity.** Vina affinities are not additive
across separate ligands -- each already carries its own desolvation and
buried-surface terms, so summing them double-counts. This ranks candidate seeds
for linking or merging, and nothing here should ever be labelled a dG.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spolia.config.models import ConstraintConfig, ScoreConfig
from spolia.geometry import PairIndex, Pose, mask_union_size, overlap_fraction

#: Heavy-atom count the ligand-efficiency term is rescaled to: the median
#: Enamine fragment. Keeps q in kcal/mol-equivalents at every lambda.
DEFAULT_HEAVY_ATOM_REF = 16

DOCK_SCORE_NOTE = (
    "best_inter is the primary engine's intermolecular score in kcal/mol for mode 0 "
    "(first by total score). Differences below ~0.5 kcal/mol are within Vina's noise. "
    "In consensus, best_vina_ligand_efficiency uses mode 0. best_vinardo and "
    "best_vinardo_ligand_efficiency use the lowest Vinardo intermolecular score "
    "across all rescored modes, which can come from a different mode. "
    "Selection averages the two quality percentile ranks for each eligible consensus pose."
)


def pose_quality(
    inter: float, n_heavy: int, *, le_blend: float, heavy_atom_ref: int
) -> float:
    """Per-pose quality ``q``, higher is better.

    ``q = (-a) * [(1 - l) + l * H_ref / H]``

    At ``l = 0`` this is the raw intermolecular score, which is biased toward
    whichever fragment is largest. At ``l = 1`` it is pure ligand efficiency
    *rescaled to the units of a reference-sized fragment* -- that rescaling is
    the whole trick, because raw LE (0.3-0.5 kcal/mol/atom) lives on a
    different scale from affinity and would silently reweight every other term
    in ``F``.

    The default ``l = 0.5`` is a deliberate middle: pure LE over-rewards
    8-heavy-atom fragments scoring -4.0 (LE 0.50) over 18-atom fragments
    scoring -6.8 (LE 0.38), and the small one sits at the floor of what Vina
    can discriminate at all.
    """
    heavy = max(1, int(n_heavy))
    scale = (1.0 - le_blend) + le_blend * (heavy_atom_ref / heavy)
    return (-inter) * scale


def ligand_efficiency(inter: float, n_heavy: int) -> float:
    """Raw ligand efficiency, reported alongside the affinity."""
    return -inter / max(1, int(n_heavy))


def ligand_efficiencies(
    *,
    score_fn: str,
    inter: float | None,
    n_heavy: int | None,
    vinardo: float | None = None,
) -> dict[str, float | None]:
    """Report each engine's raw LE. A relative rank has no corresponding LE."""

    def le(value: float | None) -> float | None:
        return (
            round(ligand_efficiency(value, n_heavy), 4)
            if value is not None and n_heavy
            else None
        )

    if score_fn == "consensus":
        return {
            "ligand_efficiency": None,
            "vina_ligand_efficiency": le(inter),
            "vinardo_ligand_efficiency": le(vinardo),
        }
    return {"ligand_efficiency": le(inter)}


def dock_efficiencies(
    best_inter: float | None, best_vinardo: float | None, n_heavy: int | None
) -> dict[str, float | None]:
    """Use mode 0 for the primary LE and the minimum rescore for Vinardo LE."""
    primary = (
        round(ligand_efficiency(best_inter, n_heavy), 4)
        if best_inter is not None and n_heavy
        else None
    )
    if best_vinardo is None:
        return {"ligand_efficiency": primary}
    return {
        "ligand_efficiency": None,
        "best_vina_ligand_efficiency": primary,
        "best_vinardo_ligand_efficiency": (
            round(ligand_efficiency(best_vinardo, n_heavy), 4) if n_heavy else None
        ),
    }


def quality_method(score_fn: str) -> str:
    return "mean_percentile_rank" if score_fn == "consensus" else "le_adjusted_inter"


def _percentiles(values: list[float]) -> np.ndarray:
    """Ascending zero-based midranks on [0, 1], with a neutral singleton."""
    if len(values) <= 1:
        return np.full(len(values), 0.5)
    _, group, counts = np.unique(values, return_inverse=True, return_counts=True)
    midranks = np.cumsum(counts) - (counts + 1) / 2
    return midranks[group] / (len(values) - 1)


@dataclass(slots=True)
class SetScore:
    """A scored set, with every term kept separately for the report."""

    members: tuple[int, ...]
    total: float
    per_fragment: float
    quality_sum: float
    overlap_penalty: float
    subpocket_coverage: float
    link_coverage: float
    merge_bonus: float
    voxel_coverage: float | None
    clashes: int
    min_centroid_dist: float
    subpockets: tuple[int, ...]
    implied_heavy_atoms: int
    feasible: bool = True
    violations: list[str] = field(default_factory=list)
    score_fn: str = "vina"

    def to_dict(self, poses: list[Pose]) -> dict[str, Any]:
        chosen = [poses[i] for i in self.members]
        return {
            "score": round(self.total, 4),
            "score_per_fragment": round(self.per_fragment, 4),
            "terms": {
                "quality_sum": round(self.quality_sum, 4),
                "overlap_penalty": round(self.overlap_penalty, 4),
                "subpocket_coverage": round(self.subpocket_coverage, 4),
                "link_coverage": round(self.link_coverage, 4),
                "merge_bonus": round(self.merge_bonus, 4),
                "voxel_coverage": (
                    round(self.voxel_coverage, 4)
                    if self.voxel_coverage is not None
                    else None
                ),
            },
            "geometry": {
                "clashes": self.clashes,
                "min_centroid_dist": round(self.min_centroid_dist, 3),
                "subpockets": list(self.subpockets),
            },
            "feasible": self.feasible,
            "violations": self.violations,
            "fragments": [
                {
                    "fragment_id": p.fragment_id,
                    # Carried so a report can look the pose's coordinates back
                    # up exactly, rather than guessing from the fragment id.
                    "dock_key": p.dock_key,
                    "mode_index": p.mode_index,
                    "score_fn": self.score_fn,
                    "quality_method": quality_method(self.score_fn),
                    "inter": round(p.inter, 3),
                    "vinardo": round(p.vinardo, 3) if p.vinardo is not None else None,
                    "quality": round(p.quality, 4),
                    "heavy_atoms": p.n_heavy,
                    **ligand_efficiencies(
                        score_fn=self.score_fn,
                        inter=p.inter,
                        n_heavy=p.n_heavy,
                        vinardo=p.vinardo,
                    ),
                    "subpocket": p.subpocket,
                    "centroid": [round(float(c), 3) for c in p.centroid],
                }
                for p in chosen
            ],
            # The output must never be mistaken for a druglike molecule.
            "implied_linked": implied_linked_size(chosen),
        }


def implied_linked_size(poses: list[Pose]) -> dict[str, Any]:
    """Size of the molecule this set implies if every member were linked.

    Reported because it is usually far above lead-like. At the median fragment
    size this scoring assumes (``heavy_atom_ref = 16``), k=5 plus 3-atom
    linkers is 5*16 + 3*4 = 92 heavy atoms (MW ~1220), and even k=3 is
    3*16 + 3*2 = 54 (MW ~720), against a lead-like limit of 25. A set is a map
    of sub-pocket hypotheses and growth vectors, not a blueprint for one
    molecule.
    """
    heavy = sum(p.n_heavy for p in poses)
    linkers = 3 * max(0, len(poses) - 1)
    total = heavy + linkers
    return {
        "heavy_atoms": total,
        "fragment_heavy_atoms": heavy,
        "assumed_linker_atoms": linkers,
        # ~13.3 Da per heavy atom including hydrogens, for orientation only.
        "approx_mw": round(total * 13.3, 0),
        "lead_like_limit": 25,
        "exceeds_lead_like": total > 25,
    }


class SetScorer:
    """Scores sets of poses under one fixed configuration.

    Holds the pair index and the voxel masks, so scoring a set is arithmetic
    over precomputed quantities -- which is what makes Stage B cheap enough to
    re-run with different weights in seconds.
    """

    def __init__(
        self,
        poses: list[Pose],
        pairs: PairIndex,
        *,
        score: ScoreConfig,
        score_fn: str = "vina",
        use_precomputed_quality: bool = False,
        constraints: ConstraintConfig,
        mode: str = "link",
        n_subpockets: int = 0,
        occupied_subpockets: int | None = None,
        set_size: int = 3,
        voxel_masks: list[np.ndarray] | None = None,
        pocket_voxels: int = 0,
        bridgeable: set[tuple[int, int]] | None = None,
    ) -> None:
        self.poses = poses
        self.pairs = pairs
        self.score = score
        self.constraints = constraints
        self.mode = mode
        self.n_subpockets = n_subpockets
        # Only occupied regions can support exclusive assignment. Empty
        # regions still count against the coverage objective.
        self.occupied_subpockets = (
            n_subpockets if occupied_subpockets is None else occupied_subpockets
        )
        self.set_size = set_size
        self.voxel_masks = voxel_masks
        self.pocket_voxels = pocket_voxels
        self.bridgeable = bridgeable or set()
        self.score_fn = score_fn
        self.quality_method = quality_method(score_fn)
        if not use_precomputed_quality:
            self._assign_quality()
        self.quality = np.array([p.quality for p in poses], dtype=np.float64)

    def _assign_quality(self) -> None:
        """Rank the complete eligible population before any shortlist reductions."""
        from spolia.core.errors import PosesNotCached

        def quality(inter: float, heavy: int) -> float:
            return pose_quality(
                inter,
                heavy,
                le_blend=self.score.le_blend,
                heavy_atom_ref=self.score.heavy_atom_ref,
            )

        if self.score_fn != "consensus":
            for p in self.poses:
                p.quality = quality(p.inter, p.n_heavy)
            return

        eligible: list[Pose] = []
        vina: list[float] = []
        vinardo: list[float] = []
        for i, p in enumerate(self.poses):
            if (
                p.inter is None
                or not math.isfinite(p.inter)
                or p.vinardo is None
                or not math.isfinite(p.vinardo)
            ):
                raise PosesNotCached(
                    "Consensus requires finite Vina and Vinardo scores for every pose.",
                    details={"dock_key": p.dock_key, "mode_index": p.mode_index},
                    hint="Inspect spolia status --json and complete consensus docking before selecting.",
                )
            if self.pose_is_admissible(i) is not None:
                p.quality = 0.0
                continue
            eligible.append(p)
            vina.append(quality(p.inter, p.n_heavy))
            vinardo.append(quality(p.vinardo, p.n_heavy))
        fused = (_percentiles(vina) + _percentiles(vinardo)) / 2
        for p, rank in zip(eligible, fused, strict=True):
            p.quality = float(rank)

    # --- hard filters -------------------------------------------------------

    def pose_is_admissible(self, i: int) -> str | None:
        """Pose-level hard filters, applied when building the shortlist."""
        p = self.poses[i]
        c = self.constraints
        if self.score_fn == "consensus":
            if p.inter > 0:
                return f"repulsive_vina: {p.inter:.3f} > 0"
            if p.vinardo is not None and p.vinardo > 0:
                return f"repulsive_vinardo: {p.vinardo:.3f} > 0"
        if p.inter > c.max_affinity:
            return f"max_affinity: {p.inter:.3f} > {c.max_affinity}"
        if p.in_pocket < c.min_in_pocket_frac:
            # Vina will happily return a pose skimming the box edge or the
            # protein surface, and those often score well.
            return f"min_in_pocket_frac: {p.in_pocket:.2f} < {c.min_in_pocket_frac}"
        return None

    def pair_violation(self, i: int, j: int) -> str | None:
        """Pairwise hard constraints: the edges of the conflict graph."""
        c = self.constraints
        a, b = self.poses[i], self.poses[j]
        if a.fragment_id == b.fragment_id:
            # Without this the optimizer happily returns k poses of one
            # fragment, which satisfies everything else and is useless.
            return "same_fragment"
        if c.clash_mode == "hard" and self.pairs.clashes(i, j) > c.max_clashes:
            return f"clashes: {self.pairs.clashes(i, j)} > {c.max_clashes}"
        gap = float(np.linalg.norm(a.centroid - b.centroid))
        if gap < c.min_centroid_dist:
            return f"min_centroid_dist: {gap:.2f} < {c.min_centroid_dist}"
        if (
            c.subpocket_exclusive
            and self.occupied_subpockets >= self.set_size
            and a.subpocket >= 0
            and a.subpocket == b.subpocket
        ):
            return f"subpocket_exclusive: both in sub-pocket {a.subpocket}"
        return None

    def set_violations(self, members: tuple[int, ...]) -> list[str]:
        out: list[str] = []
        for i, j in itertools.combinations(members, 2):
            if (v := self.pair_violation(i, j)) is not None:
                out.append(f"{i}-{j}: {v}")
        c = self.constraints
        if c.max_linked_hac:
            size = implied_linked_size([self.poses[i] for i in members])
            if size["heavy_atoms"] > c.max_linked_hac:
                out.append(f"max_linked_hac: {size['heavy_atoms']} > {c.max_linked_hac}")
        if c.linkable == "hard" and members and self._link_components(members) > 1:
            out.append("linkable: the bridgeability graph is not connected")
        return out

    def feasible(self, members: list[int], candidate: int) -> bool:
        """Whether ``candidate`` may join ``members``. Used in the inner loop."""
        return all(self.pair_violation(m, candidate) is None for m in members)

    # --- coverage terms -----------------------------------------------------

    def _subpocket_coverage(
        self, members: tuple[int, ...]
    ) -> tuple[float, tuple[int, ...]]:
        labels = tuple(self.poses[i].subpocket for i in members)
        distinct = {x for x in labels if x >= 0}
        denom = min(self.set_size, self.n_subpockets)
        return len(distinct) / denom if denom else 0.0, labels

    def _link_components(self, members: tuple[int, ...]) -> int:
        """Connected components of the bridgeability graph over ``members``."""
        if not members:
            return 0
        index = {m: n for n, m in enumerate(members)}
        parent = list(range(len(members)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, j in itertools.combinations(members, 2):
            if (min(i, j), max(i, j)) in self.bridgeable:
                a, b = find(index[i]), find(index[j])
                if a != b:
                    parent[a] = b
        return len({find(n) for n in range(len(members))})

    def _link_coverage(self, members: tuple[int, ...]) -> float:
        k = len(members)
        if k < 2:
            return 1.0
        return (k - self._link_components(members)) / (k - 1)

    def _voxel_coverage(self, members: tuple[int, ...]) -> float | None:
        """Fraction of receptor cavity voxels reached by any member."""
        if not self.voxel_masks or not self.pocket_voxels:
            return None
        union = mask_union_size([self.voxel_masks[i] for i in members])
        return union / self.pocket_voxels

    # --- the objective ------------------------------------------------------

    def score_set(self, members: tuple[int, ...]) -> SetScore:
        """Score one set, in a single pass over its pairs.

        Terms and hard-constraint violations are computed together. Walking the
        pairs twice cost O(k^2) redundant numpy calls, which at k=8 dominated
        the whole search (76s for 2000 trials before this was merged).
        """
        c, w = self.constraints, self.score
        members = tuple(members)
        chosen = [self.poses[i] for i in members]

        quality_sum = float(self.quality[list(members)].sum()) if members else 0.0

        overlap = 0.0
        merge = 0.0
        clashes = 0
        min_gap = math.inf
        violations: list[str] = []

        for i, j in itertools.combinations(members, 2):
            a, b = self.poses[i], self.poses[j]
            n_clash = self.pairs.clashes(i, j)
            clashes += n_clash
            if c.clash_mode == "soft" and n_clash:
                overlap += overlap_fraction(n_clash, a.n_heavy, b.n_heavy)
            if (
                self.mode == "merge"
                and self.pairs.contacts(i, j) >= c.min_contacts_for_merge
            ):
                merge += 1.0
            gap = float(np.linalg.norm(a.centroid - b.centroid))
            min_gap = min(min_gap, gap)

            # Hard constraints, from the quantities just computed.
            if a.fragment_id == b.fragment_id:
                # Without this the optimizer happily returns k poses of one
                # fragment, which satisfies everything else and is useless.
                violations.append(f"{i}-{j}: same_fragment")
            elif c.clash_mode == "hard" and n_clash > c.max_clashes:
                violations.append(f"{i}-{j}: clashes: {n_clash} > {c.max_clashes}")
            elif gap < c.min_centroid_dist:
                violations.append(
                    f"{i}-{j}: min_centroid_dist: {gap:.2f} < {c.min_centroid_dist}"
                )
            elif (
                c.subpocket_exclusive
                and self.occupied_subpockets >= self.set_size
                and a.subpocket >= 0
                and a.subpocket == b.subpocket
            ):
                violations.append(
                    f"{i}-{j}: subpocket_exclusive: both in sub-pocket {a.subpocket}"
                )

        if min_gap is math.inf:
            min_gap = 0.0

        sub_cov, labels = self._subpocket_coverage(members)
        link_cov = self._link_coverage(members) if c.linkable != "off" else 0.0
        voxel_cov = self._voxel_coverage(members)
        implied = implied_linked_size(chosen)

        if c.max_linked_hac and implied["heavy_atoms"] > c.max_linked_hac:
            violations.append(
                f"max_linked_hac: {implied['heavy_atoms']} > {c.max_linked_hac}"
            )
        if c.linkable == "hard" and members and self._link_components(members) > 1:
            violations.append("linkable: the bridgeability graph is not connected")

        total = (
            quality_sum
            - w.overlap_penalty * overlap
            + w.subpocket_weight * sub_cov
            + (w.link_weight * link_cov if c.linkable == "soft" else 0.0)
            + w.merge_bonus * merge
            + w.voxel_coverage_weight * (voxel_cov or 0.0)
        )
        return SetScore(
            members=members,
            score_fn=self.score_fn,
            total=total,
            per_fragment=total / max(1, len(members)),
            quality_sum=quality_sum,
            overlap_penalty=w.overlap_penalty * overlap,
            subpocket_coverage=sub_cov,
            link_coverage=link_cov,
            merge_bonus=w.merge_bonus * merge,
            voxel_coverage=voxel_cov,
            clashes=clashes,
            min_centroid_dist=min_gap,
            subpockets=labels,
            implied_heavy_atoms=implied["heavy_atoms"],
            feasible=not violations,
            violations=violations,
        )

    # --- pose assignment ----------------------------------------------------

    def largest_feasible(
        self, candidates: list[int], wanted: int, *, node_budget: int = 200_000
    ) -> tuple[int, tuple[int, ...]]:
        """Largest set the hard constraints admit, by bounded exact search.

        Feasibility is a cheaper and different question from optimality, so it
        is answered first: discovering that no set of size ``k`` exists after
        burning a whole trial budget wastes a minute and tells the caller
        nothing it could not have been told immediately.

        A greedy probe would be unsound here -- it can miss a feasible set that
        requires a non-greedy choice -- so this is a depth-first search over the
        conflict graph with an early exit at ``wanted``. The node budget keeps
        the worst case bounded; on exhausting it the answer is reported as a
        lower bound and the caller must not refuse on that basis alone.
        """
        order = sorted(
            (i for i in candidates if self.pose_is_admissible(i) is None),
            key=lambda i: -self.quality[i],
        )
        best: tuple[int, tuple[int, ...]] = (0, ())
        nodes = 0
        exhausted = False

        def extend(members: list[int], start: int) -> bool:
            nonlocal best, nodes, exhausted
            # Size can only increase. Disconnected prefixes can still be
            # joined by a later pose, so only prune them at the target size.
            chosen = tuple(members)
            if self.constraints.max_linked_hac and members:
                size = implied_linked_size([self.poses[i] for i in members])
                if size["heavy_atoms"] > self.constraints.max_linked_hac:
                    return False
            connected = (
                self.constraints.linkable != "hard" or self._link_components(chosen) <= 1
            )
            if connected and len(members) > best[0]:
                best = (len(members), chosen)
            if len(members) >= wanted:
                return connected
            for pos in range(start, len(order)):
                nodes += 1
                if exhausted or nodes > node_budget:
                    exhausted = True
                    return False
                cand = order[pos]
                if not self.feasible(members, cand):
                    continue
                members.append(cand)
                if extend(members, pos + 1):
                    return True
                members.pop()
            return False

        extend([], 0)
        # A budget exhaustion means "at least this many", not "exactly".
        return (
            best[0] if not exhausted or best[0] >= wanted else -max(1, best[0])
        ), best[1]
