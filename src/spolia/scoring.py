"""The set objective.

One module, one formula, shared by every sampler so that no two code paths can
disagree about what a set is worth::

    F(S) = sum_i q_i(lambda)
         - w_c * sum_{i<j} Phi(i,j)          # soft clash, hard mode uses filters
         + w_s * C_sub(S)                    # distinct sub-pockets occupied
         + w_l * C_link(S)                   # bridgeability graph connectivity
         + w_m * sum_{i<j} [n_contact >= t]  # merge mode only
         + w_v * V(S)                        # voxel union, weight 0 by default

Reported as ``F(S)/k`` in kcal-equivalents per fragment, which is comparable
across ``k`` where ``F`` is not.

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
    voxel_coverage: float
    clashes: int
    min_centroid_dist: float
    subpockets: tuple[int, ...]
    implied_heavy_atoms: int
    feasible: bool = True
    violations: list[str] = field(default_factory=list)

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
                "voxel_coverage": round(self.voxel_coverage, 4),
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
                    "inter": round(p.inter, 3),
                    "heavy_atoms": p.n_heavy,
                    "ligand_efficiency": round(ligand_efficiency(p.inter, p.n_heavy), 4),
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
        constraints: ConstraintConfig,
        mode: str = "link",
        n_subpockets: int = 0,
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
        self.set_size = set_size
        self.voxel_masks = voxel_masks
        self.pocket_voxels = pocket_voxels
        self.bridgeable = bridgeable or set()
        # Per-pose quality is fixed by the config, so compute it once.
        self.quality = np.array(
            [
                pose_quality(
                    p.inter,
                    p.n_heavy,
                    le_blend=score.le_blend,
                    heavy_atom_ref=score.heavy_atom_ref,
                )
                for p in poses
            ],
            dtype=np.float64,
        )
        for p, q in zip(poses, self.quality, strict=True):
            p.quality = float(q)

    # --- hard filters -------------------------------------------------------

    def pose_is_admissible(self, i: int) -> str | None:
        """Pose-level hard filters, applied when building the shortlist."""
        p = self.poses[i]
        c = self.constraints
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
            and self.n_subpockets >= self.set_size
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
        denom = max(1, min(self.set_size, self.n_subpockets or self.set_size))
        return len(distinct) / denom, labels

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

    def _voxel_coverage(self, members: tuple[int, ...]) -> float:
        """Voxel-union coverage. Computed for the report, weighted 0 by default.

        Under a hard non-overlap constraint the union equals the sum by
        construction, so this degenerates into a monotone function of total
        fragment volume -- "pick the biggest fragments" -- which fights the
        ligand-efficiency normalization. Useful to a chemist reading the
        output; useless to the optimizer.
        """
        if not self.voxel_masks or not self.pocket_voxels:
            return 0.0
        union = mask_union_size([self.voxel_masks[i] for i in members])
        return min(1.0, union / self.pocket_voxels)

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
            if n_clash:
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
                and self.n_subpockets >= self.set_size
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
            + w.voxel_coverage_weight * voxel_cov
        )
        return SetScore(
            members=members,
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

    def best_pose_for(self, candidates: list[int], members: list[int]) -> int | None:
        """Best feasible pose among ``candidates``, given ``members``.

        Pose choice is kept out of the sampler: exposing it would multiply the
        space by ``n_poses ** k`` (59,049 at k=5) to recover a few tenths of a
        kcal/mol that sit inside the noise floor, and would push the problem
        out of exhaustive-search range.
        """
        best, best_q = None, -math.inf
        for i in candidates:
            if self.pose_is_admissible(i) is not None:
                continue
            if not self.feasible(members, i):
                continue
            if self.quality[i] > best_q:
                best, best_q = i, float(self.quality[i])
        return best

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
            if len(members) > best[0]:
                best = (len(members), tuple(members))
            if len(members) >= wanted:
                return True
            for pos in range(start, len(order)):
                nodes += 1
                if nodes > node_budget:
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
        return (best[0] if not exhausted or best[0] >= wanted else -best[0]), best[1]

    def polish(
        self, members: list[int], alternatives: dict[int, list[int]], sweeps: int = 3
    ) -> list[int]:
        """Coordinate ascent over pose choice.

        Greedy assignment is order dependent: if A's mode 0 blocks B's mode 0,
        it can miss that A-mode2 plus B-mode0 is better overall. Sweeping each
        slot against the others until nothing changes removes that, in a couple
        of passes.
        """
        current = list(members)
        for _ in range(sweeps):
            changed = False
            for slot in range(len(current)):
                others = [m for n, m in enumerate(current) if n != slot]
                options = alternatives.get(current[slot], [current[slot]])
                pick = self.best_pose_for(options, others)
                if pick is not None and pick != current[slot]:
                    before = self.score_set(tuple(current)).total
                    trial = list(current)
                    trial[slot] = pick
                    if self.score_set(tuple(trial)).total > before:
                        current, changed = trial, True
            if not changed:
                break
        return current
