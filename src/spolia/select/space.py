"""The search space, and the decision of how to search it.

With Optuna as the only optimizer, the encoding is where the work happens. A
measured fact drives this module: on a toy set-selection problem TPE at 120
trials scored *identically* to random search, and neither found the optimum
that ``BruteForceSampler`` proved in 220 trials. So the design does not rely on
the sampler being clever. It relies on making the space small enough to
enumerate, and on saying plainly when it could not.

Encoding B' (two-level), per slot ``j``:

* ``sp_j``: which sub-pocket -- but when sub-pocket exclusivity applies this
  axis is removed entirely and the ``C(m, k)`` label assignments are enumerated
  *outside* Optuna, which is a large reduction for free;
* ``r_j``: the rank within that sub-pocket's bucket.

Pose choice is deliberately absent: it would multiply the space by
``n_poses ** k`` to recover tenths of a kcal/mol inside the noise floor.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

from spolia.geometry import Pose
from spolia.select.shortlist import group_by_subpocket

#: Trials beyond which exhaustive enumeration stops being worth it.
#:
#: Sized so that the common shape -- m=5 sub-pockets, k=3, --per-subpocket 16,
#: plus a bucket of unassigned poses -- still fits, because a proof that leaves
#: out 11% of the shortlist is not a proof. At roughly 0.8 ms a trial that is a
#: minute or two of search, against hours of docking upstream.
DEFAULT_BRUTEFORCE_BUDGET = 150_000


@dataclass(slots=True)
class LabelAssignment:
    """One choice of which sub-pockets the k slots occupy.

    ``fixed`` holds slots filled by poses that no sub-pocket claims. They are
    enumerated here, as a combination, rather than given a rank axis: they all
    come from the same bucket, so a per-slot axis would generate permutations
    and duplicates of the same set.
    """

    labels: tuple[int, ...]
    #: Candidate shortlist indices available to each slot, in rank order.
    buckets: tuple[tuple[int, ...], ...]
    #: Shortlist indices this assignment pins, drawn from the unassigned pool.
    fixed: tuple[int, ...] = ()

    @property
    def size(self) -> int:
        n = 1
        for b in self.buckets:
            n *= max(1, len(b))
        return n


def _unrank_combination(index: int, n: int, k: int) -> tuple[int, ...]:
    """The ``index``-th k-combination of ``range(n)``, in lexicographic order.

    Used to address one assignment without building the others: the count can
    reach C(40, 8) = 76,904,685, which must not be materialized just to let a
    sampler pick a handful.
    """
    out: list[int] = []
    start = 0
    remaining = k
    while remaining:
        for value in range(start, n - remaining + 1):
            block = math.comb(n - value - 1, remaining - 1)
            if index < block:
                out.append(value)
                start = value + 1
                remaining -= 1
                break
            index -= block
        else:  # pragma: no cover - defensive; index was validated by caller
            raise IndexError("combination index out of range")
    return tuple(out)


def _elementary_symmetric(sizes: list[int], degree: int) -> int:
    """Sum over all ``degree``-subsets of the product of their sizes.

    That is exactly the number of encoded points contributed by all label
    combinations of that size, so the space size is arithmetic rather than a
    walk over every assignment.
    """
    table = [0] * (degree + 1)
    table[0] = 1
    for size in sizes:
        for d in range(min(degree, len(sizes)), 0, -1):
            table[d] += table[d - 1] * size
    return table[degree]


@dataclass(frozen=True, slots=True)
class AssignmentIndex:
    """Label assignments addressed by index, built only when asked for.

    Including the unassigned poses made the assignment count combinatorial in
    (labelled sub-pockets + unassigned poses), so materializing the list cost
    gigabytes before the sampler had even been chosen -- while ``--trials 1``
    needs exactly one of them.
    """

    labels: tuple[int, ...]
    buckets: tuple[tuple[int, ...], ...]
    pool: tuple[int, ...]
    set_size: int

    @property
    def _blocks(self) -> list[tuple[int, int, int]]:
        """``(n_free, count_free, count_labelled)`` per block, in index order."""
        out: list[tuple[int, int, int]] = []
        for n_free in range(0, min(self.set_size, len(self.pool)) + 1):
            n_labelled = self.set_size - n_free
            if n_labelled > len(self.labels):
                continue
            out.append(
                (
                    n_free,
                    math.comb(len(self.pool), n_free),
                    math.comb(len(self.labels), n_labelled),
                )
            )
        return out

    @property
    def count(self) -> int:
        """How many assignments there are.

        A property rather than ``__len__`` because the count is a Python int
        of any size: C(888, 8) exceeds what ``len()`` can return, and reaching
        for ``len()`` aborted an otherwise valid single-trial run with
        OverflowError.
        """
        return sum(free * lab for _, free, lab in self._blocks)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> LabelAssignment:
        if index < 0:
            index += self.count
        if index < 0:
            raise IndexError(index)
        for n_free, count_free, count_labelled in self._blocks:
            block = count_free * count_labelled
            if index >= block:
                index -= block
                continue
            free_rank, label_rank = divmod(index, count_labelled)
            free = tuple(
                self.pool[i]
                for i in _unrank_combination(free_rank, len(self.pool), n_free)
            )
            chosen = _unrank_combination(
                label_rank, len(self.labels), self.set_size - n_free
            )
            return LabelAssignment(
                labels=tuple(self.labels[i] for i in chosen) + (-1,) * n_free,
                buckets=tuple(self.buckets[i] for i in chosen),
                fixed=free,
            )
        raise IndexError(index)

    def __iter__(self) -> Any:
        for i in range(self.count):
            yield self[i]

    @property
    def total_points(self) -> int:
        """Encoded points across every assignment, without enumerating them."""
        sizes = [max(1, len(b)) for b in self.buckets]
        total = 0
        for n_free, count_free, _ in self._blocks:
            total += count_free * _elementary_symmetric(sizes, self.set_size - n_free)
        return total


@dataclass(slots=True)
class Space:
    """The encoded search space for one ``select`` run."""

    set_size: int
    assignments: AssignmentIndex | list[LabelAssignment]
    exclusive: bool
    n_subpockets: int
    per_subpocket: int
    #: Set when exclusivity does not apply and slots draw from one pool.
    pool: tuple[int, ...] = ()
    #: Shortlisted poses that no sub-pocket claims, and so may fill any slot.
    unlabelled_pool: int = 0

    @property
    def size(self) -> int:
        """Number of distinct encoded points, i.e. what brute force enumerates."""
        if self.exclusive:
            if isinstance(self.assignments, AssignmentIndex):
                return self.assignments.total_points
            return sum(a.size for a in self.assignments)
        n = len(self.pool)
        if n < self.set_size:
            return 0
        # Canonical increasing order removes the k! permutation symmetry.
        return math.comb(n, self.set_size)

    @property
    def assignment_count(self) -> int:
        """Number of label assignments, of any magnitude."""
        if isinstance(self.assignments, AssignmentIndex):
            return self.assignments.count
        return len(self.assignments)

    @property
    def is_empty(self) -> bool:
        return self.size == 0

    def describe(self) -> dict[str, Any]:
        return {
            "set_size": self.set_size,
            "encoding": "B-prime-exclusive" if self.exclusive else "canonical-pool",
            "exclusive_subpockets": self.exclusive,
            "n_subpockets": self.n_subpockets,
            "per_subpocket": self.per_subpocket,
            "label_assignments": self.assignment_count if self.exclusive else 0,
            "unlabelled_pool": self.unlabelled_pool,
            "pool_size": len(self.pool),
            "space_size": self.size,
        }


def build_space(
    poses: list[Pose],
    *,
    set_size: int,
    exclusive: bool,
    per_subpocket: int,
) -> Space:
    """Encode the shortlist into a search space.

    When ``exclusive`` and there are at least ``set_size`` labelled
    sub-pockets, the label axis is enumerated outside Optuna: at m=5, k=3 that
    is 10 assignments, and the sampler only has to find ranks. The resulting
    size is then bounded by ``C(m, k) * per_subpocket ** k``, which is the
    bound ``choose_sampler`` relies on when it decides a proof is affordable.
    """
    groups = group_by_subpocket(poses)
    labelled = sorted(label for label in groups if label >= 0)
    unlabelled = tuple(groups.get(-1, ()))

    if exclusive and len(labelled) >= set_size:
        # Unassigned poses are legitimate members: exclusivity caps one pose
        # per sub-pocket, and a pose no sub-pocket claims occupies none of
        # them. Enumerating only the labelled buckets would let brute force
        # report "proven" while a better feasible set went unexamined, which
        # is worse than not searching it at all.
        #
        # Trim here as well as in the shortlist. The budget decision in
        # choose_sampler assumes the space is bounded by the per-bucket caps,
        # and that must hold whatever the caller passed in -- otherwise an
        # untrimmed shortlist silently blows past the budget and the
        # "exhaustive" claim is wrong.
        usable = tuple(label for label in labelled if groups[label][:per_subpocket])
        return Space(
            set_size=set_size,
            assignments=AssignmentIndex(
                labels=usable,
                buckets=tuple(tuple(groups[label][:per_subpocket]) for label in usable),
                pool=tuple(unlabelled[:per_subpocket]),
                set_size=set_size,
            ),
            exclusive=True,
            n_subpockets=len(labelled),
            per_subpocket=per_subpocket,
            unlabelled_pool=len(unlabelled[:per_subpocket]),
        )

    # Fewer sub-pockets than slots, or exclusivity disabled: one pool, searched
    # in canonical increasing order so permutations collapse.
    pool = tuple(range(len(poses)))
    return Space(
        set_size=set_size,
        assignments=[],
        exclusive=False,
        n_subpockets=len(labelled),
        per_subpocket=per_subpocket,
        pool=pool if pool else unlabelled,
    )


def decode(space: Space, params: dict[str, int]) -> tuple[int, ...]:
    """Turn suggested parameters into shortlist indices.

    Repairs rather than rejecting: duplicates are resolved by walking to the
    next unused candidate. Rejection would waste budget, and a penalty would
    create a flat plateau over exactly the region the sampler has learned to
    prefer.
    """
    if space.exclusive:
        assignment = space.assignments[params["assignment"]]
        out: list[int] = list(assignment.fixed)
        for slot, bucket in enumerate(assignment.buckets):
            rank = params.get(f"r_{slot}", 0) % len(bucket)
            pick = bucket[rank]
            if pick in out:
                pick = _next_unused(bucket, rank, out)
            if pick is not None:
                out.append(pick)
        return tuple(out)

    chosen: list[int] = []
    for slot in range(space.set_size):
        value = params.get(f"i_{slot}", 0)
        if value not in chosen:
            chosen.append(value)
        else:
            nxt = _next_unused(space.pool, space.pool.index(value), chosen)
            if nxt is not None:
                chosen.append(nxt)
    return tuple(chosen)


def _next_unused(bucket: tuple[int, ...], start: int, used: list[int]) -> int | None:
    n = len(bucket)
    for step in range(1, n + 1):
        cand = bucket[(start + step) % n]
        if cand not in used:
            return cand
    return None


def enumerate_points(space: Space) -> Any:
    """Every encoded point, for exhaustive search or for a test oracle."""
    if space.exclusive:
        for a_index, assignment in enumerate(space.assignments):
            for ranks in itertools.product(*[range(len(b)) for b in assignment.buckets]):
                params = {"assignment": a_index}
                params.update({f"r_{slot}": r for slot, r in enumerate(ranks)})
                yield params
        return
    for combo in itertools.combinations(space.pool, space.set_size):
        yield {f"i_{slot}": v for slot, v in enumerate(combo)}


def choose_sampler(
    space: Space,
    *,
    requested: str,
    budget: int = DEFAULT_BRUTEFORCE_BUDGET,
    multi_objective: bool = False,
) -> tuple[str, str]:
    """Resolve ``--sampler auto`` into a concrete sampler, with the reason.

    The default favours provable exactness: if the encoded space fits the
    budget, enumerate it and be able to say "this is optimal within the
    shortlist" rather than hoping a surrogate found it.
    """
    if requested != "auto":
        return requested, "requested explicitly"
    if multi_objective:
        return "nsga2", "multi-objective requires a Pareto sampler"
    size = space.size
    if size == 0:
        return "bruteforce", "the space is empty"
    if size <= budget:
        return (
            "bruteforce",
            f"the encoded space has {size} points, within the "
            f"--bruteforce-budget of {budget}, so exhaustive search proves "
            f"optimality within the shortlist",
        )
    return (
        "tpe",
        f"the encoded space has {size} points, above the "
        f"--bruteforce-budget of {budget}; lower --per-subpocket to bring it "
        f"into exhaustive range if a proof matters",
    )


def trials_for(space: Space, *, sampler: str, requested_trials: int) -> int:
    """Trial budget. Exhaustive search needs exactly the space size."""
    if sampler == "bruteforce":
        # A little headroom: BruteForceSampler terminates on its own once the
        # space is covered, so an overshoot costs nothing.
        return max(1, min(space.size + space.set_size, space.size * 2 + 16))
    return requested_trials
