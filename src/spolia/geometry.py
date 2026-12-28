"""Pose geometry: voxel masks, clash counting and the pair pipeline.

Two decisions here are load-bearing and worth stating plainly.

**The clash cutoff is 3.0 A, and 4.0 A would be wrong.** Minimum physically
sensible contact distances for the elements that dominate fragments are
C-C ~3.4, C-O ~3.2, O-O ~3.0 A, so below 3.0 A means genuine interpenetration.
A 4.0 A cutoff looks more conservative but is actively harmful for this
product: 3.4-4.5 A contacts are exactly the geometry you want between two
fragments you intend to link or merge, and penalizing them destroys the signal.

**The reduction comes from the shortlist, not from spatial binning.** In a 22 A
box with a 12 A interaction radius nearly every pose pair is potentially in
contact, so binning buys 2-4x, not 100x. Shortlisting to a few hundred
candidates first turns an intractable O(n^2) into a rounding error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Hydrogen atom types in Vina's PDBQT typing.
HYDROGEN_TYPES = frozenset({"H", "HD", "HS"})


@dataclass(slots=True)
class Pose:
    """One cached pose, with heavy-atom geometry already extracted."""

    pose_uid: int
    dock_key: str
    fragment_id: str
    mode_index: int
    inter: float
    total: float
    vinardo: float | None
    heavy_coords: np.ndarray  # (n_heavy, 3) float32
    centroid: np.ndarray  # (3,) float32
    radius_max: float
    in_pocket: float
    subpocket: int = -1
    #: Set by the scorer; kept here so the shortlist can order on it.
    quality: float = 0.0

    @property
    def n_heavy(self) -> int:
        return int(self.heavy_coords.shape[0])


def heavy_from_pose_row(row: Any) -> np.ndarray:
    """Heavy-atom coordinates for a stored pose row.

    The stored array has one row per PDBQT atom, which includes polar hydrogens
    (Meeko merges non-polar ones but keeps polar). Filtering by atom type is
    therefore mandatory; trusting the array length would silently mix hydrogens
    into every clash count and centroid.
    """
    from spolia.core import db

    n_atoms = int(row["n_atoms"])
    coords = np.frombuffer(db.coordinate_bytes(row), dtype=np.float32).reshape(n_atoms, 3)
    types = str(row["atom_types"]).split(",")
    if len(types) != n_atoms:
        return coords
    mask = np.array([t not in HYDROGEN_TYPES for t in types], dtype=bool)
    return coords[mask] if mask.any() else coords


# --- voxel grid -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Grid:
    """Axis-aligned voxel grid covering the docking box."""

    origin: np.ndarray  # (3,) float64, the low corner
    pitch: float
    dims: tuple[int, int, int]

    @classmethod
    def for_box(
        cls,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        pitch: float = 1.0,
    ) -> Grid:
        origin = np.asarray(center, dtype=np.float64) - np.asarray(size) / 2.0
        dims = tuple(max(1, math.ceil(s / pitch)) for s in size)
        return cls(origin=origin, pitch=pitch, dims=dims)  # type: ignore[arg-type]

    @property
    def n_voxels(self) -> int:
        return self.dims[0] * self.dims[1] * self.dims[2]

    def indices(self, coords: np.ndarray) -> np.ndarray:
        """Voxel indices for points, clipped into the grid."""
        if coords.size == 0:
            return np.empty(0, dtype=np.int64)
        ijk = np.floor((coords - self.origin) / self.pitch).astype(np.int64)
        np.clip(ijk, 0, np.asarray(self.dims) - 1, out=ijk)
        _, ny, nz = self.dims
        return (ijk[:, 0] * ny + ijk[:, 1]) * nz + ijk[:, 2]

    def contains_all(self, coords: np.ndarray) -> bool:
        """Whether every point lies inside the grid, before clipping."""
        relative = (coords - self.origin) / self.pitch
        return bool(np.all((relative >= 0) & (relative < self.dims)))

    def dilated_mask(self, coords: np.ndarray, radius: float) -> np.ndarray:
        """Packed bitmask of voxel centres within ``radius`` of any atom.

        The clash screen adds its own conservative margin. Volume measurements
        use the physical radius, so rounding an atom to a voxel first would
        systematically inflate them.
        """
        bits = np.zeros(self.n_voxels, dtype=bool)
        if coords.size == 0:
            return np.packbits(bits)
        reach = math.ceil(radius / self.pitch)
        offsets = np.indices((2 * reach + 1,) * 3).reshape(3, -1).T - reach
        dims = np.asarray(self.dims)
        _, ny, nz = self.dims
        for atom in coords - self.origin:
            ijk = np.floor(atom / self.pitch).astype(np.int64) + offsets
            delta = (ijk + 0.5) * self.pitch - atom
            inside = np.einsum("ij,ij->i", delta, delta) <= radius * radius
            sel = ijk[inside & np.all((ijk >= 0) & (ijk < dims), axis=1)]
            flat = (sel[:, 0] * ny + sel[:, 1]) * nz + sel[:, 2]
            bits[flat] = True
        return np.packbits(bits)


def safe_screen_radius(clash_cutoff: float, pitch: float) -> float:
    """Dilation radius that makes the voxel screen free of false negatives.

    Two atoms within ``clash_cutoff`` must share a dilated voxel, so the radius
    needs half the cutoff plus the worst-case distance from a point to its own
    voxel centre, which is ``pitch * sqrt(3) / 2``. That second term is what
    makes the screen rigorous rather than approximately right.
    """
    return clash_cutoff / 2.0 + pitch * math.sqrt(3.0) / 2.0


def masks_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.any(np.bitwise_and(a, b)))


def mask_union_size(masks: list[np.ndarray]) -> int:
    if not masks:
        return 0
    acc = masks[0].copy()
    for m in masks[1:]:
        np.bitwise_or(acc, m, out=acc)
    return int(np.unpackbits(acc).sum())


# --- pair geometry ----------------------------------------------------------


def clash_count(a: np.ndarray, b: np.ndarray, cutoff: float) -> int:
    """Heavy-atom pairs closer than ``cutoff``."""
    if a.size == 0 or b.size == 0:
        return 0
    d2 = _sq_dists(a, b)
    return int(np.count_nonzero(d2 < cutoff * cutoff))


def contact_count(a: np.ndarray, b: np.ndarray, lo: float, hi: float) -> int:
    """Heavy-atom pairs in the ``[lo, hi)`` contact band.

    This is the geometric signature of two fragments whose shells interdigitate
    -- wanted for merging, and reported (never penalized) for linking.
    """
    if a.size == 0 or b.size == 0:
        return 0
    d2 = _sq_dists(a, b)
    return int(np.count_nonzero((d2 >= lo * lo) & (d2 < hi * hi)))


def min_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Closest heavy-atom approach. A diagnostic, not a criterion: one grazing
    contact looks identical to a face-to-face stack."""
    if a.size == 0 or b.size == 0:
        return float("inf")
    return float(math.sqrt(_sq_dists(a, b).min()))


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a[:, None, :].astype(np.float64) - b[None, :, :].astype(np.float64)
    return np.einsum("ijk,ijk->ij", diff, diff)


def overlap_fraction(n_clash: int, n_heavy_a: int, n_heavy_b: int) -> float:
    """Clashes as a fraction of the smaller fragment, saturating at 1.

    Normalizing by the smaller fragment keeps the penalty scale-free, so its
    weight stays in the same units whatever the fragment sizes.
    """
    smaller = max(1, min(n_heavy_a, n_heavy_b))
    return min(1.0, n_clash / smaller)


def spheres_cannot_touch(a: Pose, b: Pose, cutoff: float) -> bool:
    """Conservative, exact rejection: no false negatives by construction."""
    gap = float(np.linalg.norm(a.centroid - b.centroid))
    return gap > a.radius_max + b.radius_max + cutoff


@dataclass(slots=True)
class PairStats:
    clashes: int
    contacts: int
    min_dist: float
    centroid_dist: float


def pair_stats(
    a: Pose,
    b: Pose,
    *,
    clash_cutoff: float,
    contact_lo: float,
    contact_hi: float,
) -> PairStats:
    return PairStats(
        clashes=clash_count(a.heavy_coords, b.heavy_coords, clash_cutoff),
        contacts=contact_count(a.heavy_coords, b.heavy_coords, contact_lo, contact_hi),
        min_dist=min_distance(a.heavy_coords, b.heavy_coords),
        centroid_dist=float(np.linalg.norm(a.centroid - b.centroid)),
    )


class PairIndex:
    """Pairwise clash and contact counts over a shortlist.

    Built with the four-stage pipeline, cheapest first:

    1. the shortlist itself, which is what actually makes this tractable;
    2. skip same-fragment pairs, which are forbidden anyway;
    3. a conservative sphere test, exact and free of false negatives;
    4. a provably safe voxel screen, then exact counting for survivors.

    Also exposes a packed conflict bitset, which gives the beam search an O(1)
    feasibility test in its inner loop.
    """

    def __init__(
        self,
        poses: list[Pose],
        *,
        clash_cutoff: float = 3.0,
        contact_lo: float = 3.0,
        contact_hi: float = 4.5,
        max_clashes: int = 2,
        grid: Grid | None = None,
    ) -> None:
        self.poses = poses
        self.n = len(poses)
        self.clash_cutoff = clash_cutoff
        self.max_clashes = max_clashes
        self._clashes: dict[tuple[int, int], int] = {}
        self._contacts: dict[tuple[int, int], int] = {}
        self.conflict = np.zeros((self.n, self.n), dtype=bool)
        self.stats = {
            "pairs_total": self.n * (self.n - 1) // 2,
            "skipped_same_fragment": 0,
            "skipped_spheres": 0,
            "skipped_voxels": 0,
            "computed_exact": 0,
        }

        masks: dict[int, np.ndarray] = {}
        if grid is not None:
            radius = safe_screen_radius(clash_cutoff, grid.pitch)
            # The shared-voxel proof requires the midpoint of every atom
            # pair to lie in the grid. Box-edge poses can violate this, so
            # count their clashes exactly, even if the stored fraction rounds
            # to one.
            masks = {
                i: grid.dilated_mask(p.heavy_coords, radius)
                for i, p in enumerate(poses)
                if grid.contains_all(p.heavy_coords)
            }

        for i in range(self.n):
            for j in range(i + 1, self.n):
                a, b = poses[i], poses[j]
                if a.fragment_id == b.fragment_id:
                    self.stats["skipped_same_fragment"] += 1
                    continue
                if spheres_cannot_touch(a, b, max(clash_cutoff, contact_hi)):
                    self.stats["skipped_spheres"] += 1
                    continue
                if i in masks and j in masks and not masks_overlap(masks[i], masks[j]):
                    # Provably zero clashes: no exact count needed.
                    self.stats["skipped_voxels"] += 1
                    self._contacts[(i, j)] = contact_count(
                        a.heavy_coords, b.heavy_coords, contact_lo, contact_hi
                    )
                    continue
                self.stats["computed_exact"] += 1
                n_clash = clash_count(a.heavy_coords, b.heavy_coords, clash_cutoff)
                if n_clash:
                    self._clashes[(i, j)] = n_clash
                n_contact = contact_count(
                    a.heavy_coords, b.heavy_coords, contact_lo, contact_hi
                )
                if n_contact:
                    self._contacts[(i, j)] = n_contact
                if n_clash > max_clashes:
                    self.conflict[i, j] = True
                    self.conflict[j, i] = True

    def clashes(self, i: int, j: int) -> int:
        return self._clashes.get((i, j) if i < j else (j, i), 0)

    def contacts(self, i: int, j: int) -> int:
        return self._contacts.get((i, j) if i < j else (j, i), 0)

    def conflicts(self, i: int, j: int) -> bool:
        return bool(self.conflict[i, j])

    def feasible(self, members: list[int], candidate: int) -> bool:
        """Whether ``candidate`` can join ``members`` without a hard conflict."""
        if not members:
            return True
        return not bool(self.conflict[candidate, members].any())
