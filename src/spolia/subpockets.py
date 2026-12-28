"""Sub-pocket decomposition.

Coverage is rewarded for occupying *distinct* sub-pockets, so how those are
defined matters. Two caveats belong in the open:

* Defining them from pose hot spots is **circular** -- the hot spots come from
  the same scoring function being optimized, so the coverage term would partly
  reward that function's own biases. The receptor route avoids this and is the
  default when it can be used.
* Centroid clustering is poor for elongated or forked pockets: a long groove
  with room for three fragments collapses into one "sub-pocket". Voxel
  connectivity handles that correctly, which is the main reason to prefer it.
"""

from __future__ import annotations

import itertools
import json
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from spolia.core.hashing import digest
from spolia.geometry import Grid, Pose
from spolia.spheres import Spheres, read_spheres

# A ray is blocked if it reaches the probe-excluded receptor volume before
# leaving the box. Open grooves may have a few clear directions.
_RAYS = tuple(d for d in itertools.product((-1, 0, 1), repeat=3) if any(d))
_NEIGHBOURS = tuple(d for d in _RAYS if sum(map(abs, d)) == 1)
_MIN_SEPARATION = 4.5  # Angstrom between centres in one connected component


def cache_version(method: str) -> str:
    return "subpockets.v4" if method == "receptor" else "subpockets.v2"


def _digest(data: dict[str, Any]) -> str:
    return digest(cache_version(data["method"]), data)


@dataclass(slots=True)
class Subpockets:
    """A labelling of space into ``m`` sub-pockets."""

    method: str
    params: dict[str, Any]
    centres: list[tuple[float, float, float]] = field(default_factory=list)
    radii: list[float] = field(default_factory=list)
    assign_within: float = 5.0
    # The receptor route stores every retained voxel exactly once.
    voxel_indices: list[list[int]] = field(default_factory=list)
    _voxel_labels: dict[int, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._voxel_labels = {
            index: label
            for label, group in enumerate(self.voxel_indices)
            for index in group
        }

    @property
    def indices(self) -> np.ndarray:
        """Cavity voxels in grid order, independent of the partition."""
        return np.asarray(sorted(self._voxel_labels), dtype=np.intp)

    @property
    def count(self) -> int:
        return len(self.centres)

    def label(self, point: np.ndarray) -> int:
        """Assign by cavity voxel then nearest eligible centre, or -1.

        Receptor extents describe the regions. They do not enlarge the
        fallback radius for points outside the cavity.
        """
        if not self.centres:
            return -1
        point = np.asarray(point, dtype=np.float64)
        if self._voxel_labels:
            ijk = np.floor(
                (point - np.asarray(self.params["grid_origin"])) / self.params["pitch"]
            ).astype(np.int64)
            dims = self.params["grid_dims"]
            if np.all((ijk >= 0) & (ijk < dims)):
                index = int(np.ravel_multi_index(tuple(ijk), dims))
                if index in self._voxel_labels:
                    return self._voxel_labels[index]
        centres = np.asarray(self.centres, dtype=np.float64)
        d = np.linalg.norm(centres - point, axis=1)
        if self.method == "receptor":
            nearest = int(np.argmin(d))
            return nearest if d[nearest] <= self.assign_within else -1
        radii = np.asarray(
            self.radii
            if len(self.radii) == len(self.centres)
            else [self.assign_within] * len(self.centres),
            dtype=np.float64,
        )
        # File radii are explicit boundaries. assign_within supplies only
        # the default when a sphere omitted its radius.
        tolerance = (
            radii if self.method == "file" else np.maximum(radii, self.assign_within)
        )
        inside = d <= tolerance
        if not inside.any():
            return -1
        masked = np.where(inside, d, np.inf)
        return int(np.argmin(masked))

    def labelled_counts(self, poses: list[Pose]) -> dict[int, int]:
        """How many poses landed in each sub-pocket, including -1."""
        counts: dict[int, int] = {}
        for p in poses:
            counts[p.subpocket] = counts.get(p.subpocket, 0) + 1
        return counts

    def occupied(self, poses: list[Pose]) -> int:
        """Regions with candidates, used to decide if exclusivity is possible."""
        return len({p.subpocket for p in poses if p.subpocket >= 0})

    def label_all(self, poses: list[Pose]) -> None:
        for p in poses:
            p.subpocket = self.label(p.centroid)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "method": self.method,
            "params": self.params,
            "count": self.count,
            "centres": [list(c) for c in self.centres],
            "radii": self.radii,
            "assign_within": self.assign_within,
        }
        if self.voxel_indices:
            payload["voxel_indices"] = self.voxel_indices
        payload["digest"] = _digest(payload)
        return payload

    @property
    def digest(self) -> str:
        return str(self.to_dict()["digest"])

    def write(self, path: Path) -> None:
        from spolia.core.atomic import write_json

        write_json(path, self.to_dict())

    @classmethod
    def read(cls, path: Path) -> Subpockets | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text())
            if not isinstance(data, dict) or "method" not in data:
                return None
            stored_digest = data.pop("digest", None)
            if stored_digest != _digest(data):
                return None
        except (OSError, ValueError, RecursionError):
            return None
        return cls(
            method=data["method"],
            params=data.get("params", {}),
            centres=[tuple(c) for c in data.get("centres", [])],
            radii=data.get("radii", []),
            assign_within=data.get("assign_within", 5.0),
            voxel_indices=data.get("voxel_indices", []),
        )


def _blocked_rays(occupied: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Count occluded lattice directions without treating box faces as walls."""
    counts = np.zeros(len(points), dtype=np.uint8)
    dims = np.asarray(occupied.shape)
    for direction in _RAYS:
        indices = np.arange(len(points))
        step = np.asarray(direction)
        distance = 1
        while indices.size:
            probes = points[indices] + distance * step
            valid = np.all((probes >= 0) & (probes < dims), axis=1)
            indices = indices[valid]
            hit = occupied[tuple(probes[valid].T)]
            counts[indices[hit]] += 1
            indices = indices[~hit]
            distance += 1
    return counts


@dataclass(slots=True)
class Cavity:
    """All retained voxels in grid order, before assigning sub-pocket labels."""

    grid: Grid
    indices: np.ndarray
    components: np.ndarray
    params: dict[str, Any]

    @property
    def count(self) -> int:
        return int(self.params["connected_components"])


def receptor_cavity(
    *,
    receptor_heavy: np.ndarray,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    pitch: float = 1.0,
    probe: float = 2.4,
    erode: int = 1,
    min_voxels: int = 20,
    min_blocked_rays: int = 20,
) -> Cavity:
    """Find buried, probe-accessible voxels without using any docked poses.

    Erosion separates lobes joined only by a narrow neck. Counting blocked
    rays before finding components lets open grooves survive even when they
    connect to the edge of the box.
    """
    grid = Grid.for_box(center, size, pitch=pitch)
    occupied = (
        np.unpackbits(grid.dilated_mask(receptor_heavy, probe), count=grid.n_voxels)
        .reshape(grid.dims)
        .astype(bool)
    )
    free = ~occupied
    for _ in range(max(0, erode)):
        free = _erode(free)
    probes = np.argwhere(free)
    buried = np.zeros_like(free)
    if receptor_heavy.size and probes.size:
        keep = _blocked_rays(occupied, probes) >= min_blocked_rays
        buried[tuple(probes[keep].T)] = True
    labels, _ = _connected_components(buried)
    sizes = np.bincount(labels.ravel())
    eligible = sizes >= min_voxels
    eligible[0] = False  # background
    indices = np.flatnonzero(eligible[labels])
    return Cavity(
        grid=grid,
        indices=indices,
        components=labels.ravel()[indices],
        params={
            "pitch": pitch,
            "probe": probe,
            "erode": erode,
            "min_voxels": min_voxels,
            "grid_origin": grid.origin.tolist(),
            "grid_dims": list(grid.dims),
            "ray_count": len(_RAYS),
            "min_blocked_rays": min_blocked_rays,
            "voxels_free": int(free.sum()),
            "voxels_buried": int(buried.sum()),
            "voxels_cavity": int(indices.size),
            "connected_components": int(eligible.sum()),
        },
    )


def from_receptor(
    *,
    receptor_heavy: np.ndarray,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    pitch: float = 1.0,
    probe: float = 2.4,
    erode: int = 1,
    min_voxels: int = 20,
    max_pockets: int = 8,
    min_blocked_rays: int = 20,
) -> Subpockets:
    """Partition every retained component within a shared region budget."""
    from spolia.core.errors import NoSubpockets

    cavity = receptor_cavity(
        receptor_heavy=receptor_heavy,
        center=center,
        size=size,
        pitch=pitch,
        probe=probe,
        erode=erode,
        min_voxels=min_voxels,
        min_blocked_rays=min_blocked_rays,
    )
    if cavity.count > max_pockets:
        raise NoSubpockets(
            f"The cavity has {cavity.count} disconnected components, but "
            f"--max-pockets allows only {max_pockets} regions.",
            details={"connected_components": cavity.count, "max_pockets": max_pockets},
            hint=(
                f"Set select.max_pockets to at least {cavity.count}. Inspect the regions "
                f"with spolia subpockets build --subpockets receptor "
                f"--min-blocked-rays {min_blocked_rays} --voxel-spacing {pitch} "
                f"--max-pockets {cavity.count} --json"
            ),
        )

    grid = cavity.grid
    components = [
        np.column_stack(
            np.unravel_index(cavity.indices[cavity.components == lab], grid.dims)
        )
        for lab in np.unique(cavity.components)
    ]
    regions = _partition(
        components, max_pockets=max_pockets, min_voxels=min_voxels, pitch=pitch
    )
    centres: list[tuple[float, float, float]] = []
    radii: list[float] = []
    voxels: list[list[int]] = []
    for region in sorted(regions, key=len, reverse=True):
        points = (region + 0.5) * pitch + grid.origin
        centre = points.mean(axis=0)
        centres.append((float(centre[0]), float(centre[1]), float(centre[2])))
        radii.append(float(np.linalg.norm(points - centre, axis=1).max()))
        voxels.append(np.ravel_multi_index(tuple(region.T), grid.dims).tolist())
    return Subpockets(
        method="receptor",
        params={
            **cavity.params,
            "max_pockets": max_pockets,
            "min_centre_distance": _MIN_SEPARATION,
            "voxels_labelled": sum(map(len, voxels)),
        },
        centres=centres,
        radii=radii,
        assign_within=3.0,
        voxel_indices=voxels,
    )


def from_poses(
    poses: list[Pose],
    *,
    top_fraction: float = 0.2,
    eps: float = 2.5,
    min_samples: int = 15,
    assign_within: float = 5.0,
    max_pockets: int = 8,
) -> Subpockets:
    """Cluster pose centroids. A fallback, and circular by construction.

    Hot spots are defined by the same scoring function that the set objective
    optimizes, so the coverage term partly rewards that function's own biases.
    Prefer ``from_receptor`` when a cavity decomposition is available.
    """
    if not poses:
        return Subpockets(method="poses", params={}, assign_within=assign_within)
    ranked = sorted(poses, key=lambda p: p.inter)
    keep = ranked[: max(min_samples, int(len(ranked) * top_fraction))]
    points = np.asarray([p.centroid for p in keep], dtype=np.float64)
    labels = _dbscan(points, eps=eps, min_samples=min_samples)

    centres: list[tuple[float, float, float]] = []
    sizes: list[int] = []
    for lab in sorted(set(labels) - {-1}):
        sel = points[labels == lab]
        medoid = sel[int(np.argmin(np.linalg.norm(sel - sel.mean(axis=0), axis=1)))]
        centres.append((float(medoid[0]), float(medoid[1]), float(medoid[2])))
        sizes.append(int(sel.shape[0]))

    order = np.argsort(sizes)[::-1][:max_pockets]
    return Subpockets(
        method="poses",
        params={
            "top_fraction": top_fraction,
            "eps": eps,
            "min_samples": min_samples,
            "circular": True,
            "note": ("hot spots are defined by the scoring function being optimized"),
        },
        centres=[centres[i] for i in order],
        radii=[eps] * len(order),
        assign_within=assign_within,
    )


def from_file(path: Path, *, assign_within: float = 5.0) -> Subpockets:
    """Load user-supplied regions from a JSON sphere file."""
    return from_spheres(read_spheres(path, assign_within=assign_within))


def from_spheres(spheres: Spheres) -> Subpockets:
    """Use the same sphere definitions that were validated for the cache key."""
    return Subpockets(
        method="file",
        params={"path": str(spheres.path), "spheres": len(spheres.centres)},
        centres=list(spheres.centres),
        radii=list(spheres.radii),
        assign_within=spheres.assign_within,
    )


# --- small local implementations, to avoid a scikit-learn dependency --------


def _erode(mask: np.ndarray) -> np.ndarray:
    """6-neighbour erosion."""
    out = mask.copy()
    for axis in range(3):
        for shift in (1, -1):
            out &= np.roll(mask, shift, axis=axis)
    # Roll wraps around; clear the faces so the box edge is never "inside".
    out[0, :, :] = out[-1, :, :] = False
    out[:, 0, :] = out[:, -1, :] = False
    out[:, :, 0] = out[:, :, -1] = False
    return out


def _connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """6-connectivity labelling by iterative flood fill."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    current = 0
    nx, ny, nz = mask.shape
    for start in zip(*np.nonzero(mask), strict=True):
        if labels[start]:
            continue
        current += 1
        stack = [start]
        labels[start] = current
        while stack:
            i, j, k = stack.pop()
            for di, dj, dk in _NEIGHBOURS:
                a, b, c = i + di, j + dj, k + dk
                if (
                    0 <= a < nx
                    and 0 <= b < ny
                    and 0 <= c < nz
                    and mask[a, b, c]
                    and not labels[a, b, c]
                ):
                    labels[a, b, c] = current
                    stack.append((a, b, c))
    return labels, current


def _dbscan(points: np.ndarray, *, eps: float, min_samples: int) -> np.ndarray:
    """Minimal DBSCAN; the point counts here are in the hundreds."""
    n = points.shape[0]
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels
    dists = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    neighbours = [np.flatnonzero(dists[i] <= eps) for i in range(n)]
    visited = np.zeros(n, dtype=bool)
    cluster = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        if len(neighbours[i]) < min_samples:
            continue
        labels[i] = cluster
        queue = [int(point) for point in neighbours[i]]
        while queue:
            j = queue.pop()
            if not visited[j]:
                visited[j] = True
                if len(neighbours[j]) >= min_samples:
                    queue.extend(int(x) for x in neighbours[j])
            if labels[j] == -1:
                labels[j] = cluster
        cluster += 1
    return labels


def _grow_regions(
    neighbours: list[list[int]], seeds: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-source BFS. Earlier seeds win ties, so each region stays connected."""
    owner = [-1] * len(neighbours)
    distance = [0] * len(neighbours)
    queue = deque(seeds)
    for label, seed in enumerate(seeds):
        owner[seed] = label
    while queue:
        i = queue.popleft()
        for j in neighbours[i]:
            if owner[j] < 0:
                owner[j] = owner[i]
                distance[j] = distance[i] + 1
                queue.append(j)
    return np.asarray(owner), np.asarray(distance)


@dataclass(slots=True)
class _Partition:
    regions: list[np.ndarray]
    farthest: int


def _options(
    points: np.ndarray, *, limit: int, min_voxels: int, pitch: float
) -> Iterator[_Partition]:
    """Yield each admissible partition of one connected component in size order."""
    limit = min(limit, len(points) // min_voxels)
    if limit == 1:
        yield _Partition([points], 0)
        return

    index = {tuple(point): i for i, point in enumerate(points.tolist())}
    neighbours = [
        [index[q] for a, b, c in _NEIGHBOURS if (q := (x + a, y + b, z + c)) in index]
        for x, y, z in index
    ]
    # Points are in flat grid order. Tied distances select the first index.
    # Scale the displacement by n to preserve exact ties at the centroid.
    delta = points * len(points) - points.sum(axis=0)
    seeds = [int(np.argmin(np.linalg.norm(delta, axis=1)))]
    for k in range(1, limit + 1):
        owner, distance = _grow_regions(neighbours, seeds)
        farthest = int(np.argmax(distance))
        seeds.append(farthest)
        # A new seed repartitions its neighbours, so a rejected k need not
        # rule out a larger k. Always consider the remaining candidates.
        if np.bincount(owner).min() < min_voxels:
            continue
        regions = [points[owner == i] for i in range(k)]
        centres = [region.mean(axis=0) for region in regions]
        if any(
            np.linalg.norm(a - b) * pitch < _MIN_SEPARATION
            for a, b in itertools.combinations(centres, 2)
        ):
            continue
        yield _Partition(regions, int(distance[farthest]))


def _partition(
    components: list[np.ndarray], *, max_pockets: int, min_voxels: int, pitch: float
) -> list[np.ndarray]:
    """Reserve a region per component, then prioritise the longest unserved path."""
    spare = max_pockets - len(components)
    options = [
        _options(points, limit=spare + 1, min_voxels=min_voxels, pitch=pitch)
        for points in components
    ]
    current = [next(it) for it in options]
    active = list(range(len(components)))
    while spare and active:
        i = max(active, key=lambda i: current[i].farthest)
        candidate = next(options[i], None)
        if candidate is None or len(candidate.regions) - len(current[i].regions) > spare:
            active.remove(i)
            continue
        spare -= len(candidate.regions) - len(current[i].regions)
        current[i] = candidate
    return [region for group in current for region in group.regions]
