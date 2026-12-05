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

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from spolia.core.hashing import digest
from spolia.geometry import Grid, Pose


@dataclass(slots=True)
class Subpockets:
    """A labelling of space into ``m`` sub-pockets."""

    method: str
    params: dict[str, Any]
    centres: list[tuple[float, float, float]] = field(default_factory=list)
    radii: list[float] = field(default_factory=list)
    assign_within: float = 5.0

    @property
    def count(self) -> int:
        return len(self.centres)

    def label(self, point: np.ndarray) -> int:
        """Nearest sub-pocket the point actually falls inside, else -1.

        The tolerance is **per sub-pocket**, not global. Sub-pocket extents
        vary (4.2-8.2 A on the 1IEP fixture), and a single global radius
        mislabels poses that sit genuinely inside a larger lobe: measured on
        that fixture, a pose 6.23 A from a centre of radius 7.75 was being
        called unassigned, which silently weakened the coverage objective.
        ``assign_within`` is a floor for tiny lobes, not a cap.
        """
        if not self.centres:
            return -1
        centres = np.asarray(self.centres, dtype=np.float64)
        d = np.linalg.norm(centres - np.asarray(point, dtype=np.float64), axis=1)
        radii = np.asarray(
            self.radii
            if len(self.radii) == len(self.centres)
            else [self.assign_within] * len(self.centres),
            dtype=np.float64,
        )
        tolerance = np.maximum(radii, self.assign_within)
        inside = d <= tolerance
        if not inside.any():
            return -1
        # Among the sub-pockets it falls inside, the nearest centre wins.
        masked = np.where(inside, d, np.inf)
        return int(np.argmin(masked))

    def labelled_counts(self, poses: list[Pose]) -> dict[int, int]:
        """How many poses landed in each sub-pocket, including -1."""
        counts: dict[int, int] = {}
        for p in poses:
            counts[p.subpocket] = counts.get(p.subpocket, 0) + 1
        return counts

    def occupied(self, poses: list[Pose]) -> int:
        """Sub-pockets that actually hold at least one pose.

        This, not :attr:`count`, is what the set objective can work with: a
        decomposition can find five lobes while only two of them contain any
        docked pose.
        """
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
        payload["digest"] = digest("subpockets.v1", payload)
        return payload

    @property
    def digest(self) -> str:
        return str(self.to_dict()["digest"])

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        tmp.replace(path)

    @classmethod
    def read(cls, path: Path) -> Subpockets | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        return cls(
            method=data.get("method", "file"),
            params=data.get("params", {}),
            centres=[tuple(c) for c in data.get("centres", [])],
            radii=data.get("radii", []),
            assign_within=data.get("assign_within", 5.0),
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
    target_extent: float = 6.0,
) -> Subpockets:
    """Cluster the empty space inside the box by connectivity, then by size.

    Independent of the scoring function, so the coverage term cannot reward the
    scoring function's own biases. Empty voxels are those far enough from any
    receptor atom to admit a probe; eroding then taking connected components
    separates lobes joined only by a narrow neck.

    Connectivity alone is not enough. A kinase cleft is one connected region,
    so it comes back as a single lobe ~20 A across -- measured on the 1IEP
    fixture -- and a "sub-pocket" that large cannot discriminate between poses.
    Components wider than ``target_extent`` are therefore split by k-means on
    their voxels into fragment-scale pieces, which is what the coverage term
    needs to mean anything.
    """
    grid = Grid.for_box(center, size, pitch=pitch)
    nx, ny, nz = grid.dims
    occupied = np.zeros(grid.n_voxels, dtype=bool)
    if receptor_heavy.size:
        radius = probe
        reach = int(np.ceil(radius / pitch))
        offsets = np.arange(-reach, reach + 1)
        di, dj, dk = np.meshgrid(offsets, offsets, offsets, indexing="ij")
        shell = np.stack([di.ravel(), dj.ravel(), dk.ravel()], axis=1)
        shell = shell[np.linalg.norm(shell * pitch, axis=1) <= radius]
        base = np.floor((receptor_heavy.astype(np.float64) - grid.origin) / pitch).astype(
            np.int64
        )
        dims = np.asarray(grid.dims)
        for off in shell:
            ijk = base + off
            ok = np.all((ijk >= 0) & (ijk < dims), axis=1)
            if not ok.any():
                continue
            sel = ijk[ok]
            occupied[(sel[:, 0] * ny + sel[:, 1]) * nz + sel[:, 2]] = True

    free = (~occupied).reshape(nx, ny, nz)
    for _ in range(max(0, erode)):
        free = _erode(free)
    labels, n_found = _connected_components(free)

    centres: list[tuple[float, float, float]] = []
    radii: list[float] = []
    sizes: list[int] = []
    components = 0
    for lab in range(1, n_found + 1):
        idx = np.argwhere(labels == lab)
        if idx.shape[0] < min_voxels:
            continue
        components += 1
        points = idx * pitch + grid.origin + pitch / 2.0
        for sub in _split_to_scale(points, target_extent=target_extent):
            centre = sub.mean(axis=0)
            centres.append((float(centre[0]), float(centre[1]), float(centre[2])))
            radii.append(float(np.linalg.norm(sub - centre, axis=1).max()))
            sizes.append(int(sub.shape[0]))

    order = np.argsort(sizes)[::-1][:max_pockets]
    return Subpockets(
        method="receptor",
        params={
            "pitch": pitch,
            "probe": probe,
            "erode": erode,
            "min_voxels": min_voxels,
            "max_pockets": max_pockets,
            "target_extent": target_extent,
            "voxels_free": int(free.sum()),
            "connected_components": components,
        },
        centres=[centres[i] for i in order],
        radii=[radii[i] for i in order],
        # Half the target extent: a pose whose centroid is further than that
        # from every sub-pocket centre is genuinely between them, and label -1
        # is the honest answer.
        assign_within=target_extent,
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
    """User-supplied spheres: the escape hatch a chemist will actually use."""
    data = json.loads(Path(path).read_text())
    spheres = data if isinstance(data, list) else data.get("spheres", [])
    centres: list[tuple[float, float, float]] = []
    radii: list[float] = []
    for s in spheres:
        if isinstance(s, dict):
            c = s.get("center") or s.get("centre") or [s.get("x"), s.get("y"), s.get("z")]
            centres.append((float(c[0]), float(c[1]), float(c[2])))
            radii.append(float(s.get("radius", assign_within)))
        else:
            centres.append((float(s[0]), float(s[1]), float(s[2])))
            radii.append(assign_within)
    return Subpockets(
        method="file",
        params={"path": str(path), "spheres": len(centres)},
        centres=centres,
        radii=radii,
        assign_within=assign_within,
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
            for di, dj, dk in (
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ):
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
        queue = list(neighbours[i])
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


def _split_to_scale(
    points: np.ndarray, *, target_extent: float, max_parts: int = 6
) -> list[np.ndarray]:
    """Split one cavity lobe into fragment-scale pieces.

    A lobe much wider than a fragment is not a sub-pocket in any useful sense,
    so it is divided by k-means on its voxel coordinates. Deterministic: the
    initial centres are the points furthest apart, not random.
    """
    centre = points.mean(axis=0)
    extent = float(np.linalg.norm(points - centre, axis=1).max())
    if extent <= target_extent or points.shape[0] < 4:
        return [points]
    parts = min(max_parts, max(2, round(extent / target_extent)))
    labels = _kmeans(points, parts)
    out = [points[labels == c] for c in range(parts)]
    return [p for p in out if p.shape[0] >= 2] or [points]


def _kmeans(points: np.ndarray, k: int, *, iterations: int = 40) -> np.ndarray:
    """Lloyd's algorithm with deterministic furthest-point seeding."""
    n = points.shape[0]
    if k >= n:
        return np.arange(n)
    # Seed 0 is the point furthest from the mean; each later seed is the point
    # furthest from all chosen seeds. No randomness, so runs reproduce.
    seeds = [int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    while len(seeds) < k:
        d = np.min(
            np.linalg.norm(points[:, None, :] - points[seeds][None, :, :], axis=2),
            axis=1,
        )
        seeds.append(int(np.argmax(d)))
    centres = points[seeds].astype(np.float64)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iterations):
        d = np.linalg.norm(points[:, None, :] - centres[None, :, :], axis=2)
        new_labels = np.argmin(d, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            sel = points[labels == c]
            if sel.shape[0]:
                centres[c] = sel.mean(axis=0)
    return labels
