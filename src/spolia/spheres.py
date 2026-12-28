"""Read a file of user-defined regions once for validation, hashing and use."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from spolia.core.errors import InputFormatInvalid, InputUnreadable


@dataclass(frozen=True, slots=True)
class Spheres:
    path: Path
    centres: tuple[tuple[float, float, float], ...]
    radii: tuple[float, ...]
    assign_within: float
    digest: str


def _number(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError("expected a finite number")
    return float(value)


def read_spheres(path: Path, *, assign_within: float = 5.0) -> Spheres:
    """Validate the same bytes that determine the cache key, without NumPy."""
    try:
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = path.read_bytes()
    except (OSError, ValueError) as exc:
        raise InputUnreadable(
            "Cannot read the sphere definitions.", details={"path": str(path)}
        ) from exc

    centres = []
    radii = []
    try:
        data = json.loads(raw)
        spheres = data.get("spheres") if isinstance(data, dict) else data
        if not isinstance(spheres, list) or not spheres:
            raise ValueError("expected a non-empty list of spheres")
        for sphere in spheres:
            coords = sphere
            radius = assign_within
            if isinstance(sphere, dict):
                coords = sphere.get("center", sphere.get("centre"))
                if "center" not in sphere and "centre" not in sphere:
                    coords = [sphere.get(k) for k in ("x", "y", "z")]
                radius = sphere.get("radius", assign_within)
            if not isinstance(coords, list) or len(coords) != 3:
                raise ValueError("expected three coordinates")
            centre = (_number(coords[0]), _number(coords[1]), _number(coords[2]))
            radius = _number(radius)
            if radius <= 0:
                raise ValueError("expected a positive radius")
            centres.append(centre)
            radii.append(radius)
    except (ValueError, OverflowError, RecursionError) as exc:
        raise InputFormatInvalid(
            "Invalid sub-pocket sphere definitions.",
            details={"path": str(path), "reason": str(exc)},
            hint="Ask the human for JSON spheres with a three-coordinate center and positive radius.",
        ) from exc
    return Spheres(
        path=path,
        centres=tuple(centres),
        radii=tuple(radii),
        assign_within=assign_within,
        digest=f"sha256:{hashlib.sha256(raw).hexdigest()}",
    )
