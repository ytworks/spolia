"""``spolia calibrate`` -- tune the pipeline's own parameters with Optuna.

This is the most defensible use of Optuna in the product. Set selection is a
modular, pairwise-constrained problem where a surrogate struggles (TPE has been
measured tying with random search on it). Hyperparameter tuning against a
retrospective benchmark is the opposite: a genuinely black-box objective over
continuous and ordinal knobs, which is exactly what TPE is for.

The objective is **pose recovery**, not score: given reference poses for
fragments known to bind, how often does the configuration put a fragment within
an RMSD cutoff of where crystallography found it. Optimizing the score instead
would be circular -- it would tune the weights to make the weights look good.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

#: Standard pose-prediction success criterion in the docking literature.
DEFAULT_RMSD_CUTOFF = 2.0


@dataclass(slots=True)
class Reference:
    """One fragment whose bound pose is known."""

    fragment_id: str
    coords: np.ndarray  # (n_heavy, 3)

    @property
    def centroid(self) -> np.ndarray:
        return self.coords.mean(axis=0)


@dataclass(slots=True)
class Benchmark:
    """Reference poses to calibrate against."""

    references: list[Reference]
    rmsd_cutoff: float = DEFAULT_RMSD_CUTOFF
    source: str = ""

    @property
    def fragment_ids(self) -> set[str]:
        return {r.fragment_id for r in self.references}

    @classmethod
    def from_json(cls, path: Path) -> Benchmark:
        """Load references from JSON.

        Shape::

            {"rmsd_cutoff": 2.0,
             "references": [{"fragment_id": "...", "coords": [[x,y,z], ...]}]}
        """
        data = json.loads(Path(path).read_text())
        refs = [
            Reference(
                fragment_id=str(entry["fragment_id"]),
                coords=np.asarray(entry["coords"], dtype=np.float64),
            )
            for entry in data.get("references", [])
        ]
        return cls(
            references=refs,
            rmsd_cutoff=float(data.get("rmsd_cutoff", DEFAULT_RMSD_CUTOFF)),
            source=str(path),
        )


def symmetry_blind_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """RMSD between two heavy-atom clouds of equal size, in stored order.

    Called symmetry-blind deliberately: a real pose-prediction RMSD accounts
    for topological symmetry (a phenyl ring flipped 180 degrees is the same
    pose), and this does not. It therefore *overestimates* RMSD for symmetric
    fragments, which makes recovery rates a conservative lower bound rather
    than a flattering one.
    """
    if a.shape != b.shape or a.size == 0:
        return math.inf
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))


@dataclass(slots=True)
class RecoveryResult:
    recovered: int
    evaluated: int
    best_rmsds: dict[str, float] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)

    @property
    def rate(self) -> float:
        return self.recovered / self.evaluated if self.evaluated else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "recovered": self.recovered,
            "evaluated": self.evaluated,
            "recovery_rate": round(self.rate, 4),
            "best_rmsd_per_fragment": {
                k: round(v, 3) for k, v in sorted(self.best_rmsds.items())
            },
            "not_in_shortlist": self.missing,
        }


def pose_recovery(
    poses: list[Any],
    benchmark: Benchmark,
) -> RecoveryResult:
    """How many reference fragments have a pose within the RMSD cutoff."""
    by_fragment: dict[str, list[Any]] = {}
    for pose in poses:
        by_fragment.setdefault(pose.fragment_id, []).append(pose)

    best: dict[str, float] = {}
    missing: list[str] = []
    recovered = 0
    for ref in benchmark.references:
        candidates = by_fragment.get(ref.fragment_id)
        if not candidates:
            missing.append(ref.fragment_id)
            continue
        rmsd = min(
            symmetry_blind_rmsd(ref.coords, np.asarray(p.heavy_coords, dtype=np.float64))
            for p in candidates
        )
        best[ref.fragment_id] = rmsd
        if rmsd <= benchmark.rmsd_cutoff:
            recovered += 1
    return RecoveryResult(
        recovered=recovered,
        evaluated=len(benchmark.references),
        best_rmsds=best,
        missing=missing,
    )


#: Parameters worth tuning, with the range each is searched over. Scoring
#: weights and geometric cutoffs only -- nothing that would invalidate the
#: docking cache, so a whole calibration runs without re-docking.
SEARCH_SPACE: dict[str, tuple[str, float, float]] = {
    "le_blend": ("float", 0.0, 1.0),
    "overlap_penalty": ("float", 0.5, 8.0),
    "subpocket_weight": ("float", 0.0, 4.0),
    "link_weight": ("float", 0.0, 3.0),
    "clash_cutoff": ("float", 2.5, 4.0),
    "min_centroid_dist": ("float", 0.0, 6.0),
    "max_affinity": ("float", -7.0, -3.0),
    "min_in_pocket_frac": ("float", 0.5, 1.0),
    "per_subpocket": ("int", 4, 32),
}


@dataclass(slots=True)
class CalibrationResult:
    trials: int
    best_value: float
    best_params: dict[str, Any]
    baseline_value: float
    baseline_params: dict[str, Any]
    history: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, str]] = field(default_factory=list)

    @property
    def improved(self) -> bool:
        return self.best_value > self.baseline_value + 1e-9

    def to_dict(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "objective": "pose_recovery_rate",
            "best_value": round(self.best_value, 4),
            "best_params": self.best_params,
            "baseline_value": round(self.baseline_value, 4),
            "baseline_params": self.baseline_params,
            "improved_on_defaults": self.improved,
            "history": self.history,
        }


def suggest_params(trial: Any, tune: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in tune:
        kind, low, high = SEARCH_SPACE[name]
        if kind == "int":
            out[name] = trial.suggest_int(name, int(low), int(high))
        else:
            out[name] = trial.suggest_float(name, low, high)
    return out


def apply_params(config: Any, params: dict[str, Any]) -> None:
    """Write tuned values onto a config, in place."""
    score_fields = {
        "le_blend",
        "overlap_penalty",
        "subpocket_weight",
        "link_weight",
        "merge_bonus",
    }
    for name, value in params.items():
        if name in score_fields:
            setattr(config.select.score, name, value)
        elif name == "per_subpocket":
            config.select.per_subpocket = int(value)
        else:
            setattr(config.select.constraints, name, value)
