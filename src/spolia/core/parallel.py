"""Worker-count resolution.

``os.cpu_count()`` reports the host's core count even inside a ``--cpus 8``
container, and the resulting oversubscription presents as "docking is
mysteriously slow". ``--jobs 0`` therefore takes the minimum of the CPU
affinity mask and the cgroup quota.
"""

from __future__ import annotations

import os
from pathlib import Path

_CGROUP_V2 = Path("/sys/fs/cgroup/cpu.max")
_CGROUP_V1_QUOTA = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
_CGROUP_V1_PERIOD = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")

#: Thread-pinning env vars. Without these, N worker processes each spawn an
#: OpenMP/BLAS pool and thrash a many-core machine.
THREAD_PINS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def affinity_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # pragma: no cover - non-Linux
        return max(1, os.cpu_count() or 1)


def cgroup_quota() -> float | None:
    """Effective CPU limit from cgroup v2 or v1, or ``None`` if unlimited."""
    try:
        if _CGROUP_V2.is_file():
            quota, _, period = _CGROUP_V2.read_text().strip().partition(" ")
            if quota == "max":
                return None
            return max(1.0, int(quota) / int(period))
        if _CGROUP_V1_QUOTA.is_file() and _CGROUP_V1_PERIOD.is_file():
            quota = int(_CGROUP_V1_QUOTA.read_text().strip())
            if quota <= 0:
                return None
            return max(1.0, quota / int(_CGROUP_V1_PERIOD.read_text().strip()))
    except (OSError, ValueError):
        return None
    return None


def resolve_jobs(requested: int = 0) -> int:
    """Resolve ``--jobs``; ``0`` means auto."""
    usable = affinity_cpus()
    quota = cgroup_quota()
    if quota is not None:
        usable = min(usable, int(quota))
    usable = max(1, usable)
    if requested <= 0:
        return usable
    return requested


def pin_threads(env: dict[str, str] | None = None) -> dict[str, str]:
    """Apply thread pins to ``env`` (defaults to ``os.environ``)."""
    target = os.environ if env is None else env
    for k, v in THREAD_PINS.items():
        target.setdefault(k, v)
    return dict(target) if env is not None else dict(os.environ)
