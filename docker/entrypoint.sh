#!/usr/bin/env bash
# Exec-form entrypoint, so SIGTERM from `docker stop` reaches the Python
# process. The graceful-cancel path in `dock run` depends on that: it flushes
# SQLite and exits 9 so the next run resumes.
set -euo pipefail

# Without these pins, N docking workers each spawn their own OpenMP/BLAS pool
# and oversubscribe the machine, which presents as "docking is mysteriously
# slow". --jobs 0 sizes itself against the cgroup quota separately.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"

# Writable caches for an arbitrary uid: the image is never written at runtime.
export HOME="${HOME:-/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/.cache/matplotlib}"

exec /opt/env/bin/spolia "$@"
