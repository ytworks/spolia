"""Supervised worker pool for docking.

``ProcessPoolExecutor`` is not usable here: Vina's C++ layer can abort a
process outright (we have seen ``write_maps`` raise an uncaught ``file_error``
that kills the interpreter), and a hard worker death takes a
``ProcessPoolExecutor`` down with it. So the pool is explicit: workers
announce the task they are starting, and if one dies the parent attributes the
loss to exactly that ligand and spawns a replacement.

Progress is checkpointed per ligand, so an abort, a timeout or a SIGTERM costs
at most the ligands in flight.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import queue
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from typing import Any

from spolia.docking.worker import DockResult, DockTask, WorkerConfig, worker_main

#: How long to wait for a worker to report readiness before giving up on it.
READY_TIMEOUT_S = 180.0
#: Respawns allowed before concluding the failure is systemic rather than
#: ligand-specific. Without a cap, workers dying at startup -- a bad map
#: prefix, a broken bindings install, a spawn context that cannot import
#: __main__ -- would be respawned forever.
MAX_RESPAWNS_PER_WORKER = 3
_POLL_S = 0.2


class _Worker:
    __slots__ = ("current", "process", "ready", "spawned_at", "started_at", "task_q")

    def __init__(self, process: mp.process.BaseProcess, task_q: Any) -> None:
        self.process = process
        self.task_q = task_q
        self.current: DockTask | None = None
        self.started_at: float = 0.0
        self.spawned_at: float = time.monotonic()
        self.ready: bool = False


def run_pool(
    tasks: Sequence[DockTask],
    cfg: WorkerConfig,
    *,
    jobs: int,
    timeout_per_dock: float = 300.0,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> Iterator[DockResult]:
    """Dock every task, yielding results as they complete.

    Yields exactly one result per task: a worker that dies or exceeds
    ``timeout_per_dock`` produces a failure result rather than vanishing.
    """
    if not tasks:
        return

    n_workers = max(1, min(jobs, len(tasks)))
    ctx = mp.get_context("spawn")
    result_q: Any = ctx.Queue()
    cfg_dict = asdict(cfg)

    pending = list(tasks)
    workers: list[_Worker] = []
    done = failed = respawns = 0
    total = len(tasks)
    max_respawns = MAX_RESPAWNS_PER_WORKER * n_workers

    def spawn() -> _Worker:
        task_q: Any = ctx.Queue()
        proc = ctx.Process(
            target=worker_main, args=(cfg_dict, task_q, result_q), daemon=True
        )
        proc.start()
        return _Worker(proc, task_q)

    def assign(w: _Worker) -> bool:
        if not pending:
            return False
        task = pending.pop(0)
        w.current = task
        w.started_at = time.monotonic()
        w.task_q.put(asdict(task))
        return True

    for _ in range(n_workers):
        workers.append(spawn())

    init_errors: list[str] = []
    try:
        while done + failed < total:
            # 1. Drain whatever the workers have said.
            drained = False
            while True:
                try:
                    kind, payload = result_q.get_nowait()
                except queue.Empty:
                    break
                drained = True
                if kind == "ready":
                    for w in workers:
                        if not w.ready and w.current is None:
                            w.ready = True
                            break
                    continue
                if kind == "init_failed":
                    init_errors.append(str(payload))
                    continue
                if kind == "started":
                    continue
                if kind == "result":
                    result: DockResult = payload
                    for w in workers:
                        if (
                            w.current is not None
                            and w.current.dock_key == result.dock_key
                        ):
                            w.current = None
                            break
                    if result.status == "ok":
                        done += 1
                    else:
                        failed += 1
                    yield result
                    if on_progress:
                        on_progress(done, failed, total)

            # 2. Keep every idle *ready* worker busy.
            #
            # Readiness is a gate, not decoration: a worker that is merely
            # alive may still be initializing and about to die on a bad map
            # prefix or a missing backend. Handing it a ligand first would
            # report an environment problem as a per-ligand failure, and an
            # agent would then retry those ligands forever.
            for w in workers:
                if w.current is None and w.ready and w.process.is_alive():
                    assign(w)

            # 3. Replace dead workers, attributing the loss to their ligand.
            for i, w in enumerate(list(workers)):
                if w.process.is_alive():
                    continue
                lost = w.current
                exitcode = w.process.exitcode
                if not w.ready:
                    init_errors.append(
                        f"a worker exited with code {exitcode} before reporting readiness"
                    )
                if lost is not None:
                    failed += 1
                    yield DockResult(
                        fragment_id=lost.fragment_id,
                        dock_key=lost.dock_key,
                        status="fail_worker",
                        wall_s=round(time.monotonic() - w.started_at, 3),
                        seed=0,
                        error=(
                            f"the docking worker died (exit code {exitcode}) while "
                            f"handling this ligand; Vina can abort a process in "
                            f"its C++ layer"
                        ),
                    )
                    if on_progress:
                        on_progress(done, failed, total)
                if pending or any(x.current is not None for x in workers):
                    respawns += 1
                    if respawns > max_respawns:
                        _fail_systemic(init_errors, n_workers, respawns, done, failed)
                    workers[i] = spawn()
                else:
                    workers.pop(i)

            # 4. Enforce the per-ligand timeout.
            now = time.monotonic()
            for i, w in enumerate(list(workers)):
                if w.current is None or now - w.started_at <= timeout_per_dock:
                    continue
                lost = w.current
                w.process.kill()
                w.process.join(timeout=5)
                failed += 1
                yield DockResult(
                    fragment_id=lost.fragment_id,
                    dock_key=lost.dock_key,
                    status="fail_timeout",
                    wall_s=round(now - w.started_at, 3),
                    seed=0,
                    error=f"exceeded --timeout-per-dock of {timeout_per_dock}s",
                )
                if on_progress:
                    on_progress(done, failed, total)
                workers[i] = spawn()

            # 5. No worker ever became usable: fail once with the shared
            # cause rather than one failure per remaining ligand.
            if not workers or (
                done + failed == 0
                and all(not w.ready for w in workers)
                and all(
                    time.monotonic() - w.spawned_at > READY_TIMEOUT_S for w in workers
                )
            ):
                _fail_systemic(init_errors, n_workers, respawns, done, failed)

            if not drained:
                time.sleep(_POLL_S)
    finally:
        for w in workers:
            with contextlib.suppress(OSError, ValueError):
                w.task_q.put(None)
        for w in workers:
            w.process.join(timeout=5)
            if w.process.is_alive():
                w.process.kill()


def _fail_systemic(
    errors: list[str], jobs: int, respawns: int, done: int, failed: int
) -> None:
    """Raise once for a failure that is clearly not ligand-specific."""
    from spolia.core.errors import ExternalToolFailed

    raise ExternalToolFailed(
        "No docking worker could be kept alive, so this is an environment "
        "problem rather than a problem with particular ligands.",
        details={
            "errors": errors[:5] or ["workers exited without reporting a reason"],
            "jobs": jobs,
            "respawns": respawns,
            "completed": done,
            "failed": failed,
        },
        hint=(
            "Check the docking backend and the affinity maps with "
            "`spolia doctor --json`. If the bindings are missing, install them "
            "with `pip install 'spolia[vina]'` or use the spolia container."
        ),
    )
