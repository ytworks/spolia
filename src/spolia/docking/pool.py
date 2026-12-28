"""Supervised worker pool for docking.

``ProcessPoolExecutor`` is not usable here: Vina's C++ layer can abort a
process outright (we have seen ``write_maps`` raise an uncaught ``file_error``
that kills the interpreter), and a hard worker death takes a
``ProcessPoolExecutor`` down with it. So the pool is explicit: each worker
gets a private pipe and one task at a time. If one dies the parent attributes
the loss to exactly that ligand and spawns a replacement.

Progress is checkpointed per ligand, so an abort, a timeout or a SIGTERM costs
at most the ligands in flight.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, wait

from spolia.docking.worker import DockResult, DockTask, WorkerConfig, worker_main

#: How long to wait for a worker to report readiness before giving up on it.
READY_TIMEOUT_S = 180.0
#: Respawns allowed before concluding the failure is systemic rather than
#: ligand-specific. Without a cap, workers dying at startup -- a bad map
#: prefix, a broken bindings install, a spawn context that cannot import
#: __main__ -- would be respawned forever.
MAX_RESPAWNS_PER_WORKER = 3
_POLL_S = 0.2


@dataclass(slots=True)
class _Worker:
    process: mp.process.BaseProcess
    channel: Connection
    started_at: float = field(default_factory=time.monotonic)
    ready: bool = False
    current: DockTask | None = None
    attempt: int = 0

    def close(self, *, kill: bool = False) -> None:
        if kill and self.process.is_alive():
            self.process.kill()
        self.channel.close()
        self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.process.close()


def run_pool(
    tasks: Sequence[DockTask],
    cfg: WorkerConfig,
    *,
    jobs: int,
    timeout_per_dock: float = 300.0,
    retries: int = 0,
    check_deadline: Callable[[], None] | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> Iterator[DockResult]:
    """Yield one terminal result per dock, after at most ``retries`` extra attempts.

    The connection itself is the worker ID. A retiring worker takes its pipe
    with it, so a late message cannot complete a replacement's task or corrupt
    the stream used by other workers if the process dies during a send.
    """
    if not tasks:
        return
    total = len(tasks)
    if len({task.dock_key for task in tasks}) != total:
        raise ValueError("duplicate dock_key in docking plan")
    n_workers = max(1, min(jobs, total))
    ctx = mp.get_context("spawn")
    pending = deque((task, 0) for task in tasks)
    workers: dict[Connection, _Worker] = {}
    finished: set[str] = set()
    done = failed = respawns = 0
    max_respawns = MAX_RESPAWNS_PER_WORKER * n_workers
    worker_errors: list[str] = []

    def spawn() -> None:
        if check_deadline is not None:
            check_deadline()
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=worker_main, args=(cfg, child), daemon=True)
        try:
            proc.start()
        finally:
            child.close()
        workers[parent] = _Worker(proc, parent)

    try:
        for _ in range(n_workers):
            spawn()
        while len(finished) < total:
            readable = set(wait(list(workers), timeout=_POLL_S))
            for channel, w in list(workers.items()):
                result: DockResult | None = None
                error: str | None = None
                timed_out = False
                # Read queued results before checking timeouts. EOF is also
                # readable, including when a native crash killed the worker.
                if channel in readable or channel.poll():
                    try:
                        kind, attempt, payload = channel.recv()
                    except (EOFError, OSError):
                        error = f"worker disconnected (exit code {w.process.exitcode})"
                    else:
                        if kind == "ready":
                            w.ready = True
                        elif kind == "init_failed":
                            error = str(payload)
                        elif (
                            kind == "result"
                            and w.current is not None
                            and attempt == w.attempt
                            and payload.dock_key == w.current.dock_key
                        ):
                            result = payload
                else:
                    elapsed = time.monotonic() - w.started_at
                    if not w.ready and elapsed > READY_TIMEOUT_S:
                        error = f"worker initialization exceeded {READY_TIMEOUT_S}s"
                    elif w.current is not None and elapsed > timeout_per_dock:
                        timed_out = True
                        error = f"exceeded --timeout-per-dock of {timeout_per_dock}s"

                if error is not None:
                    del workers[channel]
                    worker_errors.append(error)
                    if w.current is not None:
                        result = DockResult(
                            fragment_id=w.current.fragment_id,
                            dock_key=w.current.dock_key,
                            status="fail_timeout" if timed_out else "fail_worker",
                            wall_s=round(time.monotonic() - w.started_at, 3),
                            seed=w.current.seed,
                            error=error,
                        )
                    w.close(kill=True)

                if result is None or result.dock_key in finished:
                    continue
                task, w.current = w.current, None
                assert task is not None
                if result.status != "ok" and w.attempt < retries:
                    if check_deadline is not None:
                        check_deadline()
                    pending.append((task, w.attempt + 1))
                    continue
                finished.add(result.dock_key)
                if result.status == "ok":
                    done += 1
                else:
                    failed += 1
                yield result
                if on_progress:
                    on_progress(done, failed, total)

            for channel, w in list(workers.items()):
                if not pending or not w.ready or w.current is not None:
                    continue
                # Retryable failures never reach the caller. Check before
                # assigning more work even if no terminal result was yielded.
                if check_deadline is not None:
                    check_deadline()
                task, attempt = pending[0]
                try:
                    channel.send((attempt, task))
                except OSError as exc:
                    # Nothing was assigned. Keep the task for a healthy worker.
                    worker_errors.append(str(exc))
                    del workers[channel]
                    w.close(kill=True)
                    continue
                pending.popleft()
                w.current = task
                w.attempt = attempt
                w.started_at = time.monotonic()

            # Startup failures, deaths and timeouts draw on one finite budget.
            # After the limit, let surviving workers finish what they can.
            target = min(n_workers, total - len(finished))
            while len(workers) < target and respawns < max_respawns:
                respawns += 1
                spawn()
            if not workers and pending:
                _fail_systemic(worker_errors, n_workers, respawns, done, failed)
    finally:
        for w in workers.values():
            w.close(kill=w.current is not None or not w.ready)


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
