"""``spolia run`` -- chain every stage from a config file.

Takes no stage-specific flags on purpose: one place to look for what a run
does, and no shadowing between the config and a flag that only applies to one
stage. Stage parameters come from the config file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import Counts, Envelope, Status
from spolia.core.errors import InvalidArgument, SpoliaError
from spolia.core.exitcodes import Exit

#: Stage order, matching the dependency DAG in ``spolia schema``.
STAGES = (
    "library-import",
    "library-prepare",
    "receptor-prepare",
    "dock",
    "select",
    "report",
)


@dataclass(slots=True)
class StageOutcome:
    name: str
    status: str
    exit_code: int
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    warnings: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stage": self.name,
            "status": self.status,
            "exit_code": self.exit_code,
        }
        if self.result is not None:
            out["result"] = self.result
        if self.error is not None:
            out["error"] = self.error
        if self.warnings:
            out["warnings"] = self.warnings
        return out


def _slice(from_stage: str, to_stage: str, skip: set[str]) -> list[str]:
    try:
        start = STAGES.index(from_stage)
        stop = STAGES.index(to_stage)
    except ValueError as exc:
        raise InvalidArgument(
            f"Unknown stage; valid stages are {', '.join(STAGES)}.",
            details={"stages": list(STAGES), "from": from_stage, "to": to_stage},
        ) from exc
    if start > stop:
        raise InvalidArgument(
            f"--from {from_stage!r} comes after --to {to_stage!r}.",
            details={"stages": list(STAGES)},
        )
    return [s for s in STAGES[start : stop + 1] if s not in skip]


def _dependents(stage: str) -> set[str]:
    """Stages that cannot run because ``stage`` did not provide its outputs.

    Computed transitively from the same requires/provides DAG ``spolia schema``
    publishes, so ``--stop-on never`` can continue with the stages that are
    genuinely independent instead of stopping at the first failure.
    """
    from spolia.schema.build import STAGES as META

    by_name = {s["name"]: s for s in META}
    failed = by_name.get(stage)
    if failed is None:
        return set()
    missing = set(failed["provides"])
    blocked = {stage}
    changed = True
    while changed:
        changed = False
        for meta in META:
            if meta["name"] in blocked:
                continue
            if set(meta["requires"]) & missing:
                blocked.add(meta["name"])
                missing |= set(meta["provides"])
                changed = True
    return blocked - {stage}


def _body_for(stage: str, handoff: dict[str, Any]) -> Any:
    """The stage implementation, imported lazily to keep startup fast."""
    if stage == "library-import":
        from spolia.cli.library_cmd import import_body

        return import_body
    if stage == "library-prepare":
        from spolia.cli.library_cmd import prepare_body

        return prepare_body
    if stage == "receptor-prepare":
        from spolia.cli.receptor_cmd import prepare_body

        return prepare_body
    if stage == "dock":
        from spolia.cli.dock_cmd import run_body as dock_run

        return dock_run
    if stage == "select":
        from spolia.cli.select_cmd import run_body

        return run_body
    if stage == "report":
        from spolia.cli.report_cmd import build_body

        cfg_formats: list[str] = []
        return lambda ctx: build_body(
            ctx,
            formats=cfg_formats,
            out_dir=None,
            top_k=None,
            # The set the select stage just chose, not whichever sets.json is
            # newest on disk: with a cached selection those differ, and the
            # report then described a different set from the one returned.
            select_key=handoff.get("select_key"),
            title=None,
            include_poses=ctx.config.report.include_poses,
            embed_images=ctx.config.report.embed_images,
        )
    raise InvalidArgument(f"No implementation for stage {stage!r}.")


def run_body(
    ctx: Ctx,
    *,
    from_stage: str,
    to_stage: str,
    skip: list[str],
    stop_on: str,
    force_stage: list[str],
) -> Envelope:
    """Execute the stage slice, reporting each stage as its own mini-envelope."""
    env = ctx.envelope()
    planned = _slice(from_stage, to_stage, set(skip or []))
    forced = set(force_stage or [])

    if ctx.dry_run:
        if "select" in planned and ctx.config.select.subpockets == "file":
            from spolia.select.keys import configured_spheres

            configured_spheres(ctx.config.select)
        env.result = {
            "dry_run": True,
            "stages_planned": planned,
            "skipped": list(skip or []),
            "note": (
                "Per-stage plans and estimates come from each stage's own "
                "--dry-run; this lists the slice that would execute."
            ),
        }
        return env

    outcomes: list[StageOutcome] = []
    handoff: dict[str, Any] = {}
    blocked: dict[str, str] = {}
    ok = failed = 0
    for stage in planned:
        if stage in blocked:
            outcomes.append(
                StageOutcome(
                    name=stage,
                    status="skipped",
                    exit_code=0,
                    result={"reason": blocked[stage]},
                )
            )
            ctx.log(f"==> {stage}: skipped ({blocked[stage]})", level=0)
            continue
        # A whole-run --timeout is checked between stages, so the stages that
        # did finish keep their results.
        ctx.check_deadline(done=ok + failed, total=len(planned))
        ctx.log(f"==> {stage}", level=0)
        stage_ctx = _stage_ctx(ctx, stage, forced)
        try:
            stage_env = _body_for(stage, handoff)(stage_ctx)
            stage_env.finish()
            payload = stage_env.to_dict()
            outcomes.append(
                StageOutcome(
                    name=stage,
                    status=payload.get("status", "ok"),
                    exit_code=int(payload.get("exit_code", 0)),
                    result=payload.get("result"),
                    warnings=payload.get("warnings"),
                )
            )
            for warning in stage_env.warnings:
                env.warn(warning.code, warning.message, warning.hint, warning.count)
            if int(payload.get("exit_code", 0)) == 0:
                ok += 1
                if stage == "select" and stage_env.cache is not None:
                    # A cached selection predating full keys is addressable
                    # only by the directory name verified by select run.
                    handoff["select_key"] = (stage_env.result or {}).get(
                        "select_key", stage_env.cache.key
                    )
            else:
                failed += 1
                if stop_on == "error":
                    break
                for name in _dependents(stage):
                    blocked.setdefault(name, f"{stage} did not complete")
        except SpoliaError as exc:
            outcomes.append(
                StageOutcome(
                    name=stage,
                    status="error",
                    exit_code=int(exc.exit_code),
                    error=exc.to_dict(),
                )
            )
            failed += 1
            if stop_on != "error":
                # --stop-on never means "do what is still possible", so only
                # the stages that needed this one's outputs are skipped.
                for name in _dependents(stage):
                    blocked.setdefault(name, f"{stage} failed")
                continue
            # The stage's own error is the useful one, so it is surfaced as
            # the run's error rather than a generic "a stage failed".
            env.error = {
                **exc.to_dict(),
                "details": {
                    **exc.details,
                    "stage": stage,
                    "stages_completed": [o.name for o in outcomes[:-1]],
                    "stages_remaining": planned[planned.index(stage) + 1 :],
                },
            }
            env.status = Status.ERROR
            env.exit_code = exc.exit_code
            env.partial_result = {"stages": [o.to_dict() for o in outcomes]}
            env.suggest("spolia status --json", "See which stages completed.")
            return env

    env.counts = Counts(total=len(planned), done=ok, failed=failed)
    env.result = {
        "stages_planned": planned,
        "stages": [o.to_dict() for o in outcomes],
    }
    if failed:
        env.status = Status.PARTIAL
        env.exit_code = Exit.PARTIAL
    env.suggest("spolia status --json", "Confirm the final project state.")
    return env


def _stage_ctx(ctx: Ctx, stage: str, forced: set[str]) -> Ctx:
    """A per-stage context, so ``--force-stage`` applies to one stage only.

    ``--force`` is deliberately never cascaded: forcing the whole pipeline
    would re-dock everything, and that is not something to do by accident.
    """
    from dataclasses import replace

    return replace(ctx, command=f"{ctx.command} ({stage})", force=stage in forced)
