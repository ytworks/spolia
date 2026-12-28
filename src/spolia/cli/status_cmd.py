"""``spolia status`` -- what state is this project in, and what comes next."""

from __future__ import annotations

from spolia.cli.common import Ctx
from spolia.core import state
from spolia.core.envelope import Envelope


def body(ctx: Ctx) -> Envelope:
    env = ctx.envelope()
    payload = state.collect(
        ctx.workdir,
        ctx.config,
        config_path=str(ctx.config_path) if ctx.config_path else None,
        preview=ctx.dry_run,
    )
    env.result = payload
    for step in payload["next_commands"]:
        env.suggest(step["command"], step["why"])
    if not payload["next_commands"] and payload["blocked"]:
        env.warn(
            "PIPELINE_BLOCKED",
            f"{len(payload['blocked'])} stage(s) cannot proceed without human input.",
            payload["blocked"][0]["hint"],
            count=len(payload["blocked"]),
        )
    return env
