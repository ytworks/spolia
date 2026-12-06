"""``spolia schema`` -- machine-readable self-description."""

from __future__ import annotations

import typer

from spolia.cli.common import Ctx
from spolia.core.envelope import Envelope
from spolia.core.errors import InvalidArgument

app = typer.Typer()


def _body(ctx: Ctx, command: str | None, fmt: str) -> Envelope:
    from spolia.schema.build import build_schema, render_markdown

    schema = build_schema()
    if command:
        wanted = command.strip().split()
        matches = [c for c in schema["commands"] if c["path"] == wanted]
        if not matches:
            raise InvalidArgument(
                f"No such command: {command!r}.",
                details={
                    "requested": command,
                    "available": [" ".join(c["path"]) for c in schema["commands"]],
                },
            )
        schema["commands"] = matches
    env = ctx.envelope()
    if fmt == "markdown":
        env.result = {"format": "markdown", "markdown": render_markdown(schema)}
    else:
        env.result = schema
    return env
