"""Frozen exit-code contract.

These integers are part of spolia's public API. Callers (notably AI agents)
branch on them, so values are never reused or renumbered. Add new codes at the
end; never repurpose an existing one.
"""

from __future__ import annotations

from enum import IntEnum


class Exit(IntEnum):
    """Process exit statuses. See ``docs/errors.md`` for the agent-facing table."""

    OK = 0
    INTERNAL = 1
    USAGE = 2
    CONFIG = 3
    INPUT_DATA = 4
    PRECONDITION = 5
    EXTERNAL_TOOL = 6
    NO_RESULTS = 7
    TIMEOUT = 8
    CANCELLED = 9
    PARTIAL = 10
    RESOURCES = 11
    LOCKED = 12
    SCHEMA_MISMATCH = 13


#: What an agent should do when it sees each code.
EXIT_MEANINGS: dict[Exit, tuple[str, str]] = {
    Exit.OK: ("Success, or a cached no-op.", "Continue."),
    Exit.INTERNAL: ("Unhandled bug in spolia.", "Report it; do not retry."),
    Exit.USAGE: (
        "Bad, unknown, or missing flag, or an incomplete command.",
        "Fix argv using error.details (did_you_mean / available_verbs).",
    ),
    Exit.CONFIG: (
        "Config file failed to parse or validate.",
        "Fix the config; see error.details.violations.",
    ),
    Exit.INPUT_DATA: (
        "An input file is unreadable, corrupt, empty, or the wrong format.",
        "Ask the human for a valid input file.",
    ),
    Exit.PRECONDITION: (
        "A pipeline stage ran out of order, or a required artifact is missing.",
        "Run the command named in error.hint.",
    ),
    Exit.EXTERNAL_TOOL: (
        "An external tool (vina, pdb2pqr) is missing or crashed.",
        "Run: spolia doctor --json",
    ),
    Exit.NO_RESULTS: (
        "The command completed but produced nothing usable.",
        "Relax the parameters named in error.hint.",
    ),
    Exit.TIMEOUT: (
        "The --timeout budget was exceeded.",
        "Raise --timeout, or split the work with --shard.",
    ),
    Exit.CANCELLED: (
        "Interrupted by SIGINT/SIGTERM; state was flushed.",
        "Re-run the same command to resume.",
    ),
    Exit.PARTIAL: (
        "Completed, but item failures exceeded the allowed threshold.",
        "Inspect warnings, then re-run with --resume.",
    ),
    Exit.RESOURCES: (
        "Out of disk, out of memory, or the workdir is not writable.",
        "Free space or lower --jobs.",
    ),
    Exit.LOCKED: (
        "Another process holds the workdir lock.",
        "Retryable: poll spolia status --json and retry.",
    ),
    Exit.SCHEMA_MISMATCH: (
        "Unsupported --schema-version, or the workdir was written by an "
        "incompatible spolia version.",
        "Upgrade/downgrade spolia, or run: spolia cache migrate",
    ),
}
