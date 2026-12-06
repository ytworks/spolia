"""Startup latency and lazy imports.

An agent calls ``spolia status --json`` in a loop, so the cheap commands must
stay cheap. The heavy scientific stack is imported inside command bodies, never
at module import time.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

FAST_COMMANDS = [["version"], ["status"], ["schema"]]
BUDGET_S = 1.5  # generous; the real target is ~0.4s, this catches regressions


def _run(argv: list[str], cwd: Path) -> tuple[float, subprocess.CompletedProcess[str]]:
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", "from spolia.cli.main import main; main()", *argv],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )
    return time.perf_counter() - start, proc


@pytest.mark.parametrize("argv", FAST_COMMANDS, ids=lambda a: a[0])
def test_fast_commands_start_quickly(argv: list[str], tmp_path: Path) -> None:
    elapsed, proc = _run([*argv, "--json"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert elapsed < BUDGET_S, (
        f"`spolia {' '.join(argv)}` took {elapsed:.2f}s (budget {BUDGET_S}s). "
        f"Check for a heavy import at module scope."
    )


@pytest.mark.parametrize("heavy", ["rdkit", "optuna", "vina", "scipy"])
def test_heavy_modules_are_not_imported_by_status(heavy: str, tmp_path: Path) -> None:
    """Importing rdkit/optuna on every CLI call would blow the latency budget."""
    code = (
        "import sys;"
        "from spolia.cli.main import build_cli;"
        "build_cli();"
        "import spolia.cli.status_cmd, spolia.core.state;"
        f"print({heavy!r} in sys.modules)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False", (
        f"{heavy} is imported during CLI construction; move it inside the "
        f"command body that needs it."
    )
