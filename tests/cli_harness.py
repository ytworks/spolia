"""Invoke the real CLI in-process and capture the streams separately.

Deliberately exercises ``spolia.cli.main.main`` -- the same entry point the
console script uses -- so the stdout/stderr contract is tested as shipped
rather than through a reconstruction of the Click tree.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from dataclasses import dataclass
from typing import Any


@dataclass
class Result:
    argv: list[str]
    exit_code: int
    stdout: str
    stderr: str

    @property
    def json(self) -> dict[str, Any]:
        return json.loads(self.stdout)


def run(*argv: str) -> Result:
    from spolia.cli.main import main

    out, err = io.StringIO(), io.StringIO()
    old_argv = sys.argv
    sys.argv = ["spolia", *argv]
    code = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                main()
            except SystemExit as exc:
                code = int(exc.code or 0)
    finally:
        sys.argv = old_argv
    return Result(list(argv), code, out.getvalue(), err.getvalue())
