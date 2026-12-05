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
from pathlib import Path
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


def rekey_pose_cache(workdir: Path, library: str = "default") -> int:
    """Rebind a recorded pose cache's keys to this workdir's configuration.

    The coordinates in ``fixtures/cache/poses.sqlite`` are real Vina output,
    but its ``ligand_key`` and ``dock_key`` values are not portable:
    ``ligand_key`` hashes the installed rdkit/meeko versions, and ``dock_key``
    hashes those plus the dock parameters. On any other machine -- CI's, a
    contributor's -- the same molecule is keyed differently, so pose rebuilds
    fail and the selection scope matches nothing.

    Rebinding by InChIKey keeps the fixture usable everywhere without pinning
    the chem stack or re-docking. Returns the number of dock rows rebound.
    """
    import sqlite3

    from spolia.config.models import SpoliaConfig
    from spolia.core.paths import Workdir
    from spolia.docking.plan import plan_docks
    from spolia.receptor.prepare import read_meta

    wd = Workdir.resolve(str(workdir))
    con = sqlite3.connect(wd.db)
    con.row_factory = sqlite3.Row
    try:
        # The receptor and box keys move with the key scheme too, so point the
        # recorded rows at the receptor this workdir actually prepared. With
        # no receptor prepared, the rows keep their own keys and only the
        # ligand and dock keys are rebound.
        prepared = [
            meta
            for d in wd.iter_prepared_receptors()
            if (meta := read_meta(d / "meta.json"))
        ]
        if len(prepared) == 1:
            con.execute(
                "UPDATE docks SET receptor_key=?, box_key=?",
                (
                    str(prepared[0].get("receptor_key")),
                    str(prepared[0].get("box_key")),
                ),
            )
        scopes = con.execute(
            "SELECT DISTINCT receptor_key, box_key FROM docks"
        ).fetchall()
        rebound = 0
        for scope in scopes:
            plan = plan_docks(
                SpoliaConfig(),
                wd,
                receptor_key=scope["receptor_key"],
                box_key=scope["box_key"],
                library=library,
            )
            wanted = {d.fragment_id: d for d in plan.docks}
            rows = con.execute(
                "SELECT dock_key, fragment_id FROM docks"
                " WHERE receptor_key=? AND box_key=?",
                (scope["receptor_key"], scope["box_key"]),
            ).fetchall()
            for row in rows:
                target = wanted.get(row["fragment_id"])
                if target is None or target.dock_key == row["dock_key"]:
                    continue
                con.execute(
                    "UPDATE poses SET dock_key=? WHERE dock_key=?",
                    (target.dock_key, row["dock_key"]),
                )
                con.execute(
                    "UPDATE docks SET dock_key=?, ligand_key=? WHERE dock_key=?",
                    (target.dock_key, target.ligand_key, row["dock_key"]),
                )
                rebound += 1
        con.commit()
    finally:
        con.close()
    return rebound


def empty_shard(count: int = 64, *, workdir: Path | None = None) -> int:
    """The index of a shard that holds no ligands.

    Which shard is empty depends on the dock keys, which hash the installed
    tool versions, so it has to be computed rather than hardcoded. It is
    computed through the same planner the CLI uses -- in process, so it is
    side-effect-free by construction and costs no CLI invocations. Probing
    with a real ``dock run`` docked the first non-empty shard it tried, which
    stored poses and quietly destroyed the premise of any test that wanted an
    empty one.
    """
    from spolia.config.models import SpoliaConfig
    from spolia.core.paths import Workdir
    from spolia.docking.plan import plan_docks
    from spolia.receptor.prepare import read_meta

    wd = Workdir.resolve(str(workdir) if workdir else ".")
    prepared = [
        meta for d in wd.iter_prepared_receptors() if (meta := read_meta(d / "meta.json"))
    ]
    assert prepared, f"no prepared receptor in {wd.root}"
    plan = plan_docks(
        SpoliaConfig(),
        wd,
        receptor_key=str(prepared[0].get("receptor_key")),
        box_key=str(prepared[0].get("box_key")),
    )
    for index in range(count):
        if not plan.limited(shard=f"{index}/{count}", max_fragments=0).docks:
            return index
    raise AssertionError(f"no empty shard among {count} for {len(plan.docks)} ligand(s)")
