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
    """Point a recorded pose cache at this machine's prepared ligand PDBQTs.

    ``ligand_key`` hashes the installed rdkit/meeko versions, so the keys in
    ``fixtures/cache/poses.sqlite`` only resolve on a machine with the exact
    chem stack that recorded them. Any other version -- CI's, a
    contributor's -- prepares the same molecule under a different key, and
    everything that rebuilds a pose from its cached PDBQT then fails with
    ``STAGE_NOT_READY``.

    Re-keying by InChIKey after ``library prepare`` keeps the fixture portable
    without touching the product's cache semantics. Returns the rows updated.
    """
    import sqlite3

    from spolia.chem import manifest as manifest_mod
    from spolia.chem.preparer import prep_params
    from spolia.config.models import SpoliaConfig
    from spolia.core.hashing import ligand_key
    from spolia.core.paths import Workdir
    from spolia.core.provenance import key_tool_versions

    cfg = SpoliaConfig()
    wd = Workdir.resolve(str(workdir))
    entries = list(manifest_mod.read_manifest(wd.library_manifest(library)))
    versions = key_tool_versions(ignore=cfg.project.ignore_tool_versions)
    params = prep_params(cfg.library_prepare)
    con = sqlite3.connect(wd.db)
    try:
        updated = 0
        for entry in entries:
            key = ligand_key(
                inchikey=entry.fragment_id, prep_params=params, tool_versions=versions
            )
            cur = con.execute(
                "UPDATE docks SET ligand_key=? WHERE fragment_id=? AND ligand_key<>?",
                (key, entry.fragment_id, key),
            )
            updated += cur.rowcount
        con.commit()
    finally:
        con.close()
    return updated
