"""``spolia dock export`` and ``spolia select export``.

Poses are stored as coordinates rather than PDBQT text, so exporting means
rebuilding the molecule against the cached ligand PDBQT -- the same path the
report uses, for the same reason: a file without bonds is of little use.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import Counts, Envelope


def _rebuild(ctx: Ctx, rows: list[Any]) -> tuple[list[Any], list[dict[str, Any]]]:
    """Rebuild poses with connectivity; return (rebuilt, failures)."""
    import numpy as np

    from spolia.report import poses as pose_tools

    rebuilt: list[Any] = []
    failures: list[dict[str, Any]] = []
    for row in rows:
        n_atoms = int(row["n_atoms"])
        coords = np.frombuffer(row["coords"], dtype=np.float32).reshape(n_atoms, 3)
        got = pose_tools.rebuild(
            fragment={
                "fragment_id": f"{row['fragment_id']}_mode{row['mode_index']}",
                "inter": row["inter"],
                "ligand_efficiency": (
                    round(-row["inter"] / row["heavy_atoms"], 4)
                    if row["heavy_atoms"]
                    else None
                ),
                "subpocket": None,
            },
            ligand_pdbqt_path=ctx.workdir.ligand_pdbqt(str(row["ligand_key"])),
            coords=coords,
        )
        if got is not None and got.mol is not None:
            rebuilt.append(got)
        else:
            failures.append(
                {
                    "fragment_id": row["fragment_id"],
                    "mode_index": row["mode_index"],
                    "reason": (
                        "no cached ligand PDBQT at the ligand_key this pose was "
                        "docked under; the molecule may be prepared under a "
                        "different key because the chem stack changed since"
                    ),
                    "expected_pdbqt": str(
                        ctx.workdir.ligand_pdbqt(str(row["ligand_key"]))
                    ),
                }
            )
    return rebuilt, failures


def dock_export_body(
    ctx: Ctx,
    *,
    fragment_ids: list[str],
    top_k: int,
    mode_index: int | None,
    out: str | None,
) -> Envelope:
    from spolia.cli.dock_cmd import _resolve_receptor
    from spolia.core import db
    from spolia.core.errors import InvalidArgument, PosesNotCached
    from spolia.report import poses as pose_tools

    env = ctx.envelope()
    if not fragment_ids and top_k <= 0:
        raise InvalidArgument(
            "Nothing selected to export.",
            details={"fragment_ids": fragment_ids, "top_k": top_k},
            hint=(
                "Pass --fragment-id <id> (repeatable) or --top-k <n>. List "
                "candidates with: spolia dock ls --json"
            ),
        )
    receptor = _resolve_receptor(ctx)
    rk, bk = str(receptor["receptor_key"]), str(receptor["box_key"])
    if not ctx.workdir.db.is_file():
        raise PosesNotCached(
            f"No pose database in {ctx.workdir.root}.",
            details={"expected": str(ctx.workdir.db)},
        )

    sql = (
        "SELECT p.*, d.fragment_id, d.ligand_key FROM poses p"
        " JOIN docks d USING(dock_key)"
        " WHERE d.receptor_key=? AND d.box_key=? AND d.status='ok'"
    )
    args: list[Any] = [rk, bk]
    if fragment_ids:
        sql += f" AND d.fragment_id IN ({','.join('?' * len(fragment_ids))})"
        args += fragment_ids
    if mode_index is not None:
        sql += " AND p.mode_index=?"
        args.append(mode_index)
    sql += " ORDER BY p.inter ASC"
    if not fragment_ids:
        sql += " LIMIT ?"
        args.append(top_k)

    con = db.reader(ctx.workdir.db)
    if con is None:
        raise PosesNotCached(
            f"No pose database in {ctx.workdir.root}.",
            details={"expected": str(ctx.workdir.db)},
        )
    try:
        rows = con.execute(sql, args).fetchall()
    finally:
        con.close()
    if not rows:
        from spolia.core.errors import NoMatchingPoses

        raise NoMatchingPoses(
            "No cached pose matched the requested fragments.",
            details={
                "fragment_ids": fragment_ids,
                "mode_index": mode_index,
                "receptor_key": rk,
                "box_key": bk,
            },
        )

    target = Path(out) if out else ctx.workdir.root / "exports" / "poses.sdf"
    if ctx.dry_run:
        env.result = {
            "dry_run": True,
            "poses_selected": len(rows),
            "writes_planned": [str(target)],
        }
        return env

    rebuilt, failures = _rebuild(ctx, rows)
    if not rebuilt:
        from spolia.core.errors import StageNotReady

        raise StageNotReady(
            "No pose could be rebuilt with connectivity, so nothing was written.",
            details={"poses_selected": len(rows), "failures": failures[:10]},
            hint=(
                "Exporting rebuilds each pose from the ligand PDBQT it was "
                "docked from. If the library was never prepared in this "
                "workdir, run: spolia library prepare --json. If it was, "
                "rdkit/meeko changed since the docking, which re-keys the "
                "ligand cache -- see --ignore-tool-versions in "
                "spolia schema --json, which must be set from the start of a "
                "project rather than turned on afterwards."
            ),
        )
    written = pose_tools.write_sdf(target, rebuilt)
    env.counts = Counts(total=len(rows), done=written, failed=len(failures))
    env.result = {
        "out": str(target),
        "poses_written": written,
        "poses_selected": len(rows),
        "failures": failures[:20],
    }
    env.add_artifact("poses_sdf", str(target), bytes=target.stat().st_size)
    if failures:
        env.warn(
            "POSE_REBUILD_FAILED",
            f"{len(failures)} pose(s) could not be rebuilt and were skipped.",
            "Run: spolia library prepare --json",
            count=len(failures),
        )
    return env


def select_export_body(
    ctx: Ctx, *, rank: int, select_key: str | None, fmt: str, out: str | None
) -> Envelope:
    """Export one chosen set as an SDF, a complex PDB, or a PyMOL script."""
    from spolia.cli.report_cmd import _load_pose_geometry
    from spolia.cli.select_cmd import _latest_sets
    from spolia.core.errors import InvalidArgument, StageNotReady
    from spolia.report import builders
    from spolia.report import poses as pose_tools

    env = ctx.envelope()
    path = _latest_sets(ctx, select_key)
    if path is None:
        raise StageNotReady(
            "No selection results found in this workdir.",
            details={"required_command": "spolia select run --json"},
            hint="Run: spolia select run --set-size 3 --json",
        )
    payload = json.loads(path.read_text())
    sets = payload.get("sets", [])
    if not 1 <= rank <= len(sets):
        raise InvalidArgument(
            f"--rank {rank} is out of range; {len(sets)} set(s) are available.",
            details={"rank": rank, "available": len(sets)},
        )
    entry = sets[rank - 1]
    geometry = _load_pose_geometry(ctx, entry.get("fragments", []))
    if not geometry:
        raise StageNotReady(
            "The poses this set references are not in the pose database.",
            details={"rank": rank},
            hint="Run: spolia dock run --json",
        )

    base = Path(out) if out else ctx.workdir.root / "exports"
    if base.suffix:
        target, base = base, base.parent
    else:
        suffix = {"sdf": ".sdf", "pdb-complex": ".pdb", "pymol": ".pml"}[fmt]
        target = base / f"set{rank}{suffix}"
    if ctx.dry_run:
        env.result = {"dry_run": True, "rank": rank, "writes_planned": [str(target)]}
        return env

    if fmt == "sdf":
        rebuilt = []
        for frag in geometry:
            got = pose_tools.rebuild(
                fragment=frag,
                ligand_pdbqt_path=ctx.workdir.ligand_pdbqt(str(frag["ligand_key"])),
                coords=frag["all_coords"],
            )
            if got is not None and got.mol is not None:
                rebuilt.append(got)
        if len(rebuilt) == len(geometry) and pose_tools.write_sdf(target, rebuilt):
            written = len(rebuilt)
        else:
            builders.build_sdf(target, poses=geometry)
            written = len(geometry)
            env.warn(
                "SDF_WITHOUT_BONDS",
                "Connectivity could not be recovered, so the SDF holds coordinates only.",
                "Run: spolia library prepare --json",
            )
    elif fmt == "pdb-complex":
        receptor_pdbqt = _receptor_pdbqt(ctx)
        builders.build_complex_pdb(target, receptor_pdbqt=receptor_pdbqt, poses=geometry)
        written = len(geometry)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_pymol_script(entry, rank))
        written = len(geometry)

    env.counts = Counts(total=len(geometry), done=written)
    env.result = {
        "out": str(target),
        "rank": rank,
        "format": fmt,
        "fragments": [f["fragment_id"] for f in geometry],
    }
    env.add_artifact(f"set_{fmt}", str(target), bytes=target.stat().st_size)
    return env


def _receptor_pdbqt(ctx: Ctx) -> Path:
    from spolia.cli.dock_cmd import _resolve_receptor

    return Path(_resolve_receptor(ctx)["pdbqt"])


def _pymol_script(entry: dict[str, Any], rank: int) -> str:
    """A PyMOL script that colours each fragment separately.

    Assumes the complex PDB sits beside it, which is what the comment says so
    nobody has to guess.
    """
    colours = ["cyan", "magenta", "yellow", "salmon", "palegreen", "slate"]
    lines = [
        f"# spolia fragment set, rank {rank}.",
        f"# Expects set{rank}.pdb in the same directory "
        f"(spolia select export --format pdb-complex).",
        "# The set score is NOT a predicted affinity; see report.json.",
        f"load set{rank}.pdb, complex",
        "hide everything",
        "show cartoon, polymer",
        "color grey80, polymer",
        "show sticks, resn LIG",
    ]
    for index, frag in enumerate(entry.get("fragments", []), 1):
        colour = colours[(index - 1) % len(colours)]
        chain = "ABCDEFGH"[(index - 1) % 8]
        lines += [
            f"select frag{index}, resn LIG and chain {chain}",
            f"color {colour}, frag{index}",
            f"# frag{index}: {frag.get('fragment_id')} "
            f"inter={frag.get('inter')} LE={frag.get('ligand_efficiency')}",
        ]
    lines += [
        "orient resn LIG",
        "set cartoon_transparency, 0.5",
        "bg_color white",
    ]
    return "\n".join(lines) + "\n"
