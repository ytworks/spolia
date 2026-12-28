"""``spolia dock export`` and ``spolia select export``.

Poses are stored as coordinates rather than PDBQT text, so exporting means
rebuilding the molecule against the cached ligand PDBQT -- the same path the
report uses, for the same reason: a file without bonds is of little use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.atomic import write_text
from spolia.core.envelope import Counts, Envelope


def _rebuild(ctx: Ctx, rows: list[Any]) -> tuple[list[Any], list[dict[str, Any]]]:
    """Rebuild poses with connectivity; return (rebuilt, failures)."""
    import numpy as np

    from spolia.core import db
    from spolia.report import poses as pose_tools
    from spolia.scoring import ligand_efficiencies

    rebuilt: list[Any] = []
    failures: list[dict[str, Any]] = []
    for row in rows:
        n_atoms = int(row["n_atoms"])
        coords = np.frombuffer(db.coordinate_bytes(row), dtype=np.float32).reshape(
            n_atoms, 3
        )
        got = pose_tools.rebuild(
            fragment={
                "fragment_id": f"{row['fragment_id']}_mode{row['mode_index']}",
                "score_fn": ctx.config.dock.score_fn,
                "inter": row["inter"],
                "vinardo": row["vinardo"],
                **ligand_efficiencies(
                    score_fn=ctx.config.dock.score_fn,
                    inter=row["inter"],
                    n_heavy=row["heavy_atoms"],
                    vinardo=row["vinardo"],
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
    from spolia.docking.plan import plan_docks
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
    with db.read_transaction(ctx.workdir.db, preview=ctx.dry_run) as con:
        if con is None:
            raise PosesNotCached(
                f"No pose database in {ctx.workdir.root}.",
                details={"expected": str(ctx.workdir.db)},
            )
        # Like selection, export covers the whole manifest, including work
        # computed in other shards. Intersect IDs here so even a large request
        # needs just one set of SQL bindings, handled by the scoped DB reader.
        plan = plan_docks(ctx.config, ctx.workdir, receptor_key=rk, box_key=bk)
        if fragment_ids:
            wanted = set(fragment_ids)
            scope = frozenset(d.dock_key for d in plan.docks if d.fragment_id in wanted)
        else:
            scope = plan.dock_keys
        rows = list(
            db.load_poses(
                con,
                receptor_key=rk,
                box_key=bk,
                dock_keys=scope,
                mode_index=mode_index,
                limit=None if fragment_ids else top_k,
            )
        )
    if not rows:
        from spolia.core.errors import NoMatchingPoses

        raise NoMatchingPoses(
            "No cached pose matched this library, docking configuration and filters.",
            details={
                "library": plan.library,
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
    from spolia.cli.report_cmd import (
        _load_pose_geometry,
        _missing_receptor,
        _selection_receptor,
    )
    from spolia.cli.select_cmd import resolve_sets
    from spolia.core.errors import InvalidArgument
    from spolia.report import builders
    from spolia.report import poses as pose_tools

    env = ctx.envelope()
    path, payload, _ = resolve_sets(ctx, env, select_key)
    sets = payload.get("sets", [])
    if not 1 <= rank <= len(sets):
        raise InvalidArgument(
            f"--rank {rank} is out of range; {len(sets)} set(s) are available.",
            details={"rank": rank, "available": len(sets)},
        )
    entry = sets[rank - 1]
    geometry = _load_pose_geometry(ctx, payload, rank)
    if fmt in {"pdb-complex", "pymol"}:
        _, prepared = _selection_receptor(ctx, payload)
        if prepared is None:
            raise _missing_receptor(payload)
        receptor_pdbqt = prepared

    base = Path(out) if out else ctx.workdir.root / "exports"
    if base.suffix:
        target, base = base, base.parent
    else:
        suffix = {"sdf": ".sdf", "pdb-complex": ".pdb", "pymol": ".pml"}[fmt]
        target = base / f"set{rank}{suffix}"
    if ctx.dry_run:
        env.result = {
            "dry_run": True,
            "rank": rank,
            "select_key": path.parent.name,
            "writes_planned": [str(target)],
        }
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
        builders.build_complex_pdb(target, receptor_pdbqt=receptor_pdbqt, poses=geometry)
        written = len(geometry)
    else:
        _, chains = builders.complex_layout(receptor_pdbqt, geometry)
        write_text(
            target, _pymol_script(entry, rank, chains, select_key=path.parent.name)
        )
        written = len(geometry)

    env.counts = Counts(total=len(geometry), done=written)
    env.result = {
        "out": str(target),
        "rank": rank,
        "select_key": path.parent.name,
        "receptor_key": payload["receptor_key"],
        "box_key": payload["box_key"],
        "format": fmt,
        "fragments": [f["fragment_id"] for f in geometry],
    }
    env.add_artifact(f"set_{fmt}", str(target), bytes=target.stat().st_size)
    return env


def _pymol_script(
    entry: dict[str, Any], rank: int, chains: list[str], *, select_key: str | None = None
) -> str:
    """A PyMOL script that colours each fragment separately.

    Assumes the complex PDB sits beside it, which is what the comment says so
    nobody has to guess.
    """
    key = f" --select-key {select_key}" if select_key else ""
    colours = ["cyan", "magenta", "yellow", "salmon", "palegreen", "slate"]
    lines = [
        f"# spolia fragment set, rank {rank}.",
        f"# Expects set{rank}.pdb in the same directory "
        f"(spolia select export --rank {rank}{key} --format pdb-complex).",
        "# The set score is NOT a predicted affinity; see report.json.",
        f"load set{rank}.pdb, complex",
        "hide everything",
        "show cartoon, polymer",
        "color grey80, polymer",
        "show sticks, resn LIG",
    ]
    for index, frag in enumerate(entry.get("fragments", []), 1):
        colour = colours[(index - 1) % len(colours)]
        chain = chains[index - 1]
        values = " ".join(
            f"{key}={frag[key]}"
            for key in (
                "score_fn",
                "inter",
                "vinardo",
                "quality_method",
                "quality",
                "ligand_efficiency",
                "vina_ligand_efficiency",
                "vinardo_ligand_efficiency",
            )
            if frag.get(key) is not None
        )
        lines += [
            f"select frag{index}, resn LIG and chain {chain}",
            f"color {colour}, frag{index}",
            f"# frag{index}: {frag.get('fragment_id')} {values}",
        ]
    lines += [
        "orient resn LIG",
        "set cartoon_transparency, 0.5",
        "bg_color white",
    ]
    return "\n".join(lines) + "\n"
