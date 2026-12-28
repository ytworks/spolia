"""``spolia describe`` -- one record, fully expanded.

The counterpart to the ``ls`` verbs: those page through many rows with a few
fields, this returns everything known about a single object so an agent does
not have to stitch it together from several listings.
"""

from __future__ import annotations

import contextlib
import json
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import Envelope

OBJECTS = ("fragment", "receptor", "dock", "set", "run", "subpockets")


def body(ctx: Ctx, *, object_: str, identifier: str) -> Envelope:
    from spolia.core.errors import InvalidArgument

    if object_ not in OBJECTS:
        raise InvalidArgument(
            f"Unknown object {object_!r}.",
            details={"object": object_, "available": list(OBJECTS)},
        )
    if object_ == "set":
        from spolia.cli.select_cmd import show_body

        try:
            rank = int(identifier)
        except ValueError:
            raise InvalidArgument(
                f"A set is addressed by its rank, so --id must be a number, not {identifier!r}."
            ) from None
        env = show_body(ctx, rank=rank, select_key=None)
        env.result = {"object": object_, "id": identifier, **(env.result or {})}
        return env

    env = ctx.envelope()
    handler = {
        "fragment": _fragment,
        "receptor": _receptor,
        "dock": _dock,
        "run": _run,
        "subpockets": _subpockets,
    }[object_]
    env.result = {"object": object_, "id": identifier, **handler(ctx, identifier)}
    if env.result.get("dock") or env.result.get("docks"):
        from spolia.scoring import DOCK_SCORE_NOTE

        env.result["score_note"] = DOCK_SCORE_NOTE
    return env


def _not_found(ctx: Ctx, what: str, identifier: str, hint: str) -> None:
    from spolia.core.errors import StageNotReady

    raise StageNotReady(
        f"No {what} matching {identifier!r} in {ctx.workdir.root}.",
        details={"object": what, "id": identifier},
        hint=hint,
    )


def _fragment(ctx: Ctx, identifier: str) -> dict[str, Any]:
    """Everything known about one fragment: manifest row, preparation, docking."""
    from spolia.chem.manifest import read_manifest
    from spolia.chem.preparer import prep_params
    from spolia.core import db
    from spolia.core.hashing import ligand_key
    from spolia.core.provenance import key_tool_versions
    from spolia.scoring import dock_efficiencies

    library = ctx.config.library_import.name
    manifest_path = ctx.workdir.library_manifest(library)
    entry = None
    if manifest_path.is_file():
        for row in read_manifest(manifest_path):
            if identifier in {row.fragment_id, row.source_id}:
                entry = row
                break
    if entry is None:
        _not_found(
            ctx,
            "fragment",
            identifier,
            "fragment_id is the standardized InChIKey. List them with: "
            "spolia dock ls --json",
        )
        return {}

    lk = ligand_key(
        inchikey=entry.fragment_id,
        prep_params=prep_params(ctx.config.library_prepare),
        tool_versions=key_tool_versions(ignore=ctx.config.project.ignore_tool_versions),
    )
    pdbqt = ctx.workdir.ligand_pdbqt(lk)
    out: dict[str, Any] = {
        "library": library,
        "manifest": {
            "fragment_id": entry.fragment_id,
            "source_id": entry.source_id,
            "smiles": entry.smiles,
            "mw": entry.mw,
            "logp": entry.logp,
            "hbd": entry.hbd,
            "hba": entry.hba,
            "rotb": entry.rotb,
            "tpsa": entry.tpsa,
            "heavy_atoms": entry.heavy_atoms,
            "formal_charge": entry.formal_charge,
        },
        "prepared": {
            "ligand_key": lk,
            "pdbqt": str(pdbqt) if pdbqt.is_file() else None,
        },
        "docks": [],
    }
    con = db.reader(ctx.workdir.db, snapshot=ctx.dry_run)
    if con is not None:
        try:
            out["docks"] = [
                {
                    k: row[k]
                    for k in (
                        "dock_key",
                        "receptor_key",
                        "box_key",
                        "status",
                        "best_inter",
                        "best_vinardo",
                        "n_modes",
                        "heavy_atoms",
                        "torsdof",
                        "seed",
                        "wall_s",
                        "vina_version",
                        "error",
                    )
                }
                for row in con.execute(
                    "SELECT * FROM docks WHERE fragment_id=?", (entry.fragment_id,)
                )
            ]
        finally:
            con.close()
    for dock in out["docks"]:
        dock.update(
            dock_efficiencies(
                dock["best_inter"], dock["best_vinardo"], dock["heavy_atoms"]
            )
        )
    return out


def _receptor(ctx: Ctx, identifier: str) -> dict[str, Any]:
    from spolia.receptor.prepare import read_meta

    for directory in ctx.workdir.iter_prepared_receptors():
        meta = read_meta(directory / "meta.json")
        if not meta:
            continue
        if identifier in {
            meta.get("receptor_key"),
            meta.get("box_key"),
            meta.get("pdb"),
            directory.parent.name,
        } or str(meta.get("receptor_key", "")).endswith(identifier):
            return {"meta": meta, "directory": str(directory)}
    _not_found(
        ctx, "receptor", identifier, "List prepared receptors: spolia receptor ls --json"
    )
    return {}


def _dock(ctx: Ctx, identifier: str) -> dict[str, Any]:
    from spolia.core import db
    from spolia.scoring import dock_efficiencies

    con = db.reader(ctx.workdir.db, snapshot=ctx.dry_run)
    if con is None:
        _not_found(ctx, "dock", identifier, "Run: spolia dock run --json")
    assert con is not None  # _not_found raises
    try:
        row = con.execute(
            "SELECT * FROM docks WHERE dock_key=? OR fragment_id=? LIMIT 1",
            (identifier, identifier),
        ).fetchone()
        if row is None:
            _not_found(ctx, "dock", identifier, "List docks: spolia dock ls --json")
            return {}
        poses = [
            {
                k: p[k]
                for k in (
                    "mode_index",
                    "inter",
                    "total",
                    "intra",
                    "torsions",
                    "vinardo",
                    "n_atoms",
                    "heavy_atoms",
                    "radius_max",
                    "in_pocket",
                )
            }
            | {"centroid": [p["centroid_x"], p["centroid_y"], p["centroid_z"]]}
            for p in con.execute(
                "SELECT * FROM poses WHERE dock_key=? ORDER BY mode_index",
                (row["dock_key"],),
            )
        ]
    finally:
        con.close()
    dock = dict(row)
    dock.update(
        dock_efficiencies(dock["best_inter"], dock["best_vinardo"], dock["heavy_atoms"])
    )
    return {"dock": dock, "poses": poses}


def _run(ctx: Ctx, identifier: str) -> dict[str, Any]:
    from spolia.core import db

    con = db.reader(ctx.workdir.db, snapshot=ctx.dry_run)
    if con is None:
        _not_found(ctx, "run", identifier, "Run: spolia dock run --json")
    assert con is not None  # _not_found raises
    try:
        row = db.get_run(con, identifier)
        if row is None:
            _not_found(ctx, "run", identifier, "List runs: spolia dock status --json")
            return {}
        record = dict(row)
    finally:
        con.close()
    for field in ("params", "envelope"):
        if record.get(field):
            with contextlib.suppress(TypeError, ValueError):
                record[field] = json.loads(record[field])
    return {"run": record}


def _subpockets(ctx: Ctx, identifier: str) -> dict[str, Any]:
    from spolia.subpockets import Subpockets

    chosen = None
    if identifier == "latest":
        candidates = ctx.workdir.selection_files("subpockets.json")
        if candidates:
            chosen = candidates[0]
    elif ctx.workdir.read_selection(identifier) is not None:
        chosen = ctx.workdir.select_dir(identifier) / "subpockets.json"
    if chosen is None or not chosen.is_file():
        _not_found(
            ctx,
            "subpockets",
            identifier,
            "Pass --id latest, or a select_key from: spolia select ls --json",
        )
        return {}
    found = Subpockets.read(chosen)
    return {
        "path": str(chosen),
        "subpockets": found.to_dict() if found else None,
    }
