"""``spolia report build`` -- turn a selection into shareable artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import Counts, Envelope

#: Vina atom types mapped to element symbols for SDF and PDB output.
_ELEMENT_FOR = {
    "A": "C",
    "C": "C",
    "N": "N",
    "NA": "N",
    "NS": "N",
    "OA": "O",
    "OS": "O",
    "SA": "S",
    "S": "S",
    "P": "P",
    "F": "F",
    "Cl": "Cl",
    "CL": "Cl",
    "Br": "Br",
    "BR": "Br",
    "I": "I",
    "HD": "H",
    "HS": "H",
    "H": "H",
    "MG": "Mg",
    "MN": "Mn",
    "ZN": "Zn",
    "CA": "Ca",
    "FE": "Fe",
}


def _element(atom_type: str) -> str:
    return _ELEMENT_FOR.get(atom_type, _ELEMENT_FOR.get(atom_type.upper(), "C"))


def _smiles_by_fragment(ctx: Ctx, library: str) -> dict[str, str]:
    from spolia.chem.manifest import read_manifest

    path = ctx.workdir.library_manifest(library)
    if not path.is_file():
        return {}
    return {e.fragment_id: e.smiles for e in read_manifest(path)}


def _load_pose_geometry(
    ctx: Ctx, fragments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Coordinates and elements for the chosen poses, heavy atoms only."""
    import numpy as np

    from spolia.core import db

    con = db.reader(ctx.workdir.db)
    if con is None:
        return []
    try:
        out: list[dict[str, Any]] = []
        for frag in fragments:
            dock_key, mode = frag.get("dock_key"), frag.get("mode_index")
            if not dock_key:
                continue
            row = con.execute(
                "SELECT p.n_atoms, p.coords, p.atom_types, d.ligand_key"
                " FROM poses p JOIN docks d USING(dock_key)"
                " WHERE p.dock_key=? AND p.mode_index=?",
                (dock_key, mode),
            ).fetchone()
            if row is None:
                continue
            n_atoms = int(row["n_atoms"])
            coords = np.frombuffer(row["coords"], dtype=np.float32).reshape(n_atoms, 3)
            types = str(row["atom_types"]).split(",")
            keep = [
                (t, c)
                for t, c in zip(types, coords, strict=False)
                if t not in {"H", "HD", "HS"}
            ]
            out.append(
                {
                    **frag,
                    "elements": [_element(t) for t, _ in keep],
                    "coords": [(float(c[0]), float(c[1]), float(c[2])) for _, c in keep],
                    # The full array (polar hydrogens included) and the ligand
                    # key let the pose be rebuilt with bonds against the cached
                    # ligand PDBQT, which needs a positional one-to-one match.
                    "all_coords": coords,
                    "ligand_key": row["ligand_key"],
                }
            )
        return out
    finally:
        con.close()


def _current_select_key(ctx: Ctx) -> str | None:
    """The selection key the current configuration implies, if it is knowable.

    Returns None when the workdir cannot answer -- no database, an ambiguous
    receptor, no poses in scope -- in which case the caller falls back to the
    newest result on disk rather than failing a report that could be built.
    """
    from spolia.core import db
    from spolia.select.keys import select_key_for, shortlist_identity

    if not db.is_initialized(ctx.workdir.db):
        return None
    try:
        from spolia.cli.dock_cmd import _resolve_receptor
        from spolia.cli.select_cmd import _subpockets_identity

        receptor = _resolve_receptor(ctx)
        con = db.reader(ctx.workdir.db)
        if con is None:
            return None
        try:
            identity = shortlist_identity(
                ctx.config,
                ctx.workdir,
                receptor_key=str(receptor["receptor_key"]),
                box_key=str(receptor["box_key"]),
                con=con,
            )
        finally:
            con.close()
        if identity is None:
            return None
        return select_key_for(
            ctx.config,
            shortlist_key=identity[0],
            subpockets_digest=_subpockets_identity(ctx),
        )
    except Exception:
        return None


def build_body(
    ctx: Ctx,
    *,
    formats: list[str],
    out_dir: str | None,
    top_k: int | None,
    select_key: str | None,
    title: str | None,
    include_poses: bool,
    embed_images: bool,
) -> Envelope:
    from spolia import __version__
    from spolia.cli.select_cmd import _latest_sets
    from spolia.core.errors import StageNotReady
    from spolia.docking.plan import resolve_library
    from spolia.report import builders

    cfg = ctx.config.report
    env = ctx.envelope()
    chosen_formats = formats or list(cfg.format)
    limit = top_k if top_k is not None else cfg.top_k

    # Without an explicit key, describe the selection this configuration
    # would produce rather than whichever sets.json is newest: after
    # selecting at one set size and then another, following the suggested
    # report command described the earlier selection.
    current_key = _current_select_key(ctx)
    sets_path = _latest_sets(ctx, select_key or current_key)
    fell_back = False
    if sets_path is None and select_key is None:
        sets_path = _latest_sets(ctx, None)
        fell_back = sets_path is not None
    if sets_path is None:
        raise StageNotReady(
            "No selection results found in this workdir.",
            details={"required_command": "spolia select run --json"},
            hint="Run: spolia select run --set-size 3 --json",
        )
    # The key of the selection actually read, in the same shortened form the
    # directory and the suggested --select-key use.
    described = sets_path.parent.name
    payload = json.loads(sets_path.read_text())
    if not payload.get("sets"):
        raise StageNotReady(
            "The selection produced no sets to report.",
            details={"sets_file": str(sets_path)},
            hint="Re-run: spolia select run --json",
        )

    # The library the selection was about, which is not something to guess:
    # the name decides where the SMILES come from, so a wrong one mislabels
    # the provenance and reads the wrong manifest.
    #
    # A selection written before the name was recorded has no such field. The
    # current configuration can supply it only when this *is* the current
    # selection; for some other old key there is nothing to establish it
    # from, and inventing one was how a selection over 'chosen_library' came
    # to be reported as 'default'.
    library = payload.get("library")
    if library is None:
        from spolia.core.hashing import short

        if current_key is not None and described == short(current_key):
            library = resolve_library(ctx.config)
        else:
            env.warn(
                "SELECTION_LIBRARY_UNKNOWN",
                "This selection does not record which library it was about, "
                "and it is not the one this configuration would produce, so "
                "the per-fragment SMILES are omitted.",
                "Re-run: spolia select run --json, which records the library.",
            )
    if library is not None:
        smiles = _smiles_by_fragment(ctx, library)
        for entry in payload["sets"]:
            for frag in entry.get("fragments", []):
                if (smi := smiles.get(str(frag.get("fragment_id")))) is not None:
                    frag["smiles"] = smi

    receptor_info: dict[str, Any] = {}
    receptor_pdbqt: Path | None = None
    try:
        from spolia.cli.dock_cmd import _resolve_receptor

        receptor = _resolve_receptor(ctx)
        receptor_info = {
            "receptor_key": receptor.get("receptor_key"),
            "box_key": receptor.get("box_key"),
            "pdb": receptor.get("pdb"),
            "box": receptor.get("box"),
            "atoms": receptor.get("atoms"),
        }
        receptor_pdbqt = Path(receptor["pdbqt"])
    except Exception:
        receptor_info = {"note": "no prepared receptor was resolvable"}

    inputs = builders.ReportInputs.from_payload(
        payload,
        receptor=receptor_info,
        library=library,
        spolia_version=__version__,
        title=title or cfg.title,
    )

    target = Path(out_dir) if out_dir else ctx.workdir.report_dir(ctx.run_id)
    if ctx.dry_run:
        env.result = {
            "dry_run": True,
            "formats": chosen_formats,
            "sets_available": len(payload["sets"]),
            "writes_planned": [str(target / f"report.{f}") for f in chosen_formats],
        }
        return env

    ctx.workdir.ensure()
    produced: list[tuple[str, str]] = []
    for fmt in chosen_formats:
        if fmt == "json":
            produced.append(
                (
                    fmt,
                    str(builders.build_json(inputs, target / "report.json", top_k=limit)),
                )
            )
        elif fmt == "md":
            produced.append(
                (
                    fmt,
                    str(
                        builders.build_markdown(inputs, target / "report.md", top_k=limit)
                    ),
                )
            )
        elif fmt == "csv":
            produced.append(
                (fmt, str(builders.build_csv(inputs, target / "report.csv", top_k=limit)))
            )
        elif fmt == "html":
            produced.append(
                (
                    fmt,
                    str(
                        builders.build_html(
                            inputs,
                            target / "report.html",
                            top_k=limit,
                            embed_images=embed_images,
                        )
                    ),
                )
            )
        elif fmt in {"sdf", "pdb-complex"} and include_poses:
            best = payload["sets"][0]
            geometry = _load_pose_geometry(ctx, best.get("fragments", []))
            if not geometry:
                env.warn(
                    "POSE_GEOMETRY_UNAVAILABLE",
                    f"Could not load pose coordinates, so {fmt} was skipped.",
                    (
                        "The pose database must hold the poses this selection "
                        "referenced. Re-run: spolia dock run --json"
                    ),
                )
                continue
            if fmt == "sdf":
                produced.append((fmt, str(_write_sdf(ctx, env, target, geometry))))
            elif receptor_pdbqt is not None and receptor_pdbqt.is_file():
                produced.append(
                    (
                        fmt,
                        str(
                            builders.build_complex_pdb(
                                target / "best_set_complex.pdb",
                                receptor_pdbqt=receptor_pdbqt,
                                poses=geometry,
                            )
                        ),
                    )
                )
            else:
                env.warn(
                    "RECEPTOR_UNAVAILABLE_FOR_COMPLEX",
                    "No prepared receptor, so the complex PDB was skipped.",
                    "Run: spolia receptor prepare ... --json",
                )

    written = [path for _, path in produced]
    if not written:
        from spolia.core.errors import NoMatchingPoses

        pose_formats = sorted({"sdf", "pdb-complex"} & set(chosen_formats))
        raise NoMatchingPoses(
            "Every requested report format was skipped, so nothing was written.",
            details={
                "formats_requested": chosen_formats,
                "include_poses": include_poses,
                "warnings": [w.code for w in env.warnings],
            },
            hint=(
                "The pose formats need --include-poses: re-run with "
                "spolia report build --include-poses --json"
                if pose_formats and not include_poses
                else "Ask for a format that can be produced, e.g. "
                "spolia report build --format json --json"
            ),
        )

    for path_str in written:
        role = Path(path_str).suffix.lstrip(".")
        env.add_artifact(f"report_{role}", path_str, bytes=Path(path_str).stat().st_size)
    env.counts = Counts(total=len(chosen_formats), done=len(written))
    # Record which selection this report actually describes, and which
    # formats actually landed, so ``status`` can tell a current report from a
    # stale or partial one. Recording the *requested* key let a report built
    # from a fallback claim to describe the current selection, and recording a
    # full key while `select run` suggests a short one made a correctly built
    # report read as stale.
    manifest = {
        "select_key": described,
        "sets_file": str(sets_path),
        # What was written, not what was asked for: --no-include-poses drops
        # the pose formats, and a manifest claiming them read as ready. The
        # format is recorded by the writer, so a file name cannot be mapped
        # back to the wrong one.
        "formats": sorted({fmt for fmt, _ in produced}),
        "artifacts": [{"format": fmt, "path": path} for fmt, path in produced],
        "written": written,
        "run_id": ctx.run_id,
    }
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.manifest.json").write_text(
        json.dumps(manifest, separators=(",", ":"), sort_keys=True) + "\n"
    )
    env.result = {
        "out_dir": str(target),
        "written": written,
        "formats": manifest["formats"],
        "formats_requested": chosen_formats,
        "select_key": described,
        "library": library,
        "sets_reported": min(limit, len(payload["sets"])),
        "caveats": list(builders.CAVEATS),
    }
    if fell_back and current_key is not None:
        env.warn(
            "REPORT_NOT_CURRENT_SELECTION",
            "This report describes an earlier selection; the current "
            "configuration's selection has not been run.",
            "Run: spolia select run --json, then: spolia report build --json",
        )
    # Replay the selection's warnings so a reader of the report sees them too.
    for w in payload.get("warnings", []):
        env.warn(
            str(w.get("code", "SELECT_WARNING")),
            str(w.get("message", "")),
            str(w.get("hint", "")),
        )
    env.suggest(
        f"open {target / 'report.html'}"
        if "html" in chosen_formats
        else f"cat {target / 'report.md'}",
        "Human-readable summary of the selected fragment sets.",
    )
    return env


def _write_sdf(
    ctx: Ctx, env: Envelope, target: Path, geometry: list[dict[str, Any]]
) -> Path:
    """Prefer a bonded SDF; fall back to coordinates only, and say so.

    A coordinates-only SDF has no connectivity, which makes it close to useless
    to a chemist, so the pose is rebuilt against the cached ligand PDBQT first.
    """
    from spolia.report import builders
    from spolia.report import poses as pose_tools

    path = target / "best_set.sdf"
    rebuilt: list[pose_tools.RebuiltPose] = []
    for frag in geometry:
        ligand_key = frag.get("ligand_key")
        if not ligand_key:
            continue
        got = pose_tools.rebuild(
            fragment=frag,
            ligand_pdbqt_path=ctx.workdir.ligand_pdbqt(str(ligand_key)),
            coords=frag["all_coords"],
        )
        if got is not None and got.mol is not None:
            rebuilt.append(got)

    if rebuilt and len(rebuilt) == len(geometry) and pose_tools.write_sdf(path, rebuilt):
        return path
    env.warn(
        "SDF_WITHOUT_BONDS",
        f"Only {len(rebuilt)} of {len(geometry)} pose(s) could be rebuilt with "
        f"connectivity, so the SDF holds coordinates without bonds.",
        (
            "The cached ligand PDBQT files must still be present for bonds to "
            "be recovered. Re-run: spolia library prepare --json"
        ),
    )
    return builders.build_sdf(path, poses=geometry)
