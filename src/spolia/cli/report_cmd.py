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

    path = ctx.workdir.db
    if not path.is_file():
        return []
    con = db.connect(path, read_only=True)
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
    from spolia.report import builders

    cfg = ctx.config.report
    env = ctx.envelope()
    chosen_formats = formats or list(cfg.format)
    limit = top_k if top_k is not None else cfg.top_k

    sets_path = _latest_sets(ctx, select_key)
    if sets_path is None:
        raise StageNotReady(
            "No selection results found in this workdir.",
            details={"required_command": "spolia select run --json"},
            hint="Run: spolia select run --set-size 3 --json",
        )
    payload = json.loads(sets_path.read_text())
    if not payload.get("sets"):
        raise StageNotReady(
            "The selection produced no sets to report.",
            details={"sets_file": str(sets_path)},
            hint="Re-run: spolia select run --json",
        )

    library = ctx.config.library_import.name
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
    written: list[str] = []
    for fmt in chosen_formats:
        if fmt == "json":
            written.append(
                str(builders.build_json(inputs, target / "report.json", top_k=limit))
            )
        elif fmt == "md":
            written.append(
                str(builders.build_markdown(inputs, target / "report.md", top_k=limit))
            )
        elif fmt == "csv":
            written.append(
                str(builders.build_csv(inputs, target / "report.csv", top_k=limit))
            )
        elif fmt == "html":
            written.append(
                str(
                    builders.build_html(
                        inputs,
                        target / "report.html",
                        top_k=limit,
                        embed_images=embed_images,
                    )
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
                written.append(str(_write_sdf(ctx, env, target, geometry)))
            elif receptor_pdbqt is not None and receptor_pdbqt.is_file():
                written.append(
                    str(
                        builders.build_complex_pdb(
                            target / "best_set_complex.pdb",
                            receptor_pdbqt=receptor_pdbqt,
                            poses=geometry,
                        )
                    )
                )
            else:
                env.warn(
                    "RECEPTOR_UNAVAILABLE_FOR_COMPLEX",
                    "No prepared receptor, so the complex PDB was skipped.",
                    "Run: spolia receptor prepare ... --json",
                )

    for path_str in written:
        role = Path(path_str).suffix.lstrip(".")
        env.add_artifact(f"report_{role}", path_str, bytes=Path(path_str).stat().st_size)
    env.counts = Counts(total=len(chosen_formats), done=len(written))
    env.result = {
        "out_dir": str(target),
        "written": written,
        "formats": chosen_formats,
        "sets_reported": min(limit, len(payload["sets"])),
        "caveats": list(builders.CAVEATS),
    }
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
