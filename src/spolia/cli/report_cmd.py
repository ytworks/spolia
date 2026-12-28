"""``spolia report build`` -- turn a selection into shareable artifacts."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from spolia.chem.pdbqt import element_for_atom_type
from spolia.cli.common import Ctx
from spolia.core.atomic import write_json
from spolia.core.envelope import Counts, Envelope
from spolia.core.errors import StageNotReady

_RESELECT = "Run spolia select run --json with the intended configuration and use its new selection key."
_POSE_FORMATS = {"sdf", "pdb-complex"}


def _smiles_by_fragment(ctx: Ctx, library: str) -> dict[str, str]:
    from spolia.chem.manifest import read_manifest

    path = ctx.workdir.library_manifest(library)
    if not path.is_file():
        return {}
    return {e.fragment_id: e.smiles for e in read_manifest(path)}


def _has_selection_keys(payload: dict[str, Any]) -> bool:
    from spolia.core.hashing import short

    # Only a single cache directory component may come from a saved key.
    for key in (payload.get("receptor_key"), payload.get("box_key")):
        if not isinstance(key, str):
            return False
        part = short(key)
        if part in {"", ".", ".."} or Path(part).name != part:
            return False
    return True


def _selection_receptor(
    ctx: Ctx, payload: dict[str, Any]
) -> tuple[dict[str, Any], Path | None]:
    """Resolve the exact cached preparation, including after a workdir move."""
    from spolia.receptor.prepare import read_meta

    if not _has_selection_keys(payload):
        return {"note": "The selection did not record its receptor and box."}, None

    rk, bk = payload["receptor_key"], payload["box_key"]
    info = {"receptor_key": rk, "box_key": bk}
    meta = read_meta(ctx.workdir.receptor_meta(rk, bk))
    # Directory names are shortened keys. Check both full keys before using
    # the metadata and never follow a saved absolute path into another workdir.
    if (
        not isinstance(meta, dict)
        or meta.get("receptor_key") != rk
        or meta.get("box_key") != bk
    ):
        return info, None
    info.update({k: meta.get(k) for k in ("pdb", "box", "atoms")})
    pdbqt = ctx.workdir.receptor_pdbqt(rk, bk)
    return info, pdbqt if pdbqt.is_file() else None


def _missing_receptor(payload: dict[str, Any]) -> StageNotReady:
    return StageNotReady(
        "The receptor and box recorded by this selection are unavailable.",
        details={k: payload.get(k) for k in ("receptor_key", "box_key")},
        hint="Restore that preparation with spolia receptor prepare --json using the original inputs.",
    )


def _require_provenance(payload: dict[str, Any]) -> None:
    if (
        not _has_selection_keys(payload)
        or not isinstance(payload.get("dock_generations"), dict)
        or not payload["dock_generations"]
    ):
        raise StageNotReady(
            "This selection lacks the receptor, box or docking history needed to verify its poses.",
            hint=_RESELECT,
        )


def _load_pose_geometry(
    ctx: Ctx, payload: dict[str, Any], rank: int | None
) -> list[dict[str, Any]]:
    """Verify the entire selection in one snapshot, decoding only the requested set."""
    from spolia.core import db

    _require_provenance(payload)
    rk, bk = payload["receptor_key"], payload["box_key"]
    generations = payload["dock_generations"]
    fragments = payload["sets"][rank - 1].get("fragments", []) if rank is not None else []
    if rank is not None and not fragments:
        raise StageNotReady("The selected set has no recorded fragments.", hint=_RESELECT)

    with db.read_transaction(ctx.workdir.db, preview=ctx.dry_run) as con:
        if con is None:
            raise StageNotReady(
                "The pose database for this selection is unavailable.",
                hint="Restore the pose database or run spolia dock run --json. "
                + _RESELECT,
            )
        # The same mode may occur in many sets. Check every distinct reference
        # before exporting any part of the ranking, including after a re-dock
        # under the same dock key and mode number.
        references = dict.fromkeys(
            (frag.get("dock_key"), frag.get("mode_index"), frag.get("fragment_id"))
            for entry in payload["sets"]
            for frag in entry.get("fragments", [])
        )
        for dock_key, mode, fragment_id in references:
            row = con.execute(
                "SELECT d.run_id, d.created_at FROM poses p JOIN docks d USING(dock_key)"
                " WHERE p.dock_key=? AND p.mode_index=? AND d.fragment_id=?"
                " AND d.receptor_key=? AND d.box_key=? AND d.status='ok'",
                (dock_key, mode, fragment_id, rk, bk),
            ).fetchone()
            if row is None or generations.get(dock_key) != [
                row["run_id"],
                row["created_at"],
            ]:
                raise StageNotReady(
                    "A pose referenced by the selection is missing, failed or has been replaced.",
                    details={
                        "dock_key": dock_key,
                        "mode_index": mode,
                        "fragment_id": fragment_id,
                    },
                    hint=_RESELECT,
                )

        if rank is None:
            return []
        rows = [
            con.execute(
                "SELECT p.*, d.ligand_key FROM poses p JOIN docks d USING(dock_key)"
                " WHERE p.dock_key=? AND p.mode_index=?",
                (frag["dock_key"], frag["mode_index"]),
            ).fetchone()
            for frag in fragments
        ]

    import numpy as np

    out: list[dict[str, Any]] = []
    for frag, row in zip(fragments, rows, strict=True):
        n_atoms = int(row["n_atoms"])
        coords = np.frombuffer(db.coordinate_bytes(row), dtype=np.float32).reshape(
            n_atoms, 3
        )
        types = str(row["atom_types"]).split(",")
        keep = [
            (t, c)
            for t, c in zip(types, coords, strict=False)
            if t not in {"H", "HD", "HS"}
        ]
        out.append(
            {
                **frag,
                "elements": [element_for_atom_type(t) for t, _ in keep],
                "coords": [(float(c[0]), float(c[1]), float(c[2])) for _, c in keep],
                # The full array (polar hydrogens included) and the ligand
                # key let the pose be rebuilt with bonds against the cached
                # ligand PDBQT, which needs a positional one-to-one match.
                "all_coords": coords,
                "ligand_key": row["ligand_key"],
            }
        )
    return out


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
    from spolia.cli.select_cmd import _current_select_key, resolve_sets
    from spolia.docking.plan import resolve_library
    from spolia.report import builders

    cfg = ctx.config.report
    env = ctx.envelope()
    chosen_formats = formats or list(cfg.format)
    limit = top_k if top_k is not None else cfg.top_k

    sets_path, payload, current_key = resolve_sets(
        ctx, env, select_key, fallback_code="REPORT_NOT_CURRENT_SELECTION"
    )
    described = sets_path.parent.name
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

        if select_key is not None:
            current_key = _current_select_key(ctx)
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

    # Verify before writing anything. A historical score table is useful even
    # without its poses, but a partial or substituted complex would be wrong.
    available = [f for f in chosen_formats if include_poses or f not in _POSE_FORMATS]
    receptor_info, receptor_pdbqt = _selection_receptor(ctx, payload)
    geometry: list[dict[str, Any]] = []
    try:
        # A numbers-only report should warn about a replaced dock too.
        # Checking the row metadata does not require reading any coordinates.
        geometry = _load_pose_geometry(
            ctx, payload, rank=1 if _POSE_FORMATS.intersection(available) else None
        )
    except StageNotReady as exc:
        available = [f for f in available if f not in _POSE_FORMATS]
        if not available and include_poses:
            raise
        env.warn("POSE_GEOMETRY_UNAVAILABLE", exc.message, exc.hint)
    if "pdb-complex" in available and receptor_pdbqt is None:
        error = _missing_receptor(payload)
        available = [f for f in available if f != "pdb-complex"]
        if not available:
            raise error
        env.warn("RECEPTOR_UNAVAILABLE_FOR_COMPLEX", error.message, error.hint)

    # Keep provenance warnings in the shareable report as well as stdout.
    for w in payload.get("warnings", []):
        env.warn(
            str(w.get("code", "SELECT_WARNING")),
            str(w.get("message", "")),
            str(w.get("hint", "")),
        )
    payload["warnings"] = [
        {"code": warning.code, "message": warning.message, "hint": warning.hint}
        for warning in env.warnings
    ]
    inputs = builders.ReportInputs.from_payload(
        payload,
        receptor=receptor_info,
        library=library,
        spolia_version=__version__,
        title=title or cfg.title,
    )

    if not available:
        from spolia.core.errors import NoMatchingPoses

        pose_formats = _POSE_FORMATS.intersection(chosen_formats)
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

    target = Path(out_dir) if out_dir else ctx.workdir.report_dir(ctx.run_id)
    manifest_path = target / "report.manifest.json"
    if ctx.dry_run:
        pose_names = {"sdf": "best_set.sdf", "pdb-complex": "best_set_complex.pdb"}
        env.result = {
            "dry_run": True,
            "select_key": described,
            "formats": available,
            "sets_available": len(payload["sets"]),
            "writes_planned": [
                *(str(target / pose_names.get(f, f"report.{f}")) for f in available),
                str(manifest_path),
            ],
        }
        return env

    ctx.workdir.ensure()
    produced: list[tuple[str, str]] = []
    for fmt in available:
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
        elif fmt == "sdf":
            produced.append((fmt, str(_write_sdf(ctx, env, target, geometry))))
        elif fmt == "pdb-complex" and receptor_pdbqt is not None:
            complex_path = builders.build_complex_pdb(
                target / "best_set_complex.pdb",
                receptor_pdbqt=receptor_pdbqt,
                poses=geometry,
            )
            produced.append((fmt, str(complex_path)))

    written = [path for _, path in produced]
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
    write_json(manifest_path, manifest)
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
    artifacts = dict(produced)
    summary = artifacts.get("html") or artifacts.get("md") or written[0]
    viewer = "open" if summary.endswith(".html") else "cat"
    env.suggest(
        f"{viewer} {shlex.quote(summary)}",
        "View the report for the selected fragment sets.",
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
