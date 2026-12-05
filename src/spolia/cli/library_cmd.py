"""``spolia library`` -- import, prepare, ls."""

from __future__ import annotations

from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import CacheInfo, Counts, Envelope, Status


def import_body(ctx: Ctx) -> Envelope:
    from spolia.chem import manifest
    from spolia.chem.importer import _resolve_inputs, key_for, persist, run_import

    cfg = ctx.config.library_import
    env = ctx.envelope()
    name = cfg.name

    paths = _resolve_inputs(cfg)
    key, inputs = key_for(cfg, paths)
    manifest_path = ctx.workdir.library_manifest(name)
    meta_path = ctx.workdir.library_meta(name)
    existing = manifest.read_meta(meta_path)

    env.cache = CacheInfo(
        stage="library-import",
        key=key,
        hit=False,
        inputs={i["path"]: i["digest"] for i in inputs},
    )

    # --- cache hit ---
    if existing is not None and existing.key == key and not ctx.force:
        kept = manifest.count_manifest(manifest_path)
        env.status = Status.NOOP
        env.cache.hit = True
        env.counts = Counts(total=kept, cached=kept)
        env.result = {
            "library": name,
            "manifest": str(manifest_path),
            "counts": existing.counts,
            "created_at": existing.created_at,
        }
        env.add_artifact("manifest", str(manifest_path))
        _suggest_next(env, name, kept)
        return env

    if ctx.dry_run:
        env.result = {
            "dry_run": True,
            "library": name,
            "plan": [
                {
                    "stage": "library-import",
                    "action": "run",
                    "inputs": [i["path"] for i in inputs],
                    "note": (
                        "Record counts are unknown until the file is read; "
                        "--dry-run only validates inputs and parameters."
                    ),
                }
            ],
            "writes_planned": [str(manifest_path), str(meta_path)],
        }
        return env

    ctx.log(f"importing {len(paths)} file(s) into library {name!r}", level=0)
    result = run_import(cfg, seed=ctx.config.project.seed)
    ctx.workdir.ensure()
    written = persist(
        result,
        manifest_path=manifest_path,
        meta_path=meta_path,
        rejects_path=ctx.workdir.library_rejects(name),
        keep_rejects=cfg.keep_rejects,
    )

    c = result.counts
    env.counts = Counts(
        total=c["read"],
        done=c["kept"],
        failed=c["parse_failed"],
        skipped=c["filtered_out"] + c["deduped"],
    )
    env.result = {
        "library": name,
        "manifest": str(manifest_path),
        "counts": c,
        "inputs": [i["path"] for i in inputs],
    }
    env.add_artifact("manifest", str(manifest_path), bytes=manifest_path.stat().st_size)
    if written["reject_rows"]:
        env.add_artifact("rejects", str(ctx.workdir.library_rejects(name)))
    _warn_on_attrition(env, c)
    _suggest_next(env, name, c["kept"])
    return env


def _warn_on_attrition(env: Envelope, counts: dict[str, Any]) -> None:
    read, kept = counts["read"], counts["kept"]
    if not read:
        return
    if counts["parse_failed"]:
        env.warn(
            "INPUT_RECORDS_UNPARSEABLE",
            f"{counts['parse_failed']} of {read} record(s) could not be parsed.",
            "See the rejects artifact; rule='parse_failed' rows list each one.",
            count=counts["parse_failed"],
        )
    if kept / read < 0.5:
        dominant = max(
            counts["filtered_out_by"].items(), key=lambda kv: kv[1], default=(None, 0)
        )
        env.warn(
            "HIGH_ATTRITION",
            f"Only {kept} of {read} molecules survived filtering"
            + (f"; {dominant[0]} rejected {dominant[1]}." if dominant[0] else "."),
            (
                "result.counts.filtered_out_by shows which rule removed how "
                "many. Relax that limit (e.g. --mw-max, --heavy-atoms-max, "
                "--logp-max) or pass --no-rule-of-three if the library is not "
                "fragment-sized."
            ),
        )


def _suggest_next(env: Envelope, name: str, kept: int) -> None:
    env.suggest(
        f"spolia library prepare --library {name} --json",
        f"{kept} fragment(s) are imported but not yet converted to 3D pdbqt.",
    )


def ls_body(ctx: Ctx) -> Envelope:
    from spolia.chem import manifest

    env = ctx.envelope()
    root = ctx.workdir.root / "library"
    libs = []
    if root.is_dir():
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            meta = manifest.read_meta(ctx.workdir.library_meta(d.name))
            libs.append(
                {
                    "name": d.name,
                    "key": meta.key if meta else None,
                    "created_at": meta.created_at if meta else None,
                    "counts": meta.counts if meta else {},
                    "rows": manifest.count_manifest(ctx.workdir.library_manifest(d.name)),
                }
            )
    env.result = {"libraries": libs}
    if not libs:
        env.warn(
            "NO_LIBRARIES",
            "No libraries have been imported into this workdir.",
            (
                "Ask the human for a downloaded Enamine fragment SD file, then: "
                "spolia library import --input <file.sdf> --json"
            ),
        )
    return env
