"""``spolia library`` -- import, prepare, ls."""

from __future__ import annotations

from typing import Any

from spolia.cli.common import Ctx
from spolia.core.envelope import CacheInfo, Counts, Envelope, Status
from spolia.core.hashing import digest


def import_body(ctx: Ctx) -> Envelope:
    from spolia.chem import manifest
    from spolia.chem.importer import _resolve_inputs, key_for, persist, run_import

    cfg = ctx.config.library_import
    env = ctx.envelope()
    name = cfg.name

    paths = _resolve_inputs(cfg)
    key, inputs = key_for(cfg, paths, seed=ctx.config.project.seed)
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
        _suggest_next(env, name, existing.counts.get("unique_fragments", kept))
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
    result = run_import(
        cfg,
        seed=ctx.config.project.seed,
        check=lambda read: ctx.check_deadline(done=read, total=0),
    )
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
    _suggest_next(env, name, c["unique_fragments"])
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


def prepare_body(ctx: Ctx) -> Envelope:
    from spolia.chem import manifest
    from spolia.chem.preparer import (
        Failure,
        Prepared,
        build_tasks,
        effective_workers,
        prep_params,
        run_pool,
    )
    from spolia.core.errors import LibraryNotPrepared, PartialFailure, StageNotReady
    from spolia.core.parallel import resolve_jobs
    from spolia.core.provenance import key_tool_versions

    cfg = ctx.config.library_prepare
    name = cfg.name if cfg.name != "default" else ctx.config.library_import.name
    env = ctx.envelope()

    manifest_path = ctx.workdir.library_manifest(name)
    if not manifest_path.is_file():
        raise StageNotReady(
            f"Library {name!r} has not been imported into {ctx.workdir.root}.",
            details={
                "library": name,
                "expected": str(manifest_path),
                "required_command": f"spolia library import --name {name} --json",
            },
            hint=(
                f"Run: spolia library import --input <file.sdf> --name {name} "
                f"--json  (list what exists with: spolia library ls --json)"
            ),
        )

    entries = list(manifest.read_manifest(manifest_path))
    if not entries:
        raise LibraryNotPrepared(
            f"Library {name!r} has an empty manifest.",
            details={"library": name, "manifest": str(manifest_path)},
        )

    tool_versions = key_tool_versions(ignore=ctx.config.project.ignore_tool_versions)
    todo, cached = build_tasks(
        entries,
        cfg,
        path_for=ctx.workdir.ligand_pdbqt,
        tool_versions=tool_versions,
        force=ctx.force,
    )
    jobs = resolve_jobs(ctx.config.project.jobs)
    n_ligands = len(todo) + len(cached)

    env.cache = CacheInfo(
        stage="library-prepare",
        key=digest(
            "prep.v1",
            prep_params(cfg),
            tool_versions,
            sorted({e.fragment_id for e in entries}),
        ),
        hit=not todo,
        inputs={"manifest": str(manifest_path)},
    )

    if ctx.dry_run:
        env.result = {
            "dry_run": True,
            "manifest_rows": len(entries),
            "library": name,
            "plan": [
                {
                    "stage": "library-prepare",
                    "action": "cached" if not todo else "run",
                    "items": len(todo),
                    "cached": len(cached),
                    "jobs": effective_workers(jobs, len(todo)),
                }
            ],
            "writes_planned": [str(ctx.workdir.ligand_cache)],
        }
        return env

    if not todo:
        env.status = Status.NOOP
        env.counts = Counts(total=n_ligands, cached=len(cached))
        env.result = {
            "library": name,
            "manifest_rows": len(entries),
            "prepared": len(cached),
            "pdbqt_dir": str(ctx.workdir.ligand_cache),
        }
        _suggest_dock(env, name, len(cached))
        return env

    ctx.workdir.ensure()
    workers = effective_workers(jobs, len(todo))
    ctx.log(
        f"preparing {len(todo)} ligand(s) on {workers} worker(s) "
        f"({len(cached)} already cached)",
        level=0,
    )

    prepared: list[Prepared] = []
    failures: list[Failure] = []

    def progress(done: int, total: int) -> None:
        if done == total or done % max(1, total // 10) == 0:
            ctx.log(f"  prepared {done}/{total}", level=0)

    for result in run_pool(
        todo,
        jobs=jobs,
        timeout_per_ligand=cfg.timeout_per_ligand,
        on_progress=progress,
    ):
        if isinstance(result, Failure):
            failures.append(result)
        else:
            prepared.append(result)
        # Between ligands: each prepared file is already on disk, so a
        # timeout here loses nothing and a re-run resumes.
        ctx.check_deadline(done=len(prepared) + len(failures), total=len(todo))

    total_ok = len(prepared) + len(cached)
    env.counts = Counts(
        total=n_ligands,
        done=len(prepared),
        cached=len(cached),
        failed=len(failures),
    )
    env.result = {
        "library": name,
        "manifest_rows": len(entries),
        "prepared": total_ok,
        "newly_prepared": len(prepared),
        "failed": len(failures),
        "pdbqt_dir": str(ctx.workdir.ligand_cache),
        "failures": [
            {"fragment_id": f.fragment_id, "stage": f.stage, "error": f.error}
            for f in failures[:20]
        ],
    }
    env.add_artifact("pdbqt_dir", str(ctx.workdir.ligand_cache))

    if failures:
        rate = len(failures) / len(todo)
        env.warn(
            "LIGAND_PREP_FAILED",
            f"{len(failures)} of {len(todo)} ligand(s) could not be prepared.",
            (
                "result.failures lists the stage and reason for the first 20. "
                "Re-running skips everything already cached, so retry with "
                "`spolia library prepare --json` after addressing them."
            ),
            count=len(failures),
        )
        if cfg.on_error == "fail" or rate > cfg.max_failure_rate:
            raise PartialFailure(
                f"{len(failures)} of {len(todo)} ligand(s) failed "
                f"({rate:.0%} > {cfg.max_failure_rate:.0%}).",
                details={
                    "failed": len(failures),
                    "attempted": len(todo),
                    "rate": round(rate, 4),
                    "max_failure_rate": cfg.max_failure_rate,
                    "examples": env.result["failures"][:5],
                },
            )

    _suggest_dock(env, name, total_ok)
    return env


def _suggest_dock(env: Envelope, name: str, prepared: int) -> None:
    env.suggest(
        "spolia receptor prepare --pdb <receptor.pdb> --center-x <X> "
        "--center-y <Y> --center-z <Z> --size-x <A> --size-y <B> --size-z <C> --json",
        f"{prepared} ligand(s) are ready; docking needs a prepared receptor. "
        f"Ask the human for the box if you do not have it.",
    )
