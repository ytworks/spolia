"""``spolia receptor`` -- prepare, ls."""

from __future__ import annotations

from spolia.cli.common import Ctx
from spolia.core.envelope import CacheInfo, Envelope, Status


def prepare_body(ctx: Ctx) -> Envelope:
    from pathlib import Path

    from spolia.receptor import prepare as rp

    cfg = ctx.config.receptor
    env = ctx.envelope()

    if cfg.pdb is None:
        from spolia.core.errors import InputUnreadable

        raise InputUnreadable(
            "No receptor PDB is configured.",
            details={"config_key": "receptor.pdb"},
            hint=(
                "Pass --pdb <receptor.pdb>, or set receptor.pdb in spolia.toml. "
                "Ask the human which structure to dock into."
            ),
        )
    if not cfg.box.is_complete:
        from spolia.core.errors import BoxRequired

        raise BoxRequired(
            "The docking box is incomplete.",
            details={"missing": cfg.box.missing, "pdb": cfg.pdb},
        )

    pdb = Path(cfg.pdb).expanduser()
    if not pdb.is_file():
        from spolia.core.errors import InputUnreadable

        raise InputUnreadable(
            f"Receptor PDB not found: {pdb}",
            details={"path": str(pdb)},
            hint="Check the path, or ask the human for the correct receptor file.",
        )

    ignore = ctx.config.project.ignore_tool_versions
    rk, bk = rp.keys_for(cfg, pdb, ignore_tool_versions=ignore)
    out_dir = ctx.workdir.receptor_dir(rk, bk)
    meta_path = ctx.workdir.receptor_meta(rk, bk)
    pdbqt_path = ctx.workdir.receptor_pdbqt(rk, bk)
    clean_path = ctx.workdir.receptor_clean_pdb(rk, bk)
    existing = rp.read_meta(meta_path)

    env.cache = CacheInfo(
        stage="receptor-prepare",
        key=rk,
        hit=False,
        inputs={"pdb": str(pdb), "box_key": bk},
    )

    if (
        existing is not None
        and existing.get("receptor_key") == rk
        and existing.get("box_key") == bk
        and pdbqt_path.is_file()
        and not ctx.force
    ):
        env.status = Status.NOOP
        env.cache.hit = True
        env.result = {
            "receptor": str(pdbqt_path),
            "clean_pdb": existing.get("clean_pdb"),
            "receptor_key": rk,
            "box_key": bk,
            "atoms": existing.get("atoms"),
            "box": existing.get("box"),
        }
        env.add_artifact("receptor_pdbqt", str(pdbqt_path))
        _suggest_dock(env)
        return env

    if ctx.dry_run:
        env.result = {
            "dry_run": True,
            "plan": [{"stage": "receptor-prepare", "action": "run", "items": 1}],
            "box": {"center": list(cfg.box.center), "size": list(cfg.box.size)},
            "writes_planned": [str(pdbqt_path), str(meta_path)],
        }
        if rp.needs_filter(cfg, pdb):
            env.result["writes_planned"].append(str(clean_path))
        return env

    ctx.workdir.ensure()
    ctx.log(f"preparing receptor from {pdb.name}", level=0)
    # This stage is one external process, so the only way --timeout can bound
    # it is to hand the remaining budget to the subprocess: checking a
    # deadline afterwards would report a timeout having already waited it out.
    from spolia.core.errors import CommandTimeout, ExternalToolFailed

    ctx.check_deadline()
    left = ctx.time_left()
    try:
        prepared = rp.prepare(
            cfg,
            out_dir=out_dir,
            clean_pdb=clean_path,
            ignore_tool_versions=ignore,
            **({"timeout": left} if left is not None else {}),
        )
    except ExternalToolFailed as exc:
        # The tool was killed by the budget the caller set, so report that
        # rather than blaming Meeko for stopping.
        remaining = ctx.time_left()
        if left is not None and remaining is not None and remaining <= 0:
            raise CommandTimeout(
                f"The --timeout of {ctx.timeout}s was exceeded while "
                f"preparing the receptor.",
                details={"timeout_s": ctx.timeout, "command": ctx.command},
            ) from exc
        raise
    rp.write_meta(meta_path, prepared, cfg)

    env.result = {
        "receptor": prepared.pdbqt,
        "clean_pdb": prepared.clean_pdb,
        "receptor_key": prepared.receptor_key,
        "box_key": prepared.box_key,
        "atoms": prepared.atoms,
        "box": {"center": list(cfg.box.center), "size": list(cfg.box.size)},
        "flex_pdbqt": prepared.flex_pdbqt,
    }
    env.add_artifact("receptor_pdbqt", prepared.pdbqt)
    if prepared.atoms == 0:
        env.warn(
            "RECEPTOR_EMPTY",
            "The prepared receptor contains no atoms.",
            "Check the chain selection and that the PDB holds protein atoms.",
        )
    _suggest_dock(env)
    return env


def _suggest_dock(env: Envelope) -> None:
    env.suggest("spolia dock run --json", "The receptor and box are ready for docking.")


def ls_body(ctx: Ctx) -> Envelope:
    from spolia.receptor import prepare as rp

    env = ctx.envelope()
    found = []
    for d in ctx.workdir.iter_prepared_receptors():
        meta = rp.read_meta(d / "meta.json")
        if meta:
            found.append(
                {
                    "receptor_key": meta.get("receptor_key"),
                    "box_key": meta.get("box_key"),
                    "pdb": meta.get("pdb"),
                    "atoms": meta.get("atoms"),
                    "box": meta.get("box"),
                    "pdbqt": meta.get("pdbqt"),
                }
            )
    env.result = {"receptors": found}
    if not found:
        env.warn(
            "NO_RECEPTORS",
            "No receptor has been prepared in this workdir.",
            (
                "Ask the human for the receptor PDB and the docking box, then: "
                "spolia receptor prepare --pdb <file.pdb> --center-x <X> "
                "--center-y <Y> --center-z <Z> --size-x <A> --size-y <B> "
                "--size-z <C> --json"
            ),
        )
    return env
