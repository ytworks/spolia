"""``spolia subpockets build`` -- decompose the pocket on its own.

Selection builds sub-pockets implicitly, but having it as a stage of its own
matters: the decomposition is the part of the objective most worth inspecting
before trusting a coverage score, and the two routes disagree sharply on real
data (multiple regions from the cavity, one from clustering pose hot spots).
"""

from __future__ import annotations

import shlex
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spolia.subpockets import Subpockets

from spolia.cli.common import Ctx
from spolia.core.envelope import CacheInfo, Counts, Envelope, Status


def body(ctx: Ctx) -> Envelope:
    from spolia.cli.dock_cmd import _resolve_receptor
    from spolia.core import db
    from spolia.core.errors import PosesNotCached
    from spolia.core.hashing import digest
    from spolia.select import pipeline
    from spolia.select.keys import configured_spheres, shortlist_identity
    from spolia.subpockets import Subpockets, cache_version

    cfg = ctx.config.select
    env = ctx.envelope()
    receptor = _resolve_receptor(ctx)
    rk, bk = str(receptor["receptor_key"]), str(receptor["box_key"])
    box = receptor.get("box") or {}
    center = tuple(box.get("center") or (0.0, 0.0, 0.0))
    size = tuple(box.get("size") or (0.0, 0.0, 0.0))

    spheres = configured_spheres(cfg)
    read = (
        db.read_transaction(ctx.workdir.db, preview=ctx.dry_run)
        if cfg.subpockets == "poses"
        else nullcontext(None)
    )
    with read as con:
        identity = None
        if cfg.subpockets == "poses":
            if con is not None:
                identity = shortlist_identity(
                    ctx.config, ctx.workdir, receptor_key=rk, box_key=bk, con=con
                )
            if identity is None:
                raise PosesNotCached("No cached poses in the configured docking scope.")
        route_inputs = (
            (cfg.min_blocked_rays, cfg.max_pockets)
            if cfg.subpockets == "receptor"
            else (spheres.digest if spheres else None, identity.key if identity else None)
        )
        key = digest(
            cache_version(cfg.subpockets),
            rk,
            bk,
            cfg.subpockets,
            cfg.voxel_spacing,
            *route_inputs,
        )
        target = ctx.workdir.subpockets_file(key)
        env.cache = CacheInfo(
            stage="subpockets",
            key=key,
            hit=False,
            inputs={"receptor_key": rk, "box_key": bk, "route": cfg.subpockets},
        )

        if not ctx.force and (found := Subpockets.read(target)) is not None:
            env.status = Status.NOOP
            env.cache.hit = True
            env.result = _payload(found, target, cached=True)
            env.add_artifact("subpockets", str(target))
            _advise(ctx, env, found)
            return env

        if ctx.dry_run:
            env.result = {
                "dry_run": True,
                "route": cfg.subpockets,
                "writes_planned": [str(target)],
            }
            return env

        poses = []
        if identity is not None:
            poses = pipeline.load_poses(
                con, receptor_key=rk, box_key=bk, dock_keys=identity.plan.dock_keys
            )

    ctx.workdir.ensure()
    ctx.log(f"decomposing the pocket via the {cfg.subpockets} route", level=0)
    found = pipeline.build_subpockets(
        cfg,
        poses=poses,
        spheres=spheres,
        receptor_pdbqt=Path(receptor["pdbqt"]),
        center=center,  # type: ignore[arg-type]
        size=size,  # type: ignore[arg-type]
    )
    found.write(target)

    env.counts = Counts(total=found.count, done=found.count)
    env.result = _payload(found, target, cached=False)
    env.add_artifact("subpockets", str(target), bytes=target.stat().st_size)
    _advise(ctx, env, found)
    return env


def _advise(ctx: Ctx, env: Envelope, found: Subpockets) -> None:
    if found.count == 0:
        env.warn(
            "NO_SUBPOCKETS_FOUND",
            "The decomposition found no sub-pocket at all.",
            (
                "Verify that the box encloses the intended cavity. For a shallow "
                "receptor pocket, consider lowering --min-blocked-rays. "
                "Use --subpockets file to supply regions directly."
            ),
        )
    elif found.count == 1:
        env.warn(
            "SUBPOCKETS_NOT_RESOLVED",
            "Only one sub-pocket was found, so the coverage term cannot "
            "distinguish between sets.",
            (
                "Inspect the region and its extent. For the receptor route, "
                "check whether --max-pockets limits the number of regions."
            ),
        )
    if found.count:
        _suggest(ctx, env, found)


def _payload(found: Subpockets, target: Path, *, cached: bool) -> dict[str, object]:
    return {
        "cached": cached,
        "path": str(target),
        "method": found.method,
        "count": found.count,
        "assign_within": found.assign_within,
        "params": found.params,
        "regions": [
            {
                "index": index,
                "centre": [round(float(c), 3) for c in centre],
                "extent": round(float(radius), 3),
                **(
                    {"voxels": len(found.voxel_indices[index])}
                    if found.method == "receptor"
                    else {}
                ),
            }
            for index, (centre, radius) in enumerate(
                zip(found.centres, found.radii, strict=False)
            )
        ],
        "digest": found.digest,
        "note": (
            "The receptor route assigns a centroid by cavity voxel. Outside "
            "the cavity it uses the nearest centre within 3 Å. File spheres "
            "use their specified radii. The 'poses' route is circular because "
            "the same scores define the hot spots and rank the sets."
        ),
    }


def _suggest(ctx: Ctx, env: Envelope, found: Subpockets) -> None:
    # Region count does not tell us how many fragments can fit together.
    # Read the current request even on a hit: the cache keys sphere files by
    # content, and the path saved with an earlier build may no longer exist.
    cfg = ctx.config.select
    command = [
        "spolia",
        "select",
        "run",
        "--set-size",
        str(cfg.set_size),
        "--subpockets",
        cfg.subpockets,
        "--voxel-spacing",
        str(cfg.voxel_spacing),
        "--min-blocked-rays",
        str(cfg.min_blocked_rays),
    ]
    if cfg.subpockets == "receptor":
        command.extend(["--max-pockets", str(cfg.max_pockets)])
    elif cfg.subpockets == "file" and cfg.subpockets_file:
        path = Path(cfg.subpockets_file).expanduser().absolute()
        command.extend(["--subpockets-file", str(path)])
    command.extend(["--workdir", str(ctx.workdir.root)])
    if ctx.config_path is not None:
        command.extend(["--config", str(ctx.config_path.absolute())])
    if ctx.provenance.get("project.seed", "").startswith("flag:"):
        command.extend(["--seed", str(ctx.config.project.seed)])
    if ctx.config.project.ignore_tool_versions:
        command.append("--ignore-tool-versions")
    command.append("--json")
    env.suggest(
        shlex.join(command),
        f"{found.count} sub-pocket(s) were resolved. Select sets from the available poses.",
    )
