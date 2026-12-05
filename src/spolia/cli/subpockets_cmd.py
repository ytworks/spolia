"""``spolia subpockets build`` -- decompose the pocket on its own.

Selection builds sub-pockets implicitly, but having it as a stage of its own
matters: the decomposition is the part of the objective most worth inspecting
before trusting a coverage score, and the two routes disagree sharply on real
data (five regions from the cavity, one from clustering pose hot spots).
"""

from __future__ import annotations

from pathlib import Path

from spolia.cli.common import Ctx
from spolia.core.envelope import CacheInfo, Counts, Envelope, Status


def body(ctx: Ctx) -> Envelope:
    from spolia.cli.dock_cmd import _resolve_receptor
    from spolia.core import db
    from spolia.core.hashing import digest
    from spolia.select import pipeline
    from spolia.subpockets import Subpockets

    cfg = ctx.config.select
    env = ctx.envelope()
    receptor = _resolve_receptor(ctx)
    rk, bk = str(receptor["receptor_key"]), str(receptor["box_key"])
    box = receptor.get("box") or {}
    center = tuple(box.get("center") or (0.0, 0.0, 0.0))
    size = tuple(box.get("size") or (0.0, 0.0, 0.0))

    key = digest(
        "subpockets.v1",
        rk,
        bk,
        cfg.subpockets,
        cfg.voxel_spacing,
        cfg.subpockets_file or "",
    )
    out_dir = ctx.workdir.root / "results" / "subpockets"
    target = out_dir / f"{key.split(':')[-1][:16]}.json"
    env.cache = CacheInfo(
        stage="subpockets",
        key=key,
        hit=False,
        inputs={"receptor_key": rk, "box_key": bk, "route": cfg.subpockets},
    )

    if target.is_file() and not ctx.force:
        found = Subpockets.read(target)
        env.status = Status.NOOP
        env.cache.hit = True
        env.result = _payload(found, target, cached=True)
        env.add_artifact("subpockets", str(target))
        _suggest(env, found)
        return env

    if ctx.dry_run:
        env.result = {
            "dry_run": True,
            "route": cfg.subpockets,
            "writes_planned": [str(target)],
        }
        return env

    poses = []
    if cfg.subpockets == "poses" and ctx.workdir.db.is_file():
        con = db.connect(ctx.workdir.db, read_only=True)
        try:
            poses = pipeline.load_poses(con, receptor_key=rk, box_key=bk)
        finally:
            con.close()

    ctx.workdir.ensure()
    ctx.log(f"decomposing the pocket via the {cfg.subpockets} route", level=0)
    found = pipeline.build_subpockets(
        cfg,
        poses=poses,
        receptor_pdbqt=Path(receptor["pdbqt"]),
        center=center,  # type: ignore[arg-type]
        size=size,  # type: ignore[arg-type]
    )
    found.write(target)

    env.counts = Counts(total=found.count, done=found.count)
    env.result = _payload(found, target, cached=False)
    env.add_artifact("subpockets", str(target), bytes=target.stat().st_size)
    if found.count == 0:
        env.warn(
            "NO_SUBPOCKETS_FOUND",
            "The decomposition found no sub-pocket at all.",
            (
                "Check the box actually encloses a cavity. With --subpockets "
                "receptor, a box of mostly protein or mostly solvent yields "
                "nothing; --subpockets file lets you supply regions directly."
            ),
        )
    elif found.count == 1:
        env.warn(
            "SUBPOCKETS_NOT_RESOLVED",
            "Only one sub-pocket was found, so the coverage term cannot "
            "distinguish between sets.",
            (
                "Prefer --subpockets receptor over --subpockets poses: on real "
                "data the cavity route resolves several regions where "
                "clustering pose hot spots resolves one."
            ),
        )
    _suggest(env, found)
    return env


def _payload(found: object, target: Path, *, cached: bool) -> dict[str, object]:
    from spolia.subpockets import Subpockets

    assert isinstance(found, Subpockets) or found is None
    if found is None:
        return {"cached": cached, "path": str(target), "subpockets": None}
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
            }
            for index, (centre, radius) in enumerate(
                zip(found.centres, found.radii, strict=False)
            )
        ],
        "digest": found.digest,
        "note": (
            "Sub-pocket extents vary, so a pose is assigned to a region it "
            "falls inside rather than within one global radius. The 'poses' "
            "route is circular -- it defines hot spots with the same scoring "
            "function the objective optimizes -- which is why 'receptor' is "
            "the default."
        ),
    }


def _suggest(env: Envelope, found: object) -> None:
    from spolia.subpockets import Subpockets

    count = found.count if isinstance(found, Subpockets) else 0
    env.suggest(
        f"spolia select run --set-size {min(max(2, count), 5)} --json",
        f"{count} sub-pocket(s) were resolved; a set size at or below that can "
        f"occupy distinct regions.",
    )
