"""Regression checks for receptor cavities, coverage and pair geometry."""

from __future__ import annotations

import itertools
import json
import shlex
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from tests.cli_harness import run

from spolia.config.models import ConstraintConfig, ScoreConfig, SpoliaConfig
from spolia.core import db
from spolia.core.errors import NoSubpockets
from spolia.core.hashing import digest
from spolia.geometry import Grid, PairIndex, Pose, clash_count
from spolia.scoring import SetScorer
from spolia.select import pipeline
from spolia.subpockets import Subpockets, _partition, from_receptor


def _pose(uid: int, *points: tuple[float, float, float], label: int = -1) -> Pose:
    coords = np.asarray(points, dtype=np.float32)
    center = coords.mean(axis=0)
    return Pose(
        pose_uid=uid,
        dock_key=f"d{uid}",
        fragment_id=f"f{uid}",
        mode_index=0,
        inter=-6,
        total=-6,
        vinardo=None,
        heavy_coords=coords,
        centroid=center,
        radius_max=float(np.linalg.norm(coords - center, axis=1).max()),
        in_pocket=1,
        subpocket=label,
    )


def test_open_cavity_survives_while_bulk_solvent_is_removed(tmp_path: Path) -> None:
    # A hollow shell with an opening. A flood-fill from outside would lose
    # the cavity, while counting free space alone would include the exterior.
    coords = np.indices((7, 7, 7)).reshape(3, -1).T - 3
    shell = coords[(np.abs(coords).max(axis=1) == 3) & (coords != [0, 0, 3]).any(axis=1)]
    grid = Grid.for_box((0, 0, 0), (15, 15, 15))
    found = from_receptor(
        receptor_heavy=shell,
        center=(0, 0, 0),
        size=(15, 15, 15),
        probe=0.4,
        erode=0,
        max_pockets=32,
    )
    assert found.params["voxels_free"] > 3000
    assert found.params["voxels_cavity"] == 5**3
    assert found.count == 1
    assert found.radii[0] > found.assign_within == 3.0
    # Membership reaches the corner even though it lies beyond the fallback.
    # The enlarged extent does not expand the fallback outside the cavity.
    assert found.label(np.array([2, 2, 2])) == 0
    assert found.label(np.array([3, 0, 0])) == 0
    assert found.label(np.array([3.1, 0, 0])) == -1
    assert found.label(np.array([6, 6, 6])) == -1
    path = tmp_path / "subpockets.json"
    found.write(path)
    loaded = Subpockets.read(path)
    assert loaded is not None and loaded.digest == found.digest
    for label, indices in enumerate(loaded.voxel_indices):
        for index in indices:
            point = grid.origin + np.unravel_index(index, grid.dims) + 0.5
            assert np.max(np.abs(point)) < 3
            assert loaded.label(point) == label


@pytest.mark.parametrize("rays", [20, 17])
def test_flat_receptor_surface_does_not_define_a_pocket(rays: int) -> None:
    plane = np.array([(x, y, 0) for x in range(-8, 9, 2) for y in range(-8, 9, 2)])
    found = from_receptor(
        receptor_heavy=plane, center=(0, 0, 0), size=(17, 17, 17), min_blocked_rays=rays
    )
    assert found.count == 0
    assert found.params["voxels_free"] > 0
    assert found.params["voxels_buried"] == 0


def test_caller_can_relax_burial_for_a_shallow_bowl() -> None:
    # A 4 Å deep paraboloid reaching the surface at a 6 Å radius.
    xyz = np.indices((21, 21, 10)).reshape(3, -1).T - [10, 10, 9]
    x, y, z = xyz.T
    bowl = xyz[z <= -4 + 4 * (x**2 + y**2) / 36]
    center, size = (0, 0, 0), (25, 25, 25)
    strict = from_receptor(receptor_heavy=bowl, center=center, size=size)
    assert strict.count == 0
    relaxed = from_receptor(
        receptor_heavy=bowl, center=center, size=size, min_blocked_rays=17
    )
    assert relaxed.params["min_blocked_rays"] == 17
    assert relaxed.count > 0
    assert relaxed.params["voxels_labelled"] == relaxed.params["voxels_cavity"] == 83


def test_capping_labels_preserves_full_cavity_coverage(tmp_path: Path) -> None:
    # The shell encloses one 9x9x9 cavity.
    coords = np.indices((17, 17, 17)).reshape(3, -1).T - 8
    shell = coords[np.abs(coords).max(axis=1) == 8]
    center, size = (0, 0, 0), (21, 21, 21)
    grid = Grid.for_box(center, size)
    capped = from_receptor(receptor_heavy=shell, center=center, size=size, max_pockets=1)
    all_regions = from_receptor(
        receptor_heavy=shell, center=center, size=size, max_pockets=8
    )
    assert capped.count == 1 < all_regions.count
    assert capped.params["voxels_labelled"] == capped.params["voxels_cavity"] == 9**3
    labelled = {v for group in capped.voxel_indices for v in group}
    assert len(labelled) == 9**3
    assert np.array_equal(all_regions.indices, capped.indices)

    path = tmp_path / "cavity.json"
    capped.write(path)
    loaded = Subpockets.read(path)
    assert loaded == capped
    index = min(labelled)
    point = grid.origin + np.unravel_index(index, grid.dims) + 0.5
    poses = [_pose(0, tuple(point))]
    masks, n = pipeline._coverage_masks(grid, loaded, poses)
    expected, total = pipeline._coverage_masks(grid, all_regions, poses)
    assert n == total == 9**3
    assert np.array_equal(masks[0], expected[0])
    assert np.unpackbits(masks[0])[0] == 1


def test_components_have_a_reserved_label_then_share_the_extra_budget() -> None:
    short = np.indices((3, 3, 12)).reshape(3, -1).T
    long = np.indices((3, 3, 19)).reshape(3, -1).T + np.array([10, 0, 0])
    for components in ([short, long], [long, short]):
        regions = _partition(components, max_pockets=3, min_voxels=20, pitch=1)
        assert len(regions) == 3
        assert sum(len(group) for group in regions) == len(short) + len(long)
        assert sum(np.array_equal(group, short) for group in regions) == 1
        assert sum(np.min(group[:, 0]) >= 10 for group in regions) == 2


def test_partition_can_skip_an_invalid_intermediate_size() -> None:
    # The fourth seed produces a bad split. The fifth redistributes the cells.
    points = np.indices((2, 8, 13)).reshape(3, -1).T
    for cap, expected in ((4, 3), (5, 5)):
        regions = _partition([points], max_pockets=cap, min_voxels=20, pitch=1)
        assert len(regions) == expected
        assert min(map(len, regions)) >= 20
        assert sum(map(len, regions)) == len(points)
        for region in regions:
            # Flood-fill independently to check six-connectivity.
            distances = np.abs(region[:, None] - region[None, :]).sum(axis=2)
            seen = {0}
            pending = [0]
            while pending:
                for i in np.flatnonzero(distances[pending.pop()] == 1):
                    if i not in seen:
                        seen.add(i)
                        pending.append(i)
            assert len(seen) == len(region)


def test_too_many_disconnected_components_is_actionable(fixtures: Path) -> None:
    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    cfg = SpoliaConfig().select
    cfg.min_blocked_rays = 17
    cfg.max_pockets = 1
    with pytest.raises(NoSubpockets) as err:
        pipeline.build_subpockets(
            cfg,
            poses=[],
            receptor_pdbqt=fixtures / "receptor" / "pocket.pdb",
            center=tuple(box["center"].values()),
            size=tuple(box["size"].values()),
        )
    assert err.value.details == {"connected_components": 2, "max_pockets": 1}
    assert "--max-pockets" in err.value.hint


def test_nine_cavities_must_not_be_merged_or_truncated_at_eight() -> None:
    xyz = np.indices((7, 7, 7)).reshape(3, -1).T - 3
    shell = xyz[np.abs(xyz).max(axis=1) == 3]
    receptor = np.vstack(
        [
            shell + np.array([x, y, 0])
            for x, y in itertools.product((-13, 0, 13), repeat=2)
        ]
    )

    def build(limit: int, atoms: np.ndarray) -> Subpockets:
        return from_receptor(
            receptor_heavy=atoms,
            center=(0, 0, 0),
            size=(37, 37, 11),
            probe=0.4,
            erode=0,
            max_pockets=limit,
        )

    with pytest.raises(NoSubpockets) as err:
        build(8, receptor)
    assert "--max-pockets 9" in err.value.hint
    nine = build(9, receptor)
    assert nine.count == nine.params["connected_components"] == 9
    assert nine.params["voxels_labelled"] == 9 * 5**3
    assert nine.digest == build(9, receptor[::-1]).digest


@pytest.mark.parametrize("route", ["poses", "file"])
def test_alternate_labels_use_the_same_burial_threshold_without_partitioning(
    fixtures: Path, tmp_path: Path, route: str
) -> None:
    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    config = SpoliaConfig()
    config.select.set_size = 2
    config.select.subpockets = route
    if route == "file":
        spheres = tmp_path / "spheres.json"
        spheres.write_text("[[0, 0, 0], [5, 0, 0]]")
        config.select.subpockets_file = str(spheres)
    # At 17 rays there are two components. No receptor partition can fit.
    config.select.max_pockets = 1
    config.select.min_blocked_rays = 17
    outcome = pipeline.run(
        config,
        poses=[_pose(0, (0, 0, 0)), _pose(1, (5, 0, 0))],
        receptor_key="r",
        box_key="b",
        receptor_pdbqt=fixtures / "receptor" / "pocket.pdb",
        center=tuple(box["center"].values()),
        size=tuple(box["size"].values()),
    )
    assert outcome.subpockets.method == route
    assert outcome.scorer.pocket_voxels == 370


def test_cavity_cli_cache_tracks_rays_and_limit(
    workdir: Path, fixtures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spolia.cli import dock_cmd

    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    receptor = {
        "pdbqt": str(fixtures / "receptor" / "pocket.pdb"),
        "receptor_key": "r",
        "box_key": "b",
        "box": {k: list(box[k].values()) for k in ("center", "size")},
    }
    monkeypatch.setattr(dock_cmd, "_resolve_receptor", lambda ctx: receptor)

    def build(*args: str) -> dict:
        response = run("subpockets", "build", *args, "--json")
        assert response.exit_code == 0, response.stdout
        return response.json

    default = build()
    limited = build("--max-pockets", "3")
    relaxed = build("--min-blocked-rays", "17", "--max-pockets", "3")
    assert len({e["cache"]["key"] for e in (default, limited, relaxed)}) == 3
    assert default["result"]["count"] == 5
    assert "--set-size 3" in default["next"][0]["command"]
    assert limited["result"]["count"] == 3
    assert sum(r["voxels"] for r in relaxed["result"]["regions"]) == 370
    cached = build("--max-pockets", "3", "--min-blocked-rays", "17")
    assert cached["cache"]["hit"] is True
    assert cached["result"]["digest"] == relaxed["result"]["digest"]
    assert "--min-blocked-rays 17" in cached["next"][0]["command"]
    assert "--max-pockets 3" in cached["next"][0]["command"]


@pytest.mark.chem
def test_subpockets_next_command_reproduces_all_routes(
    workdir: Path, fixtures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Follow the actual advice outside the project, including after a cache hit."""
    from tests.test_select import _scoped_workdir

    project = workdir / "user's project"
    (project / "db").mkdir(parents=True)
    shutil.copyfile(fixtures / "cache" / "poses.sqlite", project / "db" / "spolia.sqlite")
    with monkeypatch.context() as patch:
        patch.chdir(project)
        _scoped_workdir(project, fixtures)

    config = workdir / "my settings.toml"
    config.write_text("[project]\nseed = 17\n[select]\nset_size = 2\n")
    spheres = workdir / "user's regions $1.json"

    def build(route: str) -> dict:
        res = run(
            "subpockets",
            "build",
            "--json",
            "--workdir",
            project.name,
            "--config",
            config.name,
            "--seed",
            "42",
            "--subpockets",
            route,
            "--voxel-spacing",
            "1.1",
            "--min-blocked-rays",
            "17",
            "--max-pockets",
            "6",
            *(["--subpockets-file", spheres.name] if route == "file" else []),
        )
        assert res.exit_code == 0, res.stdout
        return res.json

    for route in ("receptor", "poses", "file"):
        first = build(route)
        cached = build(route)
        assert first["status"] == "ok" and cached["status"] == "noop"
        assert cached["next"] == first["next"]
        cmd = shlex.split(first["next"][0]["command"])
        assert cmd[:5] == ["spolia", "select", "run", "--set-size", "2"]
        assert cmd[cmd.index("--workdir") + 1] == str(project)
        assert cmd[cmd.index("--config") + 1] == str(config)
        assert cmd[cmd.index("--subpockets") + 1] == route
        assert cmd[cmd.index("--voxel-spacing") + 1] == "1.1"
        assert cmd[cmd.index("--min-blocked-rays") + 1] == "17"
        assert ("--max-pockets" in cmd) == (route == "receptor")
        if route == "receptor":
            assert cmd[cmd.index("--max-pockets") + 1] == "6"
            spheres.write_text(
                json.dumps([region["centre"] for region in first["result"]["regions"]])
            )
        if route == "file":
            assert cmd[cmd.index("--subpockets-file") + 1] == str(spheres)
        selected = run(*cmd[1:])
        assert selected.exit_code == 0, selected.stdout
        assert selected.json["result"]["subpockets"]["method"] == route
        assert len(selected.json["result"]["best"]["fragments"]) == 2

    # The cached artifact holds the old path. The next command must name the
    # current file and respect a new set size even though neither changed the labels.
    spheres = spheres.rename(workdir / "moved regions.json")
    config.write_text("[select]\nset_size = 3\n")
    moved = build("file")
    assert moved["status"] == "noop"
    cmd = shlex.split(moved["next"][0]["command"])
    assert cmd[cmd.index("--subpockets-file") + 1] == str(spheres)
    assert cmd[cmd.index("--set-size") + 1] == "3"
    assert run(*cmd[1:], "--dry-run").exit_code == 0


@pytest.mark.parametrize(
    ("method", "version"),
    [("receptor", 2), ("receptor", 3), ("poses", 2), ("file", 2)],
)
def test_only_old_receptor_artifacts_are_invalidated(
    tmp_path: Path, method: str, version: int
) -> None:
    regions = Subpockets(method=method, params={}, centres=[(1, 2, 3)], radii=[3])
    data = regions.to_dict()
    data.pop("digest")
    data["digest"] = digest(f"subpockets.v{version}", data)
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data))
    assert Subpockets.read(path) == (None if method == "receptor" else regions)


def test_recorded_cavity_separates_occupied_regions_and_measures_coverage(
    fixtures: Path,
) -> None:
    config = SpoliaConfig()
    config.select.set_size = 3
    config.select.per_subpocket = 8
    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    with closing(db.connect(fixtures / "cache" / "poses.sqlite", read_only=True)) as con:
        rk, bk = con.execute("SELECT receptor_key, box_key FROM docks LIMIT 1").fetchone()
        outcome = pipeline.run(
            config,
            con=con,
            receptor_key=rk,
            box_key=bk,
            receptor_pdbqt=fixtures / "receptor" / "pocket.pdb",
            center=tuple(box["center"].values()),
            size=tuple(box["size"].values()),
        )
        poses = pipeline.load_poses(con, receptor_key=rk, box_key=bk)
    cavities = outcome.subpockets
    assert cavities.count == 5
    assert list(map(len, cavities.voxel_indices)) == [80, 55, 47, 28, 21]
    assert cavities.params["voxels_labelled"] == 231 == len(cavities.indices)
    assert all(
        np.linalg.norm(np.subtract(a, b)) >= 4.5
        for a, b in itertools.combinations(cavities.centres, 2)
    )
    assert outcome.search.optimality == "proven"
    assert outcome.search.best is not None
    assert cavities.occupied(outcome.shortlist) >= 3
    cavities.label_all(poses)
    c = config.select.constraints
    admitted = [
        p
        for p in poses
        if p.inter <= c.max_affinity and p.in_pocket >= c.min_in_pocket_frac
    ]
    assert max(cavities.labelled_counts(admitted).values()) < 0.8 * len(admitted)
    assert config.select.score.voxel_coverage_weight == 0
    assert outcome.scorer.pocket_voxels == cavities.params["voxels_cavity"] == 231
    assert all(
        s.voxel_coverage is not None and 0 < s.voxel_coverage <= 1
        for s in outcome.search.top
    )


def test_no_implicit_pose_fallback_and_unknown_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    poses = [_pose(0, (0, 0, 0)), _pose(1, (5, 0, 0))]
    monkeypatch.setattr(pipeline, "load_poses", lambda *a, **kw: poses)
    config = SpoliaConfig()
    config.select.set_size = 2

    def select() -> pipeline.SelectOutcome:
        return pipeline.run(
            config,
            con=None,
            receptor_key="r",
            box_key="b",
            receptor_pdbqt=None,
            center=(0, 0, 0),
            size=(16, 16, 16),
        )

    with pytest.raises(NoSubpockets):
        select()
    config.select.subpockets = "poses"
    outcome = select()
    assert "VOXEL_COVERAGE_UNAVAILABLE" in {w["code"] for w in outcome.warnings}
    assert (
        outcome.search.top[0].to_dict(outcome.shortlist)["terms"]["voxel_coverage"]
        is None
    )
    config.select.score.voxel_coverage_weight = 1.0
    with pytest.raises(NoSubpockets):
        select()


def test_coverage_counts_detected_regions_but_exclusivity_uses_occupancy() -> None:
    poses = [_pose(i, (5 * i, 0, 0), label=label) for i, label in enumerate([1, 1, 2])]
    scorer = SetScorer(
        poses,
        PairIndex(poses),
        score=ScoreConfig(),
        constraints=ConstraintConfig(),
        n_subpockets=5,
        occupied_subpockets=2,
        set_size=3,
    )
    assert scorer.pair_violation(0, 1) is None
    result = scorer.score_set((0, 1, 2))
    assert result.feasible
    assert result.subpocket_coverage == pytest.approx(2 / 3)


def test_voxel_union_intersects_the_cavity_before_counting() -> None:
    # The grid spans x=-2..2. Only -2, 0 and 2 belong to the cavity.
    grid = Grid.for_box((0, 0, 0), (5, 1, 1))
    poses = [_pose(0, (-1, 0, 0)), _pose(1, (0, 0, 0))]
    cavity = Subpockets(method="receptor", params={}, voxel_indices=[[0, 2], [4]])
    masks, size = pipeline._coverage_masks(grid, cavity, poses)
    scorer = SetScorer(
        poses,
        PairIndex(poses),
        score=ScoreConfig(),
        constraints=ConstraintConfig(min_centroid_dist=0),
        voxel_masks=masks,
        pocket_voxels=size,
    )
    unweighted = scorer.score_set((0, 1))
    assert unweighted.voxel_coverage == pytest.approx(2 / 3)
    scorer.score.voxel_coverage_weight = 3.0
    assert scorer.score_set((0, 1)).total == pytest.approx(unweighted.total + 2.0)


def test_only_soft_clashes_are_penalized() -> None:
    poses = [_pose(0, (0, 0, 0)), _pose(1, (2, 0, 0))]
    scorer = SetScorer(
        poses,
        PairIndex(poses),
        score=ScoreConfig(overlap_penalty=3),
        constraints=ConstraintConfig(max_clashes=1, min_centroid_dist=0),
    )
    hard = scorer.score_set((0, 1))
    assert hard.feasible and hard.clashes == 1 and hard.overlap_penalty == 0
    scorer.constraints.max_clashes = 0
    assert not scorer.score_set((0, 1)).feasible
    scorer.constraints.clash_mode = "soft"
    soft = scorer.score_set((0, 1))
    assert soft.feasible and soft.overlap_penalty == 3
    assert soft.total == pytest.approx(hard.total - 3)


@pytest.mark.parametrize("pitch", [0.5, 1.0, 1.7])
def test_voxel_screen_matches_exact_clashes_inside_and_outside(pitch: float) -> None:
    grid = Grid.for_box((0, 0, 0), (20, 20, 20), pitch=pitch)
    # The only clash between the first two poses lies well outside the grid.
    poses = [
        _pose(0, (-6, 0, 0), (20, 0, 0)),
        _pose(1, (6, 0, 0), (21, 0, 0)),
    ]
    rng = np.random.default_rng(17)
    for i in range(2, 25):
        poses.append(_pose(i, *rng.uniform(-9.99, 9.99, (5, 3))))
    pairs = PairIndex(poses, grid=grid, max_clashes=0)
    assert pairs.conflicts(0, 1)
    for i, a in enumerate(poses):
        for j, b in enumerate(poses[:i]):
            assert pairs.clashes(i, j) == clash_count(a.heavy_coords, b.heavy_coords, 3)


def test_bridge_ignores_endpoint_contacts_and_tries_alternative_pairs() -> None:
    a = _pose(0, (0, 0, 0))
    b = _pose(1, (4, 0, 0))
    endpoint = np.array([[0, 2.4, 0], [4, 2.4, 0]])
    wall = np.array([[2, 0, 0]])
    assert pipeline.bridgeable_pairs([a, b], endpoint) == {(0, 1)}
    assert pipeline.bridgeable_pairs([a, b], wall) == set()
    a = _pose(0, (0, 0, 0), (0, 4, 0))
    b = _pose(1, (4, 0, 0), (5, 4, 0))
    assert pipeline.bridgeable_pairs([a, b], wall) == {(0, 1)}
