"""Docking: geometry helpers, pose decoding, and the real pipeline.

The slow, Vina-dependent tests are marked ``vina`` and excluded from the
pull-request run; everything that can be checked without docking is not.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spolia.docking import worker as w

# --- pure helpers, no Vina needed -------------------------------------------


def test_atom_types_are_parsed_in_pdbqt_order() -> None:
    text = (
        "ROOT\n"
        "ATOM      1  C   UNL     1      -2.095  -0.704  -0.129  1.00  0.00    +0.001 A \n"
        "ATOM      2  N   UNL     1      -1.000   0.000   0.000  1.00  0.00    -0.300 NA\n"
        "ATOM      3  H   UNL     1      -0.500   0.500   0.500  1.00  0.00    +0.200 HD\n"
        "ENDROOT\nTORSDOF 2\n"
    )
    assert w.parse_atom_types(text) == ["A", "NA", "HD"]


def test_heavy_mask_excludes_polar_hydrogens() -> None:
    """Pose arrays include polar hydrogens, so the mask must be type-based."""
    mask = w.heavy_mask(["A", "NA", "HD", "C", "H", "HS"])
    assert mask.tolist() == [True, True, False, True, False, False]


def test_torsdof_is_read_from_the_record() -> None:
    assert w.torsdof("ROOT\nENDROOT\nTORSDOF 4\n") == 4
    assert w.torsdof("ROOT\nENDROOT\n") is None


def test_in_box_fraction() -> None:
    center, size = (0.0, 0.0, 0.0), (10.0, 10.0, 10.0)
    inside = np.array([[0.0, 0.0, 0.0], [4.0, 4.0, 4.0]])
    assert w.in_box_fraction(inside, center, size) == 1.0
    half = np.array([[0.0, 0.0, 0.0], [99.0, 0.0, 0.0]])
    assert w.in_box_fraction(half, center, size) == 0.5
    assert w.in_box_fraction(np.empty((0, 3)), center, size) == 0.0


def test_coords_round_trip_through_the_blob() -> None:
    xyz = np.arange(12, dtype=np.float32).reshape(4, 3)
    assert np.array_equal(w.decode_coords(xyz.tobytes(), 4), xyz)


def test_shard_partition_is_stable_disjoint_and_total() -> None:
    from spolia.cli.dock_cmd import _shard_filter

    keys = [f"key-{i}" for i in range(500)]
    shards = [set(_shard_filter(f"{i}/7", keys)) for i in range(7)]
    union: set[str] = set()
    for s in shards:
        assert not (union & s), "shards overlap"
        union |= s
    assert union == set(keys), "shards do not cover every key"
    # Stable across calls.
    assert set(_shard_filter("3/7", keys)) == shards[3]


def test_no_shard_returns_everything() -> None:
    from spolia.cli.dock_cmd import _shard_filter

    keys = ["a", "b"]
    assert _shard_filter(None, keys) == keys


# --- real docking -----------------------------------------------------------

pytest_vina = pytest.mark.vina


@pytest.fixture
def docked(workdir: Path, fixtures: Path) -> dict:
    """Run the whole pipeline once on the fixtures."""
    from tests.cli_harness import run

    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    run("library", "import", "--input", str(fixtures / "library" / "five.smi"), "--json")
    run("library", "prepare", "--json")
    run(
        "receptor",
        "prepare",
        "--pdb",
        str(fixtures / "receptor" / "pocket.pdb"),
        "--center-x",
        str(box["center"]["x"]),
        "--center-y",
        str(box["center"]["y"]),
        "--center-z",
        str(box["center"]["z"]),
        "--size-x",
        str(box["size"]["x"]),
        "--size-y",
        str(box["size"]["y"]),
        "--size-z",
        str(box["size"]["z"]),
        "--json",
    )
    res = run("dock", "run", "--exhaustiveness", "8", "--json")
    assert res.exit_code == 0, res.stdout
    return res.json


@pytest.mark.vina
def test_dock_run_produces_poses(docked: dict) -> None:
    result = docked["result"]
    assert docked["counts"]["done"] == 3
    assert docked["counts"]["failed"] == 0
    assert result["poses"] > 0
    assert result["score_summary"]["n"] == 3
    # Every top row carries ligand efficiency, not just the raw affinity.
    for row in result["top"]:
        assert row["ligand_efficiency"] is not None
    # And the envelope says plainly what the number is not.
    assert "noise" in result["score_note"]


@pytest.mark.vina
def test_dock_is_idempotent(workdir: Path, docked: dict) -> None:
    from tests.cli_harness import run

    again = run("dock", "run", "--exhaustiveness", "8", "--json")
    assert again.json["status"] == "noop"
    assert again.json["cache"]["hit"] is True
    assert again.json["counts"]["done"] == 0
    assert again.json["counts"]["cached"] == 3
    assert again.json["result"]["score_note"] == docked["result"]["score_note"]


@pytest.mark.vina
def test_dock_resumes_after_losing_rows(workdir: Path, docked: dict) -> None:
    import sqlite3

    from tests.cli_harness import run

    con = sqlite3.connect(workdir / "db" / "spolia.sqlite")
    key = con.execute("SELECT dock_key FROM docks LIMIT 1").fetchone()[0]
    con.execute("DELETE FROM docks WHERE dock_key=?", (key,))
    con.commit()
    con.close()

    res = run("dock", "run", "--exhaustiveness", "8", "--json")
    assert res.json["counts"]["done"] == 1
    assert res.json["counts"]["cached"] == 2


@pytest.mark.vina
def test_changing_exhaustiveness_invalidates_the_cache(
    workdir: Path, docked: dict
) -> None:
    from tests.cli_harness import run

    res = run("dock", "run", "--exhaustiveness", "16", "--dry-run", "--json")
    plan = res.json["result"]["plan"][0]
    assert plan["items"] == 3, "a sampling change must not reuse poses"
    assert plan["cached"] == 0


@pytest.mark.vina
def test_docking_is_reproducible_with_the_same_seed(workdir: Path, docked: dict) -> None:
    """cpu=1 plus a content-derived seed means identical scores."""
    import sqlite3

    from tests.cli_harness import run

    def scores() -> list[tuple[str, float, int]]:
        con = sqlite3.connect(workdir / "db" / "spolia.sqlite")
        try:
            return [
                (r[0], r[1], r[2])
                for r in con.execute(
                    "SELECT dock_key, best_inter, seed FROM docks ORDER BY dock_key"
                )
            ]
        finally:
            con.close()

    before = scores()
    run("dock", "run", "--exhaustiveness", "8", "--force", "--json")
    assert scores() == before


@pytest.mark.vina
def test_dock_status_is_readable_after_a_run(workdir: Path, docked: dict) -> None:
    from tests.cli_harness import run

    res = run("dock", "status", "--json")
    latest = res.json["result"]["latest"]
    assert latest["status"] in {"ok", "partial"}
    assert latest["progress"]["attempted"] == latest["total"]


@pytest.mark.vina
def test_dock_ls_reports_ligand_efficiency(workdir: Path, docked: dict) -> None:
    from tests.cli_harness import run

    # The fixture uses exhaustiveness 8, which differs from the default.
    assert run("dock", "ls", "--json").json["result"]["total"] == 0
    (workdir / "spolia.toml").write_text("[dock]\nexhaustiveness = 8\n")
    rows = run("dock", "ls", "--json").json["result"]["docks"]
    assert len(rows) == docked["result"]["docked"]
    assert rows[0]["best_inter"] <= rows[-1]["best_inter"]
    assert rows[0]["ligand_efficiency"] is not None


@pytest.mark.vina
def test_poses_include_polar_hydrogens_but_heavy_count_does_not(
    workdir: Path, docked: dict
) -> None:
    """The finding that makes type-based masking necessary."""
    from spolia.core import db

    con = db.reader(workdir / "db" / "spolia.sqlite")
    assert con is not None
    try:
        row = con.execute("SELECT * FROM poses LIMIT 1").fetchone()
    finally:
        con.close()
    n_atoms, heavy, types_csv = row["n_atoms"], row["heavy_atoms"], row["atom_types"]
    blob = db.coordinate_bytes(row)
    assert heavy <= n_atoms
    assert len(types_csv.split(",")) == n_atoms
    assert w.decode_coords(blob, n_atoms).shape == (n_atoms, 3)


@pytest.mark.vina
def test_consensus_rescores_every_mode_with_shared_maps(
    workdir: Path, docked: dict
) -> None:
    from tests.cli_harness import run

    from spolia.core import db

    args = ("dock", "run", "--exhaustiveness", "8", "--score-fn", "consensus", "--json")
    result = run(*args)
    assert result.exit_code == 0, result.stdout
    assert result.json["counts"]["done"] == 3
    assert result.json["result"]["maps"]["files"] > docked["result"]["maps"]["files"]
    assert len(result.json["result"]["top"]) == 3
    for row in result.json["result"]["top"]:
        assert row["ligand_efficiency"] is None
        assert row["best_vina_ligand_efficiency"] == round(
            -row["best_inter"] / row["heavy_atoms"], 4
        )
        assert row["best_vinardo_ligand_efficiency"] == round(
            -row["best_vinardo"] / row["heavy_atoms"], 4
        )
    con = db.reader(workdir / "db" / "spolia.sqlite")
    assert con is not None
    try:
        rows = con.execute(
            "SELECT d.best_vinardo, d.n_modes, COUNT(p.vinardo) AS scored, "
            "MIN(p.vinardo) AS best FROM docks d JOIN poses p USING(dock_key) "
            "WHERE d.run_id=? GROUP BY d.dock_key",
            (result.json["run_id"],),
        ).fetchall()
    finally:
        con.close()
    assert len(rows) == 3
    assert any(r["n_modes"] > 1 for r in rows)
    assert all(
        r["scored"] == r["n_modes"] and r["best"] == r["best_vinardo"] for r in rows
    )
    assert run(*args).json["status"] == "noop"


@pytest.mark.vina
def test_dock_without_a_receptor_is_a_precondition_error(
    workdir: Path, fixtures: Path
) -> None:
    from tests.cli_harness import run

    run("library", "import", "--input", str(fixtures / "library" / "five.smi"), "--json")
    run("library", "prepare", "--json")
    res = run("dock", "run", "--json")
    assert res.json["error"]["code"] == "RECEPTOR_NOT_PREPARED"
    assert "spolia receptor prepare" in res.json["error"]["hint"]


def test_vinardo_scores_the_pose_vina_found_not_the_input_conformer() -> None:
    """The input PDBQT holds the start conformer, which the search has left.

    Rescoring that instead of the best pose reported a score for a position
    nothing was ever docked at -- and returned nothing when the start position
    happened to lie outside the box."""
    import numpy as np

    from spolia.docking.worker import Docker, WorkerConfig

    text = (
        "REMARK  SMILES CCO\n"
        "ROOT\n"
        "ATOM      1  C   LIG A   1       0.000   0.000   0.000  0.00  0.00"
        "    +0.000 C \n"
        "ATOM      2  O   LIG A   1       1.500   0.000   0.000  0.00  0.00"
        "    -0.400 OA\n"
        "ENDROOT\n"
        "TORSDOF 0\n"
    )
    pose = np.array([[10.0, 11.0, 12.0], [13.0, 14.0, 15.0]], dtype=np.float32)

    seen: list[str] = []

    class StubVinardo:
        def set_ligand_from_string(self, pdbqt: str) -> None:
            seen.append(pdbqt)

        def score(self) -> list[float]:
            return [-7.0, -6.25]

    docker = object.__new__(Docker)
    docker.cfg = WorkerConfig(maps_prefix="unused")
    docker._vinardo = StubVinardo()

    poses = [{"coords": pose.tobytes(), "n_atoms": 2}]
    docker._rescore_vinardo(poses, text)

    assert poses[0]["vinardo"] == pytest.approx(-6.25)
    assert len(seen) == 1
    scored = [
        (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        for line in seen[0].splitlines()
        if line.startswith("ATOM")
    ]
    assert scored == [(10.0, 11.0, 12.0), (13.0, 14.0, 15.0)], (
        "the scored coordinates must be the pose's, not the input conformer's"
    )


def test_a_partial_map_set_is_not_reused(tmp_path: Path) -> None:
    """A process killed mid-write, or a second shard generating into the same
    directory, leaves ``.map`` files behind. Treating any one of them as a
    finished grid docks everything afterwards against a grid with holes."""
    from spolia.docking import maps

    prefix = tmp_path / "maps" / "receptor"
    prefix.parent.mkdir(parents=True)
    for name in ("C", "OA", "N"):
        (prefix.parent / f"receptor.{name}.map").write_text("partial\n")

    assert maps.existing(prefix) is None, "no completion marker: not reusable"

    published = maps._publish(prefix)
    assert published is not None
    assert published.files == 3
    assert maps.existing(prefix) is not None

    # A file going missing after publication invalidates the set again.
    (prefix.parent / "receptor.N.map").unlink()
    assert maps.existing(prefix) is None


def test_a_different_box_is_not_served_by_the_receptor_prepared_for_another(
    workdir: Path, fixtures: Path
) -> None:
    """An explicitly configured box is a requirement, not a preference.

    Falling back to whatever receptor exists answered a question about box A
    while the caller asked about box B, and reported success."""
    import json as js

    from tests.cli_harness import run

    from spolia.core.exitcodes import Exit

    box = js.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    assert (
        run(
            "receptor",
            "prepare",
            "--pdb",
            str(fixtures / "receptor" / "pocket.pdb"),
            "--center-x",
            str(box["center"]["x"]),
            "--center-y",
            str(box["center"]["y"]),
            "--center-z",
            str(box["center"]["z"]),
            "--size-x",
            str(box["size"]["x"]),
            "--size-y",
            str(box["size"]["y"]),
            "--size-z",
            str(box["size"]["z"]),
            "--json",
        ).exit_code
        == 0
    )

    # A different box, nothing prepared for it.
    config = workdir / "otherbox.json"
    config.write_text(
        js.dumps(
            {
                "schema_version": "1",
                "receptor": {
                    "box": {
                        "center_x": box["center"]["x"] + 8.0,
                        "center_y": box["center"]["y"],
                        "center_z": box["center"]["z"],
                        "size_x": box["size"]["x"],
                        "size_y": box["size"]["y"],
                        "size_z": box["size"]["z"],
                    }
                },
            }
        )
    )
    res = run("dock", "run", "--config", str(config), "--json")
    assert res.exit_code == int(Exit.PRECONDITION), res.stdout
    err = res.json["error"]
    assert err["code"] == "RECEPTOR_NOT_PREPARED"
    assert "receptor prepare" in err["hint"]
    assert err["details"]["wanted_box"]["center"][0] == box["center"]["x"] + 8.0


def test_a_forced_rebuild_never_publishes_a_half_written_set(tmp_path: Path) -> None:
    """Writing over the live set and republishing afterwards left the old
    completion marker standing over half-written maps, so an interrupted
    --force rebuild handed the next run a set containing a zero-byte grid."""
    from spolia.docking import maps

    prefix = tmp_path / "maps" / "receptor"
    prefix.parent.mkdir(parents=True)
    for name in ("C", "OA"):
        (prefix.parent / f"receptor.{name}.map").write_text("complete\n")
    assert maps._publish(prefix) is not None

    # A rebuild that dies after truncating one file: the marker must be gone,
    # so the partial set cannot be mistaken for the previous complete one.
    marker = maps._marker(prefix)
    assert marker.is_file()
    marker.unlink()
    (prefix.parent / "receptor.C.map").write_text("")
    assert maps.existing(prefix) is None

    # And a staging directory left behind by a dead rebuild is not a map set.
    staging = prefix.parent / ".staging-999"
    staging.mkdir()
    (staging / "receptor.N.map").write_text("partial\n")
    assert maps.existing(prefix) is None


def _publish_worker(prefix_str: str, barrier_dir: str, result_path: str) -> None:
    """Child process: stage a map set and publish it, racing a sibling."""
    import json as js
    import os
    import time
    from pathlib import Path as P

    from spolia.docking import maps

    prefix = P(prefix_str)
    staging = prefix.parent / f".staging-{os.getpid()}"
    staging.mkdir(parents=True, exist_ok=True)
    for name in ("C", "OA"):
        (staging / f"{prefix.name}.{name}.map").write_text(f"grid {os.getpid()}\n")

    # Both children reach this point before either publishes.
    ready = P(barrier_dir) / f"{os.getpid()}.ready"
    ready.write_text("")
    deadline = time.monotonic() + 10
    while len(list(P(barrier_dir).glob("*.ready"))) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)

    outcome: dict[str, object] = {}
    try:
        with maps._publication_lock(prefix):
            maps._marker(prefix).unlink(missing_ok=True)
            for src in sorted(staging.glob(f"{prefix.name}.*.map")):
                src.replace(prefix.parent / src.name)
            published = maps._publish(prefix)
        outcome = {"published": published is not None}
    except Exception as exc:  # pragma: no cover - the bug being tested
        outcome = {"error": f"{type(exc).__name__}: {exc}"}
    P(result_path).write_text(js.dumps(outcome))


def test_two_processes_publishing_one_map_set_both_succeed(tmp_path: Path) -> None:
    """One publisher retracted the marker between the other publishing it and
    reading it back, so a process whose own write had succeeded reported
    ExternalToolFailed. The whole sequence is serialized per prefix."""
    import json as js
    import multiprocessing as mp

    prefix = tmp_path / "maps" / "receptor"
    prefix.parent.mkdir(parents=True)
    barrier = tmp_path / "barrier"
    barrier.mkdir()

    results = [tmp_path / "a.json", tmp_path / "b.json"]
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_publish_worker, args=(str(prefix), str(barrier), str(path)))
        for path in results
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(60)
        assert proc.exitcode == 0, f"worker died: {proc.exitcode}"

    for path in results:
        outcome = js.loads(path.read_text())
        assert outcome == {"published": True}, outcome

    from spolia.docking import maps

    final = maps.existing(prefix)
    assert final is not None and final.files == 2


def _task(key: str, path: str = "unused") -> w.DockTask:
    return w.DockTask(key, "ligand-" + key, key, path, "42")


def _scripted_worker(cfg, channel) -> None:
    """Exercise real process death and delayed messages without needing Vina."""
    import time

    with channel:
        channel.send(("ready", 0, None))
        while True:
            try:
                attempt, task = channel.recv()
            except EOFError:
                return
            if task.dock_key.startswith("die") and attempt == 0:
                return
            if task.dock_key.startswith("slow") and attempt == 0:
                time.sleep(20)
            fail = task.dock_key == "fail" or (task.dock_key == "retry" and not attempt)
            result = w.DockResult(
                task.fragment_id,
                task.dock_key,
                "fail_dock" if fail else "ok",
                wall_s=0.1,
                seed=task.seed,
            )
            if attempt:
                # Even a matching dock_key cannot complete a different attempt.
                stale = w.DockResult(task.fragment_id, task.dock_key, "stale", 0, 0)
                channel.send(("result", attempt - 1, stale))
            channel.send(("result", attempt, result))


def _never_ready(cfg, channel) -> None:
    # A worker stuck in initialization never announces readiness.
    with channel:
        channel.poll(20)


def test_ready_signal_only_activates_its_own_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spolia.docking import pool

    ctx = pool.mp.get_context("spawn")
    process = ctx.Process
    workers = iter((_never_ready, _scripted_worker))

    def spawn(**kw):
        kw["target"] = next(workers)
        return process(**kw)

    monkeypatch.setattr(ctx, "Process", spawn)
    tasks = [_task("first"), _task("second")]
    results = list(pool.run_pool(tasks, w.WorkerConfig("unused"), jobs=2))
    assert [(r.dock_key, r.status) for r in results] == [
        ("first", "ok"),
        ("second", "ok"),
    ]


def test_pool_counts_only_terminal_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    from spolia.docking import pool

    monkeypatch.setattr(pool, "worker_main", _scripted_worker)
    tasks = [_task(k) for k in ("die1", "die2", "retry", "slow", "ok", "fail")]
    progress = []
    results = list(
        pool.run_pool(
            tasks,
            w.WorkerConfig("unused"),
            jobs=2,
            retries=1,
            timeout_per_dock=0.5,
            on_progress=lambda *counts: progress.append(counts),
        )
    )
    assert len(progress) == len(results) == len(tasks)
    assert progress[-1] == (5, 1, 6)
    assert {r.dock_key: r.status for r in results} == {
        t.dock_key: ("fail_dock" if t.dock_key == "fail" else "ok") for t in tasks
    }
    assert all(r.seed == _task(r.dock_key).seed for r in results)


def test_timeout_respawn_budget_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    from spolia.core.errors import ExternalToolFailed
    from spolia.docking import pool

    monkeypatch.setattr(pool, "worker_main", _scripted_worker)
    monkeypatch.setattr(pool, "MAX_RESPAWNS_PER_WORKER", 1)
    tasks = [_task("slow1"), _task("slow2"), _task("slow3")]
    results = pool.run_pool(
        tasks, w.WorkerConfig("unused"), jobs=1, timeout_per_dock=0.05
    )
    assert next(results).status == "fail_timeout"
    assert next(results).status == "fail_timeout"
    with pytest.raises(ExternalToolFailed) as err:
        next(results)
    assert err.value.details["respawns"] == 1


@pytest.mark.parametrize("interrupted", ["retry", "die"])
def test_dock_deadline_stops_retryable_attempts_and_resumes_from_checkpoint(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, interrupted: str
) -> None:
    from spolia.cli import dock_cmd
    from spolia.cli.common import Ctx
    from spolia.core import db
    from spolia.core.errors import CommandTimeout
    from spolia.core.exitcodes import Exit
    from spolia.docking import maps, plan, pool

    ctx = Ctx(command="dock run", timeout=1.0)
    ctx.config.project.jobs = 1
    ctx.config.dock.store_poses = "none"
    ctx.config.dock.retries = 1
    tasks = tuple(
        plan.PlannedDock(k, k, k, workdir / k, True)
        for k in ("prior", interrupted, "tail")
    )
    full_plan = plan.DockPlan("default", tasks, (), len(tasks), {}, {})
    receptor = dict(receptor_key="rk", box_key="bk", pdbqt="fake")
    monkeypatch.setattr(dock_cmd, "_resolve_receptor", lambda ctx: receptor)
    monkeypatch.setattr(plan, "plan_docks", lambda *a, **kw: full_plan)
    monkeypatch.setattr(maps, "build", lambda **kw: maps.MapSet(str(kw["prefix"]), 2, 30))
    monkeypatch.setattr(pool, "worker_main", _scripted_worker)
    send = pool.Connection.send
    dispatched = []

    def dispatch(channel, message):
        attempt, task = message
        dispatched.append((task.dock_key, attempt))
        send(channel, message)
        if task.dock_key == interrupted:
            # Expire during the first failed attempt, without a timing race.
            ctx.deadline = 0.0

    monkeypatch.setattr(pool.Connection, "send", dispatch)
    with pytest.raises(CommandTimeout) as exc:
        dock_cmd.run_body(ctx)
    assert exc.value.exit_code == Exit.TIMEOUT
    assert (exc.value.details["done"], exc.value.details["total"]) == (1, 3)
    assert dispatched == [("prior", 0), (interrupted, 0)]
    con = db.reader(ctx.workdir.db)
    assert con is not None
    try:
        row = db.get_run(con, ctx.run_id)
        assert row is not None
        assert (row["status"], row["done"], row["failed"]) == ("partial", 1, 0)
        assert db.existing_dock_keys(con, receptor_key="rk", box_key="bk") == {
            "prior": "ok"
        }
    finally:
        con.close()

    dispatched.clear()
    resumed = dock_cmd.run_body(Ctx(command="dock run", config=ctx.config))
    assert resumed.exit_code == Exit.OK
    assert resumed.result is not None
    assert (resumed.result["docked"], resumed.result["newly_docked"]) == (3, 2)
    assert dispatched == [(interrupted, 0), ("tail", 0), (interrupted, 1)]


def test_worker_checks_both_map_sets_and_fails_incomplete_consensus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from types import SimpleNamespace

    maps_loaded = []
    seeds = []
    scores = iter([-4.0, -5.0, -4.0, np.nan])

    class Engine:
        def __init__(self, sf_name, cpu, seed, verbosity):
            assert cpu == 1
            self.sf_name = sf_name
            self.seed = seed

        def load_maps(self, prefix):
            maps_loaded.append((self.sf_name, prefix))

        def set_ligand_from_string(self, text):
            self.text = text

        def dock(self, **kwargs):
            seeds.append(self.seed)

        def energies(self, **kwargs):
            # Mode 0 wins by total, mode 1 by both intermolecular terms.
            return np.array([[-4.1, -4.2], [-3.8, -4.8]])

        def poses(self, **kwargs):
            return np.array([[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]])

        def score(self):
            assert self.sf_name == "vinardo"
            return [0, next(scores)]

    monkeypatch.setitem(sys.modules, "vina", SimpleNamespace(Vina=Engine))
    ligand = tmp_path / "ligand.pdbqt"
    ligand.write_text(
        "ATOM      1  C   LIG A   1       0.000   0.000   0.000  0.00  0.00    +0.000 C \n"
    )
    docker = w.Docker(w.WorkerConfig("primary", vinardo_maps_prefix="secondary"))
    assert maps_loaded == [("vina", "primary"), ("vinardo", "secondary")]
    task = _task("a", str(ligand))
    result = docker.dock(task)
    assert [p["vinardo"] for p in result.poses] == [-4.0, -5.0]
    assert result.best_inter == -4.2
    assert result.best_vinardo == -5.0
    incomplete = docker.dock(task)
    assert incomplete.status == "fail_dock" and not incomplete.poses
    assert incomplete.error is not None
    assert "Vinardo rescoring failed for mode 1" in incomplete.error
    assert maps_loaded[2:] == [("vina", "primary")] * 2
    assert seeds == [task.seed] * 2


def test_estimate_only_adds_per_ligand_load_to_the_benchmark(tmp_path: Path) -> None:
    from functools import partial

    from spolia.cli.dock_cmd import _estimate
    from spolia.config.models import DockConfig
    from spolia.core import db

    path = tmp_path / "est.sqlite"
    cfg = DockConfig(exhaustiveness=8)
    estimate = partial(
        _estimate, con_path=path, n=10, jobs=2, cfg=cfg, map_sets=2, missing_maps=1
    )
    assert estimate() == (21.0, "prior")  # 2.9 + 2*0.6 + 5*(2.78+0.6)
    assert not path.exists()
    with db.writer(path) as con:
        db.upsert_dock(con, db.DockRow("dk", "fid", "lk", "rk", "bk", "ok", wall_s=4))
    assert estimate() == (24.1, "history")


@pytest.mark.parametrize(("failures", "exit_code"), [(0, 0), (1, 0), (2, 10)])
def test_dock_run_scopes_results_and_applies_failure_limits(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, failures: int, exit_code: int
) -> None:
    from types import SimpleNamespace

    from spolia.cli import dock_cmd
    from spolia.cli.common import Ctx
    from spolia.core import db
    from spolia.docking import maps, plan, pool

    ctx = Ctx(command="dock run")
    ctx.config.dock.max_fragments = 2
    ctx.config.dock.max_failure_rate = 1.0
    ctx.config.dock.max_failures = 1
    ctx.config.dock.retries = 2
    ctx.config.dock.score_fn = "consensus"
    ctx.config.dock.checkpoint_every = 1
    tasks = tuple(plan.PlannedDock(k, k, k, workdir / k, True) for k in "abc")
    full_plan = plan.DockPlan("default", tasks, (), len(tasks), {}, {})
    receptor = dict(receptor_key="rk", box_key="bk", pdbqt="fake")
    monkeypatch.setattr(dock_cmd, "_resolve_receptor", lambda ctx: receptor)
    monkeypatch.setattr(plan, "plan_docks", lambda *a, **kw: full_plan)
    logs = []
    monkeypatch.setattr(ctx, "log", lambda message, **kw: logs.append(message))
    ticks = iter([0, 1, 2])
    monkeypatch.setattr(dock_cmd, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    built = []

    def build_maps(**kw):
        built.append(kw["scoring"])
        return maps.MapSet(str(kw["prefix"]), 2, 30)

    def run_pool(tasks, cfg, **kw):
        assert kw["retries"] == 2
        assert cfg.maps_prefix != cfg.vinardo_maps_prefix
        assert cfg.vinardo_maps_prefix is not None
        for i, task in enumerate(tasks):
            if i < failures:
                yield w.DockResult(task.fragment_id, task.dock_key, "fail_dock", 1, 2)
            else:
                yield w.DockResult(
                    task.fragment_id,
                    task.dock_key,
                    "ok",
                    1,
                    2,
                    n_modes=1,
                    best_inter=-5,
                    best_vinardo=-5.5,
                    poses=[pose],
                )

    monkeypatch.setattr(maps, "build", build_maps)
    monkeypatch.setattr(pool, "run_pool", run_pool)
    pose = dict(
        mode_index=0,
        inter=-5,
        total=-5,
        vinardo=-5.5,
        n_atoms=1,
        heavy_atoms=1,
        centroid=(0.0, 0.0, 0.0),
        radius_max=0,
        coords=bytes(12),
        atom_types="C",
    )
    with db.writer(ctx.workdir.db) as con:
        db.upsert_dock(con, db.DockRow("c", "c", "c", "rk", "bk", "ok", best_inter=-10))
        db.insert_poses(con, "c", [pose])
    env = dock_cmd.run_body(ctx)
    assert env.exit_code == exit_code
    assert env.result is not None
    assert built == ["vina", "vinardo"]
    assert env.result["maps"] == {"files": 4, "bytes_per_worker": 60}
    assert env.result["poses"] == len(env.result["top"]) == 2 - failures
    assert all(row["fragment_id"] != "c" for row in env.result["top"])
    assert (env.result["score_summary"] or {}).get("n", 0) == 2 - failures
    assert "1.0/s" in logs[-1] and "1.0/s" in logs[-2]
    if not failures:
        monkeypatch.setattr(db, "writer", lambda *a: pytest.fail("NOOP opened writer"))
        cached = dock_cmd.run_body(ctx)
        assert cached.status == "noop"
        assert cached.result is not None
        assert cached.result["score_summary"]["n"] == cached.result["poses"] == 2
