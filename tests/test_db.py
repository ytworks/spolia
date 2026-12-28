"""The durable store: resumability, NULL ordering, read-while-writing."""

from __future__ import annotations

from pathlib import Path

import pytest

from spolia.core import db


def _row(i: int, inter: float | None) -> db.DockRow:
    return db.DockRow(
        dock_key=f"dk{i}",
        fragment_id=f"FRAG{i}",
        ligand_key=f"lk{i}",
        receptor_key="rk",
        box_key="bk",
        status="ok" if inter is not None else "fail_dock",
        best_inter=inter,
        n_modes=2 if inter is not None else 0,
        heavy_atoms=9,
        error=None if inter is not None else "boom",
    )


def _seed(path: Path) -> None:
    with db.writer(path) as con:
        for i, inter in enumerate([-6.4, -5.1, None, -7.2]):
            db.upsert_dock(con, _row(i, inter))
            if inter is not None:
                db.insert_poses(
                    con,
                    f"dk{i}",
                    [
                        {
                            "mode_index": m,
                            "inter": inter + m * 0.3,
                            "total": inter + 0.5,
                            "n_atoms": 10,
                            "heavy_atoms": 9,
                            "centroid": (1.0, 2.0, 3.0),
                            "radius_max": 4.0,
                            "coords": b"\x00" * 120,
                            "atom_types": "C,C,N",
                        }
                        for m in range(2)
                    ],
                )


def test_counts_and_summary(tmp_path: Path) -> None:
    path = tmp_path / "spolia.sqlite"
    _seed(path)
    with db.writer(path) as con:
        assert db.count_docks(con, receptor_key="rk", box_key="bk") == 4
        assert db.count_docks(con, receptor_key="rk", box_key="bk", status="ok") == 3
        assert db.count_poses(con, receptor_key="rk", box_key="bk") == 6
        summary = db.score_summary(con, receptor_key="rk", box_key="bk")
    assert summary is not None
    assert summary["min"] == -7.2
    assert summary["n"] == 3


def test_failed_docks_do_not_head_a_best_first_listing(tmp_path: Path) -> None:
    """A NULL score must sort last, not first."""
    path = tmp_path / "spolia.sqlite"
    _seed(path)
    with db.writer(path) as con:
        rows = db.list_docks(con, receptor_key="rk", box_key="bk", limit=10)
    assert rows[0]["best_inter"] == -7.2
    assert rows[-1]["best_inter"] is None


def test_existing_dock_keys_drives_resume(tmp_path: Path) -> None:
    path = tmp_path / "spolia.sqlite"
    _seed(path)
    with db.writer(path) as con:
        have = db.existing_dock_keys(con, receptor_key="rk", box_key="bk")
    assert have["dk0"] == "ok"
    assert have["dk2"] == "fail_dock"


def test_a_different_receptor_or_box_is_a_separate_cache(tmp_path: Path) -> None:
    path = tmp_path / "spolia.sqlite"
    _seed(path)
    with db.writer(path) as con:
        assert db.existing_dock_keys(con, receptor_key="rk", box_key="OTHER") == {}
        assert db.count_docks(con, receptor_key="OTHER", box_key="bk") == 0


def test_upsert_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "spolia.sqlite"
    with db.writer(path) as con:
        db.upsert_dock(con, _row(0, -6.4))
        db.upsert_dock(con, _row(0, -6.9))
        assert db.count_docks(con, receptor_key="rk", box_key="bk") == 1
        row = db.list_docks(con, receptor_key="rk", box_key="bk", limit=1)[0]
    assert row["best_inter"] == -6.9


def test_poses_are_replaced_not_duplicated(tmp_path: Path) -> None:
    path = tmp_path / "spolia.sqlite"
    _seed(path)
    with db.writer(path) as con:
        db.delete_poses(con, "dk0")
        assert db.count_poses(con, receptor_key="rk", box_key="bk") == 4


def test_runs_track_progress(tmp_path: Path) -> None:
    path = tmp_path / "spolia.sqlite"
    with db.writer(path) as con:
        db.start_run(
            con, run_id="R1", command="dock run", total=10, jobs=4, host="h", pid=7
        )
        db.heartbeat(con, run_id="R1", done=3, cached=1, failed=1)
        row = db.get_run(con, "R1")
        assert row is not None
        assert (row["done"], row["cached"], row["failed"]) == (3, 1, 1)
        assert row["status"] == "running"
        db.finish_run(con, run_id="R1", status="partial")
        assert db.latest_run(con, "dock run")["status"] == "partial"


def test_a_reader_can_open_the_store_while_a_writer_holds_it(tmp_path: Path) -> None:
    """WAL mode is what lets `dock status` work mid-run."""
    path = tmp_path / "spolia.sqlite"
    _seed(path)
    with db.writer(path) as writer_con:
        db.upsert_dock(writer_con, _row(9, -1.0))
        reader = db.connect(path, read_only=True)
        try:
            assert db.count_docks(reader, receptor_key="rk", box_key="bk") >= 4
        finally:
            reader.close()


def test_a_newer_schema_is_refused_rather_than_corrupted(tmp_path: Path) -> None:
    from spolia.core.errors import WorkdirVersionMismatch

    path = tmp_path / "spolia.sqlite"
    with db.writer(path) as con:
        con.execute(
            "UPDATE meta SET value=? WHERE key='schema_version'",
            (str(db.SCHEMA_VERSION + 1),),
        )
    with pytest.raises(WorkdirVersionMismatch):
        db.connect(path)


def test_pose_counts_distinguish_what_a_cached_dock_can_answer(tmp_path: Path) -> None:
    """``status='ok'`` does not say how much was stored.

    A dock stored under ``--store-poses none`` has no poses and one stored
    under ``best`` has one, so a later run asking for ``all`` must be able to
    tell that the cached row does not answer its question."""
    from spolia.core import db

    path = tmp_path / "spolia.sqlite"
    with db.writer(path) as con:
        # connect() creates the schema.
        for key, n_poses in (("none", 0), ("best", 1), ("all", 4)):
            with db.ligand_commit(con):
                db.upsert_dock(
                    con,
                    db.DockRow(
                        dock_key=f"k-{key}",
                        fragment_id=f"F{key}",
                        ligand_key=f"l-{key}",
                        receptor_key="r",
                        box_key="b",
                        status="ok",
                        n_modes=n_poses,
                    ),
                )
                db.insert_poses(
                    con,
                    f"k-{key}",
                    [
                        {
                            "mode_index": i,
                            "inter": -5.0,
                            "total": -5.0,
                            "n_atoms": 1,
                            "heavy_atoms": 1,
                            "centroid": (0.0, 0.0, 0.0),
                            "radius_max": 0.0,
                            "in_pocket": 1.0,
                            "coords": b"\x00" * 12,
                            "atom_types": "C",
                        }
                        for i in range(n_poses)
                    ],
                )
        counts = db.dock_pose_counts(con, receptor_key="r", box_key="b")

    assert (counts["k-none"].poses, counts["k-none"].n_modes) == (0, 0)
    assert (counts["k-best"].poses, counts["k-best"].n_modes) == (1, 1)
    assert (counts["k-all"].poses, counts["k-all"].n_modes) == (4, 4)

    # What each stored row can answer.
    assert counts["k-none"].satisfies("none")
    assert not counts["k-none"].satisfies("best")
    assert counts["k-best"].satisfies("best")
    assert counts["k-all"].satisfies("all")

    # The comparison is against the dock's own mode count, not a fixed
    # number: a dock that produced one mode and stored it satisfies "all",
    # while one that produced three and stored two does not.
    assert db.DockState(status="ok", poses=1, n_modes=1).satisfies("all")
    assert not db.DockState(status="ok", poses=2, n_modes=3).satisfies("all")
    assert not db.DockState(status="fail_dock", poses=0, n_modes=0).satisfies("none")


def test_a_large_dock_scope_does_not_bind_one_variable_per_key(tmp_path: Path) -> None:
    """SQLite's variable limit is commonly 999 and at best 32766, so a
    restriction whose variable count grows with the library size fails on a
    large library: 32,766 fragments raised "too many SQL variables"."""
    import sqlite3

    from spolia.core import db

    path = tmp_path / "spolia.sqlite"
    with db.writer(path) as con:
        with db.ligand_commit(con):
            db.upsert_dock(
                con,
                db.DockRow(
                    dock_key="k-real",
                    fragment_id="F",
                    ligand_key="l",
                    receptor_key="r",
                    box_key="b",
                    status="ok",
                    n_modes=0,
                ),
            )
        # Well past every documented variable limit.
        scope = {f"k-{i}" for i in range(40_000)} | {"k-real"}
        con.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
        assert (
            db.count_docks(
                con, receptor_key="r", box_key="b", status="ok", dock_keys=scope
            )
            == 1
        )
        counts = db.dock_pose_counts(con, receptor_key="r", box_key="b", dock_keys=scope)
        assert set(counts) == {"k-real"}
        assert (
            db.count_docks(con, receptor_key="r", box_key="b", dock_keys={"k-absent"})
            == 0
        )


def test_a_file_is_not_a_database(tmp_path: Path) -> None:
    """ "The file exists" and "the store is usable" are different questions.

    A zero-byte spolia.sqlite is what an interrupted first write leaves
    behind; answering the first question and acting on the second turned
    every read into "no such table: docks", reported as an INTERNAL bug
    rather than as an empty cache."""
    from spolia.core import db

    path = tmp_path / "db" / "spolia.sqlite"
    path.parent.mkdir(parents=True)

    assert not db.is_initialized(path)
    assert db.reader(path) is None

    path.write_bytes(b"")
    assert not db.is_initialized(path), "a zero-byte file is not a database"
    assert db.reader(path) is None

    path.write_bytes(b"this is not sqlite at all")
    assert not db.is_initialized(path)
    assert db.reader(path) is None

    # And writing to it is the caller's directory to fix, not an internal bug.
    import pytest

    from spolia.core.errors import WorkdirDatabaseCorrupt

    with pytest.raises(WorkdirDatabaseCorrupt) as caught, db.writer(path):
        pass
    assert str(path) in caught.value.details["path"]
    assert "Move it aside" in caught.value.hint

    path.unlink()
    with db.writer(path) as con:
        db.upsert_dock(
            con,
            db.DockRow(
                dock_key="k",
                fragment_id="F",
                ligand_key="l",
                receptor_key="r",
                box_key="b",
                status="ok",
            ),
        )
    assert db.is_initialized(path)
    con = db.reader(path)
    assert con is not None
    try:
        assert db.count_docks(con, receptor_key="r", box_key="b") == 1
    finally:
        con.close()


def test_a_reserved_character_in_the_path_opens_the_right_database(
    tmp_path: Path,
) -> None:
    """``#`` and ``?`` are URI delimiters.

    Pasting the path after ``file:`` made SQLite open a different, empty
    database -- outside the workdir, which it also created -- so every query
    failed with "no such table"."""
    from spolia.core import db

    for name in ("job#1", "job?1", "job#1?x", "job with spaces", "jobé"):
        root = tmp_path / name
        path = root / "db" / "spolia.sqlite"
        path.parent.mkdir(parents=True)
        with db.writer(path) as con:
            db.upsert_dock(
                con,
                db.DockRow(
                    dock_key="k",
                    fragment_id="F",
                    ligand_key="l",
                    receptor_key="r",
                    box_key="b",
                    status="ok",
                ),
            )
        before = sorted(p.name for p in tmp_path.iterdir())
        con = db.reader(path)
        assert con is not None, name
        try:
            assert db.count_docks(con, receptor_key="r", box_key="b") == 1, name
        finally:
            con.close()
        assert sorted(p.name for p in tmp_path.iterdir()) == before, (
            f"reading {name!r} created something beside the workdir"
        )


def test_a_newer_schema_is_refused_by_both_doors(tmp_path: Path) -> None:
    """A preview that says "verified" for a database the real run rejects with
    exit 13 is worse than no preview. The version check belongs to the store,
    not to the writable path."""
    import sqlite3

    import pytest

    from spolia.core import db
    from spolia.core.errors import WorkdirVersionMismatch

    path = tmp_path / "db" / "spolia.sqlite"
    path.parent.mkdir(parents=True)
    with db.writer(path) as con:
        pass
    con = sqlite3.connect(path)
    try:
        con.execute("UPDATE meta SET value='99' WHERE key='schema_version'")
        con.commit()
    finally:
        con.close()

    with pytest.raises(WorkdirVersionMismatch):
        db.reader(path)
    with pytest.raises(WorkdirVersionMismatch):
        db.connect(path)


def test_legacy_pose_cache_is_readable_and_migrates_only_on_write(
    workdir: Path, fixtures: Path
) -> None:
    import shutil

    from tests.cli_harness import run

    from spolia.core.paths import Workdir

    wd = Workdir.resolve(workdir).ensure()
    shutil.copyfile(fixtures / "cache" / "poses.sqlite", wd.db)
    original = wd.db.read_bytes()
    con = db.reader(wd.db, snapshot=True)
    assert con is not None
    try:
        legacy = con.execute("SELECT * FROM poses LIMIT 1").fetchone()
        assert "coord_codec" not in set(legacy.keys())
        assert db.coordinate_bytes(legacy) == legacy["coords"]
        count = con.execute("SELECT COUNT(*) FROM poses").fetchone()[0]
    finally:
        con.close()

    preview = run("cache", "migrate", "--dry-run", "--json")
    assert preview.exit_code == 0, preview.stdout
    assert preview.json["result"]["database_schema"] == 1
    assert (
        f"database schema 1 -> {db.SCHEMA_VERSION}" in preview.json["result"]["actions"]
    )
    assert wd.db.read_bytes() == original
    assert list(wd.db_dir.iterdir()) == [wd.db]

    migrated = run("cache", "migrate", "--json")
    assert migrated.exit_code == 0, migrated.stdout
    assert migrated.json["result"]["database_schema"] == db.SCHEMA_VERSION
    assert run("cache", "migrate", "--json").json["status"] == "noop"
    with db.writer(wd.db) as con:
        assert (
            con.execute("SELECT COUNT(*) FROM poses WHERE coord_codec='raw'").fetchone()[
                0
            ]
            == count
        )
        raw = con.execute(
            "SELECT * FROM poses WHERE dock_key=? AND mode_index=?",
            (legacy["dock_key"], legacy["mode_index"]),
        ).fetchone()
        assert db.coordinate_bytes(raw) == raw["coords"] == legacy["coords"]


def test_new_docks_upgrade_a_v1_store_and_mix_raw_and_compressed_poses(
    tmp_path: Path, fixtures: Path
) -> None:
    import shutil

    from spolia.core.errors import WorkdirDatabaseCorrupt

    path = tmp_path / "poses.sqlite"
    shutil.copyfile(fixtures / "cache" / "poses.sqlite", path)
    pose = dict(
        inter=-5.0,
        total=-5.0,
        n_atoms=10,
        heavy_atoms=10,
        centroid=(0.0, 0.0, 0.0),
        radius_max=0.0,
        coords=bytes(120),
        atom_types=",".join(["C"] * 10),
    )
    with db.writer(path) as con:
        db.upsert_dock(con, _row(4, -5.0))
        for index, compress in enumerate((False, True)):
            db.insert_poses(
                con, "dk4", [dict(pose, mode_index=index)], compress_poses=compress
            )

    con = db.reader(path)
    assert con is not None
    try:
        assert db._check_schema_version(con) == db.SCHEMA_VERSION
        rows = list(db.load_poses(con, receptor_key="rk", box_key="bk"))
        assert [r["coord_codec"] for r in rows] == ["raw", "zstd"]
        assert rows[0]["coords"] != rows[1]["coords"]
        assert all(db.coordinate_bytes(r) == pose["coords"] for r in rows)
        compressed = dict(rows[1])
        blob = compressed["coords"]
        for damaged in (blob[:-1], blob + b"extra", blob[:-1] + bytes([blob[-1] ^ 1])):
            with pytest.raises(WorkdirDatabaseCorrupt):
                db.coordinate_bytes({**compressed, "coords": damaged})
        with pytest.raises(WorkdirDatabaseCorrupt):
            db.coordinate_bytes({**compressed, "n_atoms": 11})
    finally:
        con.close()


@pytest.mark.parametrize(
    ("codec", "data"),
    [("raw", b"short"), ("zstd", b"broken"), ("unknown", bytes(12)), ("raw", "x" * 12)],
)
def test_invalid_pose_payload_is_a_store_error(codec: str, data: bytes | str) -> None:
    from spolia.core.errors import WorkdirDatabaseCorrupt

    with pytest.raises(WorkdirDatabaseCorrupt) as caught:
        db.coordinate_bytes({"coord_codec": codec, "coords": data, "n_atoms": 1})
    assert caught.value.details == {"codec": codec, "expected_bytes": 12}


def test_preview_of_idle_wal_database_creates_no_sidecars(workdir: Path) -> None:
    from tests.cli_harness import run

    from spolia.core.paths import Workdir

    wd = Workdir.resolve(workdir).ensure()
    _seed(wd.db)
    original = wd.db.read_bytes()
    assert list(wd.db_dir.iterdir()) == [wd.db]
    for cmd in ("migrate", "stats"):
        preview = run("cache", cmd, "--dry-run", "--json")
        assert preview.exit_code == 0, preview.stdout
        assert list(wd.db_dir.iterdir()) == [wd.db]
        assert wd.db.read_bytes() == original


def test_migrate_refuses_a_malformed_database_version(workdir: Path) -> None:
    from tests.cli_harness import run

    from spolia.core.paths import Workdir

    wd = Workdir.resolve(workdir).ensure()
    with db.writer(wd.db) as con:
        con.execute("UPDATE meta SET value='broken' WHERE key='schema_version'")
    original = wd.db.read_bytes()
    for args in (["--dry-run"], []):
        result = run("cache", "migrate", *args, "--json")
        assert result.exit_code == result.json["exit_code"] == 13
        assert result.json["error"]["code"] == "WORKDIR_DATABASE_CORRUPT"
        assert wd.db.read_bytes() == original


def test_preview_reads_the_active_wal_and_keeps_a_consistent_snapshot(
    tmp_path: Path,
) -> None:
    path = tmp_path / "poses.sqlite"
    _seed(path)
    with db.writer(path) as writer:
        db.upsert_dock(writer, _row(8, -4.0))
        preview = db.reader(path, snapshot=True)
        assert preview is not None
        try:
            assert db.count_docks(preview, receptor_key="rk", box_key="bk") == 5
            db.upsert_dock(writer, _row(9, -1.0))
            assert db.count_docks(preview, receptor_key="rk", box_key="bk") == 5
            reader = db.reader(path)
            assert reader is not None
            try:
                assert db.count_docks(reader, receptor_key="rk", box_key="bk") == 6
            finally:
                reader.close()
        finally:
            preview.close()


def test_replacing_one_mode_changes_the_shortlist_identity_at_the_same_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spolia.config.models import SpoliaConfig
    from spolia.core.paths import Workdir
    from spolia.docking import plan
    from spolia.select.keys import shortlist_identity

    wd = Workdir.resolve(tmp_path)
    _seed(wd.db)
    docks = tuple(
        plan.PlannedDock(key, key, key, tmp_path / key, True) for key in ("dk0", "dk1")
    )
    planned = plan.DockPlan("library", docks, (), 2, {}, {})
    monkeypatch.setattr(plan, "plan_docks", lambda *args, **kwargs: planned)
    with db.writer(wd.db) as con:

        def identity():
            return shortlist_identity(
                SpoliaConfig(), wd, con=con, receptor_key="rk", box_key="bk"
            )

        original = identity()
        assert original[1:3] == (4, 2)
        con.execute("UPDATE poses SET mode_index=9 WHERE dock_key='dk3' AND mode_index=1")
        assert identity() == original
        con.execute("UPDATE poses SET mode_index=9 WHERE dock_key='dk0' AND mode_index=1")
        changed = identity()
        assert changed[0] != original[0]
        assert changed[1:] == original[1:]
        con.execute("UPDATE docks SET status='fail_worker' WHERE dock_key='dk1'")
        assert db.stored_modes(
            con, receptor_key="rk", box_key="bk", dock_keys=planned.dock_keys
        ) == [("dk0", "0,9", *original.generations["dk0"])]

        # A completed replacement may have the exact same set of mode IDs.
        # Old runs may lack a run ID, so the timestamp is significant too.
        before = identity()
        con.execute("UPDATE docks SET created_at=created_at+1 WHERE dock_key='dk0'")
        changed = identity()
        assert before.key != changed.key
        assert before.n_poses == changed.n_poses
        con.execute("UPDATE docks SET run_id='replacement' WHERE dock_key='dk0'")
        assert identity().key != changed.key
        unchanged = identity()
        con.execute("UPDATE docks SET run_id='unrelated' WHERE dock_key='dk3'")
        assert identity() == unchanged
