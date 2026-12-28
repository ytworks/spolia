"""Export and inspection must use the same inputs as selection."""

from __future__ import annotations

import json
import os
import sqlite3
import struct
from pathlib import Path
from typing import Any

import pytest
from tests.cli_harness import run

from spolia.chem.manifest import Entry, write_manifest
from spolia.config.models import SpoliaConfig
from spolia.core import db
from spolia.core.exitcodes import Exit
from spolia.core.paths import Workdir
from spolia.docking.plan import plan_docks
from spolia.select.keys import select_key_for, shortlist_identity


@pytest.fixture
def stored(workdir: Path) -> Workdir:
    """Two current docks plus stronger poses from another library and seed."""
    wd = Workdir.resolve(workdir).ensure()
    wd.config_file.write_text(
        '[dock]\nreceptor = "rk"\nmax_fragments = 1\n[select]\nset_size = 2\n'
    )
    pdbqt = wd.receptor_pdbqt("rk", "bk")
    pdbqt.parent.mkdir(parents=True)
    pdbqt.write_text(
        "ATOM      1  CA  PHE A   1       1.000   0.000   0.000  1.00  0.00    +0.0 C\n"
    )
    wd.receptor_meta("rk", "bk").write_text(
        json.dumps({"receptor_key": "rk", "box_key": "bk", "pdbqt": str(pdbqt)})
    )

    # More keys than one inline SQL restriction can hold. Preparing the
    # ligands is unnecessary to preview a database copied from another host.
    write_manifest(
        wd.library_manifest("default"),
        (Entry(f"F{i}", str(i), "C") for i in range(600)),
    )
    write_manifest(wd.library_manifest("other"), [Entry("OTHER", "X", "N")])
    cfg = SpoliaConfig()
    current = plan_docks(cfg, wd, receptor_key="rk", box_key="bk")
    other = plan_docks(cfg, wd, receptor_key="rk", box_key="bk", library="other")
    cfg.project.seed += 1
    stale = plan_docks(cfg, wd, receptor_key="rk", box_key="bk")

    with db.writer(wd.db) as con:
        for dock, score in (
            (other.docks[0], -10),
            (stale.docks[0], -9),
            (current.docks[1], -5),
            (current.docks[0], -5),
        ):
            db.upsert_dock(
                con,
                db.DockRow(
                    dock_key=dock.dock_key,
                    fragment_id=dock.fragment_id,
                    ligand_key=dock.ligand_key,
                    receptor_key="rk",
                    box_key="bk",
                    status="ok",
                    n_modes=2,
                ),
            )
            db.insert_poses(
                con,
                dock.dock_key,
                [
                    {
                        "mode_index": mode,
                        "inter": score + mode,
                        "total": score + mode,
                        "n_atoms": 1,
                        "heavy_atoms": 1,
                        "centroid": (mode, 0, 0),
                        "radius_max": 0.0,
                        "coords": struct.pack("fff", mode, 0, 0),
                        "atom_types": "C",
                    }
                    for mode in (0, 1)
                ],
            )
    return wd


def test_dock_export_preview_filters_before_limit_without_wal_sidecars(
    stored: Workdir,
) -> None:
    wd = stored
    assert list(wd.db_dir.iterdir()) == [wd.db]
    original = wd.db.read_bytes()
    for args, count in (
        (("--top-k", "20"), 4),
        (("--fragment-id", "F0"), 2),
        (("--fragment-id", "F0", "--fragment-id", "OTHER", "--mode-index", "0"), 1),
        (("--mode-index", "1", "--top-k", "2"), 2),
        (("--mode-index", "1", "--top-k", "1"), 1),
    ):
        result = run("dock", "export", *args, "--dry-run", "--json")
        assert result.exit_code == 0, result.stdout
        assert result.json["result"]["poses_selected"] == count
    outside = run("dock", "export", "--fragment-id", "OTHER", "--dry-run", "--json")
    assert outside.exit_code == int(Exit.NO_RESULTS), outside.stdout
    assert outside.json["error"]["code"] == "NO_MATCHING_POSES"
    assert list(wd.db_dir.iterdir()) == [wd.db]
    assert wd.db.read_bytes() == original
    assert not (wd.root / "exports").exists()


def test_scoped_pose_order_under_sqlite_variable_limit(stored: Workdir) -> None:
    plan = plan_docks(SpoliaConfig(), stored, receptor_key="rk", box_key="bk")
    with db.read_transaction(stored.db, preview=True) as con:
        assert con is not None
        con.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 64)
        rows = db.load_poses(
            con,
            receptor_key="rk",
            box_key="bk",
            dock_keys=plan.dock_keys,
            mode_index=1,
            limit=2,
        )
        assert [(r["dock_key"], r["mode_index"]) for r in rows] == [
            (key, 1) for key in sorted(d.dock_key for d in plan.docks[:2])
        ]


def _save_selection(wd: Workdir, cfg: SpoliaConfig, mode: int) -> Path:
    with db.read_transaction(wd.db, preview=True) as con:
        identity = shortlist_identity(cfg, wd, receptor_key="rk", box_key="bk", con=con)
    assert identity is not None
    key = select_key_for(cfg, shortlist_key=identity.key, subpockets_digest=None)
    path = wd.select_dir(key) / "sets.json"
    path.parent.mkdir(parents=True)
    fragments = [
        {"fragment_id": d.fragment_id, "dock_key": d.dock_key, "mode_index": mode}
        for d in identity.plan.docks[:2]
    ]
    path.write_text(
        json.dumps(
            {
                "library": "default",
                "receptor_key": "rk",
                "box_key": "bk",
                "dock_generations": identity.generations,
                "sets": [{"fragments": fragments, "score": 1}],
            }
        )
    )
    return path


@pytest.mark.parametrize(
    ("command", "warning"),
    [
        (("select", "export", "--format", "pdb-complex"), "SELECTION_NOT_CURRENT"),
        (("select", "show"), "SELECTION_NOT_CURRENT"),
        (("report", "build", "--format", "json"), "REPORT_NOT_CURRENT_SELECTION"),
    ],
)
def test_selection_resolution_precedence(
    stored: Workdir, command: tuple[str, ...], warning: str
) -> None:
    wd = stored
    cfg = SpoliaConfig()
    cfg.select.set_size = 2
    first = _save_selection(wd, cfg, 0)
    cfg.select.per_subpocket += 1
    latest = _save_selection(wd, cfg, 1)
    future = first.stat().st_mtime + 60
    os.utime(latest, (future, future))

    def check(expected: Path, *flags: str, fallback: bool = False) -> None:
        res = run(*command, *flags, "--json")
        assert res.exit_code == 0, res.stdout
        result = res.json["result"]
        assert result["select_key"] == expected.parent.name
        mode = 0 if expected == first else 1
        if command[1] == "show":
            assert result["set"]["fragments"][0]["mode_index"] == mode
        elif "--dry-run" not in flags:
            if command[1] == "build":
                report = json.loads(Path(result["written"][0]).read_text())
                assert report["sets"][0]["fragments"][0]["mode_index"] == mode
            else:
                atoms = Path(result["out"]).read_text().splitlines()
                ligand = next(line for line in atoms if line.startswith("HETATM"))
                assert float(ligand[30:38]) == mode
        messages = [w["message"] for w in res.json["warnings"] if w["code"] == warning]
        assert bool(messages) == fallback, res.stdout
        if fallback:
            assert expected.parent.name in messages[0]

    # Newest on disk is the other selection. The explicit key still wins.
    check(first)
    check(latest, "--select-key", latest.parent.name)
    missing = run(*command, "--select-key", "absent", "--json")
    assert missing.exit_code == int(Exit.PRECONDITION), missing.stdout
    assert missing.json["error"]["details"]["select_key"] == "absent"

    wd.config_file.write_text('[dock]\nreceptor = "rk"\n[select]\nset_size = 4\n')
    check(latest, fallback=True)
    check(latest, "--dry-run", fallback=True)

    # Even when there is no computable current key, identify the fallback.
    wd.config_file.write_text('[dock]\nreceptor = "unprepared"\n')
    check(latest, fallback=True)


def _old_current_selection(wd: Workdir) -> tuple[Path, str]:
    cfg = SpoliaConfig()
    cfg.select.set_size = 2
    path = _save_selection(wd, cfg, 0)
    cached = run("select", "run", "--dry-run", "--json")
    assert cached.json["status"] == "noop", cached.stdout
    return path, cached.json["cache"]["key"]


def _different_suffix(key: str) -> str:
    return key[:-1] + ("0" if key[-1] != "0" else "1")


@pytest.mark.parametrize(
    "command",
    [
        ("select", "show"),
        ("select", "export", "--format", "pdb-complex"),
        ("report", "build", "--format", "json"),
    ],
)
def test_explicit_selection_key_requires_an_exact_verifiable_match(
    stored: Workdir, command: tuple[str, ...]
) -> None:
    path, key = _old_current_selection(stored)
    short = path.parent.name

    def check(selector: str, expected: Exit) -> None:
        res = run(*command, "--select-key", selector, "--dry-run", "--json")
        assert res.exit_code == int(expected), res.stdout
        if expected == Exit.OK:
            assert res.json["result"]["select_key"] == short
        else:
            assert res.json["error"]["details"]["select_key"] == selector
        assert not any(w["code"].endswith("NOT_CURRENT") for w in res.json["warnings"])

    # The earlier format never recorded all 32 digits. A user-supplied full
    # key must be verifiable even when the current configuration matches.
    check(short, Exit.OK)
    check(key, Exit.PRECONDITION)
    path.write_text(json.dumps({**json.loads(path.read_text()), "select_key": key}))
    check(short, Exit.OK)
    check(key, Exit.OK)
    for invalid in (
        short + "typo",
        short + "/sets.json",
        key + "0",
        "other:" + short,
        key.removeprefix("blake2b:"),
        _different_suffix(key),
    ):
        check(invalid, Exit.PRECONDITION)
    assert list(stored.db_dir.iterdir()) == [stored.db]


@pytest.mark.parametrize("legacy", [True, False])
def test_run_hands_off_the_verified_current_selection(
    stored: Workdir, legacy: bool
) -> None:
    path, key = _old_current_selection(stored)
    if not legacy:
        path.write_text(json.dumps({**json.loads(path.read_text()), "select_key": key}))
    cfg = SpoliaConfig()
    cfg.select.set_size = 4
    latest = _save_selection(stored, cfg, 1)
    future = path.stat().st_mtime + 60
    os.utime(latest, (future, future))
    res = run("run", "--from", "select", "--json")
    assert res.exit_code == Exit.OK, res.stdout
    selected, report = res.json["result"]["stages"]
    assert selected["status"] == "noop"
    assert selected["result"]["select_key"] == (path.parent.name if legacy else key)
    assert report["result"]["select_key"] == path.parent.name


@pytest.mark.parametrize("damage", ["corrupt", "suffix", "directory"])
def test_invalid_current_selection_is_neither_ready_nor_a_cache_hit(
    stored: Workdir, damage: str
) -> None:
    path, key = _old_current_selection(stored)
    if damage == "corrupt":
        path.write_text("{")
    else:
        other = _different_suffix(key) if damage == "suffix" else "blake2b:" + "0" * 32
        path.write_text(json.dumps({**json.loads(path.read_text()), "select_key": other}))
    for command in (("select", "show"), ("select", "run"), ("report", "build")):
        res = run(*command, "--dry-run", "--json")
        assert res.exit_code == Exit.PRECONDITION, res.stdout
    status = run("status", "--json")
    assert status.exit_code == Exit.OK, status.stdout
    result = status.json["result"]
    assert result["stages"]["select"]["state"] == "failed"
    assert any(
        b["stage"] == "select" and b["reason"] == "invalid_saved_selection"
        for b in result["blocked"]
    )


def test_describe_set_uses_current_selection_and_warns_on_fallback(
    stored: Workdir,
) -> None:
    first, _ = _old_current_selection(stored)
    cfg = SpoliaConfig()
    cfg.select.set_size = 4
    latest = _save_selection(stored, cfg, 1)
    future = first.stat().st_mtime + 60
    os.utime(latest, (future, future))
    args = ("describe", "--object", "set", "--id", "1", "--dry-run", "--json")
    current = run(*args)
    assert current.exit_code == Exit.OK
    assert current.json["result"]["select_key"] == first.parent.name
    assert current.json["result"]["set"]["fragments"][0]["mode_index"] == 0
    stored.config_file.write_text('[dock]\nreceptor="unprepared"\n')
    fallback = run(*args)
    assert fallback.json["result"]["select_key"] == latest.parent.name
    assert any(w["code"] == "SELECTION_NOT_CURRENT" for w in fallback.json["warnings"])


def test_describe_latest_subpockets_uses_mtime_then_directory(stored: Workdir) -> None:
    from spolia.subpockets import Subpockets

    def artifact(name: str, timestamp: int) -> Path:
        path = stored.select_dir(name * 16) / "subpockets.json"
        Subpockets("file", {}, [(0, 0, 0)], [1]).write(path)
        os.utime(path, (timestamp, timestamp))
        return path

    artifact("a", 123)
    newer = artifact("b", 125)
    other = artifact("c", 124)
    args = ("describe", "--object", "subpockets", "--id", "latest", "--json")
    assert run(*args).json["result"]["path"] == str(newer)
    os.utime(other, (125, 125))
    assert run(*args).json["result"]["path"] == str(other)


def test_listing_filters_before_paging_and_counts_only_matching_docks(
    stored: Workdir,
) -> None:
    plan = plan_docks(SpoliaConfig(), stored, receptor_key="rk", box_key="bk")
    with db.writer(stored.db) as con:
        for i in range(2, 54):
            dock = plan.docks[i]
            status = {52: "fail_dock", 53: "timeout"}.get(i, "ok")
            db.upsert_dock(
                con,
                db.DockRow(
                    dock.dock_key,
                    dock.fragment_id,
                    dock.ligand_key,
                    "rk",
                    "bk",
                    status,
                    best_inter=-4 if status == "ok" else None,
                ),
            )
        db.upsert_dock(con, db.DockRow("old", "A", "A", "rk", "bk", "fail_dock"))

    def page(*flags: str) -> dict[str, Any]:
        res = run("dock", "ls", "--sort-by", "fragment-id", *flags, "--json")
        assert res.exit_code == res.json["exit_code"] == 0, res.stdout
        result = res.json["result"]
        assert result["library"] == "default"
        assert result["returned"] == len(result["docks"])
        return result

    # Run limits (max_fragments=1) do not hide other fragments in this library.
    all_rows = page("--limit", "100")
    assert all_rows["total"] == all_rows["returned"] == 54
    assert {row["dock_key"] for row in all_rows["docks"]} == {
        dock.dock_key for dock in plan.docks[:54]
    }
    assert page("--status", "ok", "--limit", "1")["total"] == 52
    for offset, expected in enumerate([["F52"], ["F53"], []]):
        result = page("--status", "failed", "--limit", "1", "--offset", str(offset))
        assert result["total"] == 2
        assert [row["fragment_id"] for row in result["docks"]] == expected


def test_inspection_previews_leave_no_sidecars_in_idle_store(stored: Workdir) -> None:
    assert list(stored.db_dir.iterdir()) == [stored.db]
    original = stored.db.read_bytes()
    for argv, code in [
        (("status",), Exit.OK),
        (("dock", "status"), Exit.OK),
        (("dock", "ls"), Exit.OK),
        (("describe", "--object", "fragment", "--id", "F0"), Exit.OK),
        (("describe", "--object", "dock", "--id", "F0"), Exit.OK),
        (("describe", "--object", "run", "--id", "absent"), Exit.PRECONDITION),
    ]:
        res = run(*argv, "--dry-run", "--json")
        assert res.exit_code == res.json["exit_code"] == int(code), res.stdout
        assert list(stored.db_dir.iterdir()) == [stored.db], argv
        assert stored.db.read_bytes() == original
        if argv == ("dock", "ls") or (argv[0] == "describe" and code == Exit.OK):
            assert "mode 0" in res.json["result"]["score_note"]
