"""Historical reports and exports must never substitute current geometry."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from tests.cli_harness import run

from spolia.core import db
from spolia.core.exitcodes import Exit
from spolia.core.hashing import digest
from spolia.core.paths import Workdir


@pytest.fixture
def selection(workdir: Path) -> Path:
    """Two ranked sets over three docks, with a different receptor now active."""
    wd = Workdir.resolve(workdir).ensure()
    rk, bk = digest("original"), digest("original-box")
    other, other_box = digest("other"), digest("other-box")
    wd.config_file.write_text(f'[dock]\nreceptor = "{other}"\n')
    for key, box, chain in ((rk, bk, "A"), (other, other_box, "B")):
        pdbqt = wd.receptor_pdbqt(key, box)
        pdbqt.parent.mkdir(parents=True)
        pdbqt.write_text(
            f"ATOM      1  CA  PHE {chain}   1       1.000   0.000   0.000  1.00  0.00    +0.0 C\n"
        )
        wd.receptor_meta(key, box).write_text(
            json.dumps(
                {
                    "receptor_key": key,
                    "box_key": box,
                    "pdb": f"{chain}.pdb",
                    # A relocated workdir may still record an old absolute path.
                    "pdbqt": str(wd.receptor_pdbqt(other, other_box)),
                }
            )
        )

    fragments = []
    with db.writer(wd.db) as con:
        for i, key in enumerate(("one", "two", "three")):
            db.upsert_dock(
                con,
                db.DockRow(
                    dock_key=key,
                    fragment_id=f"frag{i}",
                    ligand_key=digest(key),
                    receptor_key=rk,
                    box_key=bk,
                    status="ok",
                    n_modes=1,
                    run_id="original-run" if i else None,
                ),
            )
            db.insert_poses(
                con,
                key,
                [
                    {
                        "mode_index": 0,
                        "inter": -2.0,
                        "total": -2.0,
                        "n_atoms": 1,
                        "heavy_atoms": 1,
                        "centroid": (i, 0, 0),
                        "radius_max": 0.0,
                        "coords": struct.pack("fff", i, 0, 0),
                        "atom_types": "C",
                    }
                ],
                compress_poses=bool(i),
            )
            fragments.append(
                {"dock_key": key, "mode_index": 0, "fragment_id": f"frag{i}"}
            )
        generations = {
            key: [run_id, timestamp]
            for key, run_id, timestamp in con.execute(
                "SELECT dock_key, run_id, created_at FROM docks"
            )
        }
    path = wd.select_dir(digest("old-run")) / "sets.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "library": "original",
                "receptor_key": rk,
                "box_key": bk,
                "dock_generations": generations,
                "sets": [
                    {"score": 2, "fragments": fragments[:2]},
                    {"score": 1, "fragments": fragments[1:]},
                ],
            }
        )
    )
    return path


def test_historical_report_and_exports_follow_the_saved_preparation(
    selection: Path,
) -> None:
    key = selection.parent.name
    args = ("--select-key", key, "--json")
    result = run("report", "build", "--format", "json", "--format", "pdb-complex", *args)
    assert result.exit_code == 0, result.stdout
    report, complex_file = map(Path, result.json["result"]["written"])
    receptor = json.loads(report.read_text())["receptor"]
    assert receptor["pdb"] == "A.pdb"
    assert receptor["receptor_key"] == digest("original")
    assert receptor["box_key"] == digest("original-box")
    assert "PHE A" in complex_file.read_text()

    exported = run("select", "export", "--format", "pdb-complex", *args)
    assert exported.exit_code == 0, exported.stdout
    assert Path(exported.json["result"]["out"]).read_bytes() == complex_file.read_bytes()
    pml = run("select", "export", "--format", "pymol", *args)
    assert pml.exit_code == 0, pml.stdout
    script = Path(pml.json["result"]["out"]).read_text()
    assert "select frag1, resn LIG and chain B" in script
    assert f"--rank 1 --select-key {key}" in script

    # No poses belong to the current receptor. Bare fallback must be explicit.
    bare = run("report", "build", "--format", "json", "--json")
    assert bare.exit_code == 0, bare.stdout
    assert "REPORT_NOT_CURRENT_SELECTION" in {w["code"] for w in bare.json["warnings"]}
    assert (
        json.loads(Path(bare.json["result"]["written"][0]).read_text())["receptor"]
        == receptor
    )


def test_missing_preparation_does_not_fall_back_to_the_current_receptor(
    workdir: Path, selection: Path
) -> None:
    wd = Workdir.resolve(workdir)
    wd.receptor_pdbqt(digest("original"), digest("original-box")).unlink()
    args = ("--select-key", selection.parent.name, "--json")
    for fmt in ("pdb-complex", "pymol"):
        res = run("select", "export", "--format", fmt, *args)
        assert res.exit_code == int(Exit.PRECONDITION), res.stdout
        assert "spolia receptor prepare" in res.json["error"]["hint"]
    res = run("report", "build", "--format", "json", "--format", "pdb-complex", *args)
    assert res.json["result"]["formats"] == ["json"]
    assert "RECEPTOR_UNAVAILABLE_FOR_COMPLEX" in {w["code"] for w in res.json["warnings"]}


@pytest.mark.parametrize(
    "mutation",
    [
        "DELETE FROM poses WHERE dock_key='two'",
        # The mode used only at rank two is also part of the saved ranking.
        "UPDATE poses SET mode_index=3 WHERE dock_key='three'",
        "UPDATE docks SET status='failed' WHERE dock_key='two'",
        "UPDATE docks SET run_id='replaced' WHERE dock_key='one'",
        "UPDATE docks SET created_at=created_at+1 WHERE dock_key='two'",
        "UPDATE docks SET receptor_key='other' WHERE dock_key='two'",
        "UPDATE docks SET box_key='other' WHERE dock_key='two'",
        "UPDATE docks SET fragment_id='other' WHERE dock_key='two'",
    ],
)
def test_no_partial_or_replaced_geometry(
    workdir: Path, selection: Path, mutation: str
) -> None:
    with db.writer(Workdir.resolve(workdir).db) as con:
        con.execute(mutation)
    args = ("--select-key", selection.parent.name, "--json")
    res = run("select", "export", "--format", "sdf", *args)
    assert res.exit_code == int(Exit.PRECONDITION), res.stdout
    assert "spolia select run" in res.json["error"]["hint"]
    assert not (workdir / "exports").exists()

    numbers = run("report", "build", "--format", "json", *args)
    assert numbers.exit_code == 0, numbers.stdout
    assert "POSE_GEOMETRY_UNAVAILABLE" in {w["code"] for w in numbers.json["warnings"]}

    report = run(
        "report",
        "build",
        "--format",
        "json",
        "--format",
        "pdb-complex",
        "--format",
        "sdf",
        *args,
    )
    assert report.exit_code == 0, report.stdout
    assert report.json["result"]["formats"] == ["json"]
    assert "POSE_GEOMETRY_UNAVAILABLE" in {w["code"] for w in report.json["warnings"]}
    out = Path(report.json["result"]["out_dir"])
    assert not (out / "best_set_complex.pdb").exists()
    assert not (out / "best_set.sdf").exists()


def test_legacy_results_keep_the_numbers_but_require_reselection_for_geometry(
    selection: Path,
) -> None:
    payload = json.loads(selection.read_text())
    for field in ("receptor_key", "box_key", "dock_generations"):
        payload.pop(field)
    selection.write_text(json.dumps(payload))
    args = ("--select-key", selection.parent.name, "--json")
    res = run("report", "build", "--format", "json", *args)
    assert res.exit_code == 0, res.stdout
    report = json.loads(Path(res.json["result"]["written"][0]).read_text())
    assert report["sets"] == payload["sets"]
    assert "report.json" in res.json["next"][0]["command"]
    assert "pdb" not in report["receptor"]
    for artifact in (res.json, report):
        assert "POSE_GEOMETRY_UNAVAILABLE" in {w["code"] for w in artifact["warnings"]}
    for command in (("report", "build"), ("select", "export")):
        res = run(*command, "--format", "sdf", *args)
        assert res.exit_code == int(Exit.PRECONDITION), res.stdout
        assert "spolia select run" in res.json["error"]["hint"]


def test_concurrent_replacement_cannot_mix_validation_and_coordinates(
    workdir: Path, selection: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spolia.cli.common import Ctx
    from spolia.cli.report_cmd import _load_pose_geometry
    from spolia.core.errors import StageNotReady

    ctx = Ctx(workdir=Workdir.resolve(workdir))
    payload = json.loads(selection.read_text())
    original_reader = db.reader
    pose_reads = 0

    with db.writer(ctx.workdir.db) as writer:

        def replace_after_first_read(sql: str) -> None:
            nonlocal pose_reads
            if "FROM poses" not in sql:
                return
            pose_reads += 1
            if pose_reads == 2:
                with db.ligand_commit(writer):
                    writer.execute("UPDATE docks SET created_at=created_at+1")
                    writer.execute(
                        "UPDATE poses SET coords=? WHERE dock_key='one'",
                        (struct.pack("fff", 99, 0, 0),),
                    )

        def racing_reader(path: Path, *, snapshot: bool = False):
            con = original_reader(path, snapshot=snapshot)
            assert con is not None
            con.set_trace_callback(replace_after_first_read)
            return con

        monkeypatch.setattr(db, "reader", racing_reader)
        geometry = _load_pose_geometry(ctx, payload, 1)
        assert pose_reads >= 2
        assert geometry[0]["coords"] == [(0.0, 0.0, 0.0)]
        # A new read sees the replacement and must refuse the stale generation.
        with pytest.raises(StageNotReady):
            _load_pose_geometry(ctx, payload, 1)


@pytest.mark.parametrize("fmt", ["sdf", "pdb-complex"])
def test_no_enabled_report_format_fails_in_preview_and_live(
    selection: Path, fmt: str
) -> None:
    target = selection.parent / "unused"
    args = (
        "report",
        "build",
        "--select-key",
        selection.parent.name,
        "--out",
        str(target),
        "--format",
        fmt,
        "--no-include-poses",
        "--json",
    )
    for extra in (("--dry-run",), ()):
        res = run(*args, *extra)
        assert res.exit_code == res.json["exit_code"] == int(Exit.NO_RESULTS), res.stdout
        assert res.json["error"]["code"] == "NO_MATCHING_POSES"
        assert res.json["error"]["details"]["formats_requested"] == [fmt]
        assert not target.exists()


@pytest.mark.parametrize("poses", [True, False])
def test_report_preview_lists_exact_files_including_manifest(
    selection: Path, poses: bool
) -> None:
    target = selection.parent / "published"
    args = (
        "report",
        "build",
        "--select-key",
        selection.parent.name,
        "--out",
        str(target),
        "--format",
        "json",
        "--format",
        "pdb-complex",
        "--include-poses" if poses else "--no-include-poses",
        "--json",
    )
    preview = run(*args, "--dry-run")
    assert preview.exit_code == preview.json["exit_code"] == 0, preview.stdout
    assert not target.exists()
    expected = [target / "report.json"]
    if poses:
        expected.append(target / "best_set_complex.pdb")
    planned = preview.json["result"]["writes_planned"]
    assert planned == [str(p) for p in [*expected, target / "report.manifest.json"]]
    live = run(*args)
    assert live.exit_code == live.json["exit_code"] == 0, live.stdout
    assert live.json["result"]["written"] == [str(p) for p in expected]
    assert set(target.iterdir()) == set(map(Path, planned))
