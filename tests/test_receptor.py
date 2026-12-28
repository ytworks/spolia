"""Receptor preparation: the box gate, caching, and the template-mismatch path.

Template mismatch is the most common real-world failure here, so its error must
carry a diagnosis an agent can act on -- and the recovery it names must
actually work, which is asserted rather than assumed.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from tests.cli_harness import run

from spolia.config.models import BoxConfig, ReceptorConfig
from spolia.core.errors import (
    BoxRequired,
    InputFormatInvalid,
    InputUnreadable,
    ReceptorTemplateMismatch,
)
from spolia.core.exitcodes import Exit
from spolia.receptor import prepare as rp

pytestmark = pytest.mark.chem


def _box(fixtures: Path) -> dict:
    return json.loads((fixtures / "receptor" / "pocket.box.json").read_text())


def _cfg(fixtures: Path, **kw) -> ReceptorConfig:
    b = _box(fixtures)
    return ReceptorConfig(
        pdb=str(fixtures / "receptor" / "pocket.pdb"),
        box=BoxConfig(
            center_x=b["center"]["x"],
            center_y=b["center"]["y"],
            center_z=b["center"]["z"],
            size_x=b["size"]["x"],
            size_y=b["size"]["y"],
            size_z=b["size"]["z"],
        ),
        **kw,
    )


def _broken_pdb(fixtures: Path, tmp_path: Path) -> Path:
    """The pocket with residue A:271 renamed to an unknown type."""
    lines = (fixtures / "receptor" / "pocket.pdb").read_text().splitlines()
    out = [
        line[:17] + "XYZ" + line[20:]
        if line.startswith("ATOM") and line[22:27].strip() == "271"
        else line
        for line in lines
    ]
    path = tmp_path / "broken.pdb"
    path.write_text("\n".join(out) + "\n")
    return path


def test_prepare_succeeds_on_the_pocket_fixture(fixtures: Path, tmp_path: Path) -> None:
    prepared = rp.prepare(_cfg(fixtures), out_dir=tmp_path / "rec")
    assert Path(prepared.pdbqt).is_file()
    assert prepared.atoms > 500
    assert prepared.receptor_key.startswith("blake2b:")
    assert prepared.box_key.startswith("blake2b:")


def test_missing_box_raises_box_required(fixtures: Path, tmp_path: Path) -> None:
    cfg = ReceptorConfig(pdb=str(fixtures / "receptor" / "pocket.pdb"))
    with pytest.raises(BoxRequired) as exc:
        rp.prepare(cfg, out_dir=tmp_path / "rec")
    assert exc.value.details["missing"][0] == "center_x"
    assert "Ask the human" in exc.value.hint
    assert "Do NOT infer" in exc.value.hint


def test_missing_pdb_is_actionable(tmp_path: Path) -> None:
    cfg = ReceptorConfig(
        pdb=str(tmp_path / "absent.pdb"),
        box=BoxConfig(
            center_x=0, center_y=0, center_z=0, size_x=10, size_y=10, size_z=10
        ),
    )
    with pytest.raises(InputUnreadable):
        rp.prepare(cfg, out_dir=tmp_path / "rec")


def test_box_key_changes_with_the_box(fixtures: Path) -> None:
    pdb = Path(_cfg(fixtures).pdb)  # type: ignore[arg-type]
    a = rp.keys_for(_cfg(fixtures), pdb)
    moved = _cfg(fixtures)
    moved.box.center_x = (moved.box.center_x or 0) + 1.0
    b = rp.keys_for(moved, pdb)
    assert a[0] == b[0], "the cleaned structure did not change"
    assert a[1] != b[1], "the box key must change"


def test_plain_receptor_keys_and_version_policy(
    fixtures: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from spolia.core.hashing import file_digest, receptor_key

    cfg = _cfg(fixtures)
    pdb = fixtures / "receptor" / "pocket.pdb"
    monkeypatch.setattr(rp, "package_version", lambda name: "1")
    legacy = receptor_key(
        pdb_digest=file_digest(pdb),
        clean_params={**rp.clean_params(cfg), "flex_residue": []},
        tool_versions={"meeko": "1"},
    )
    assert rp.keys_for(cfg, pdb)[0] == legacy
    ignored = rp.keys_for(cfg, pdb, ignore_tool_versions=True)
    monkeypatch.setattr(rp, "package_version", lambda name: "2")
    assert rp.keys_for(cfg, pdb)[0] != legacy
    assert rp.keys_for(cfg, pdb, ignore_tool_versions=True) == ignored
    template = tmp_path / "template.json"
    template.write_text("{}")
    cfg.add_templates = [str(template)]
    original = rp.keys_for(cfg, pdb)
    template.write_text('{"new": true}')
    assert rp.keys_for(cfg, pdb) != original


@pytest.fixture
def mixed_pdb(tmp_path: Path) -> Path:
    src = tmp_path / "mixed.pdb"
    src.write_text(
        "MODEL        1\n"
        "ATOM      1  N   ALA A   1       1.000   0.000   0.000  1.00 10.00           N\n"
        "ATOM      2  CA BALA A   1       2.000   0.000   0.000  0.50 10.00           C\n"
        "ATOM      3  CA AALA A   1       3.000   0.000   0.000  0.50 10.00           C\n"
        "HETATM    4  O   HOH A   2       4.000   0.000   0.000  1.00 10.00           O\n"
        "HETATM    5 ZN    ZN A   3       5.000   0.000   0.000  1.00 10.00          ZN\n"
        "HETATM    6  C   LIG A   4       6.000   0.000   0.000  1.00 10.00           C\n"
        "ATOM      7  N   ALA B   1       7.000   0.000   0.000  1.00 10.00           N\n"
        "ENDMDL\nMODEL        2\n"
        "ATOM      8  N   ALA B   1       8.000   0.000   0.000  1.00 10.00           N\n"
        "ENDMDL\nEND\n"
    )
    return src


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, [1, 2, 7]),
        ({"chain": ["A"], "altloc": "A", "keep_hetero": ["ZN"]}, [1, 3, 5]),
        ({"chain": ["A"], "altloc": "B", "keep_waters": True}, [1, 2, 4]),
        ({"chain": ["A"], "altloc": "none"}, [1]),
        ({"model": 2, "chain": ["B"]}, [8]),
    ],
)
def test_filtered_structure(mixed_pdb: Path, options: dict, expected: list[int]) -> None:
    text = rp.filtered_pdb(ReceptorConfig(**options), mixed_pdb)
    atoms = [line for line in text.splitlines() if line.startswith(("ATOM", "HETATM"))]
    assert [float(line[30:38]) for line in atoms] == expected
    assert all(line[16] == " " for line in atoms)


def test_mmcif_is_converted_to_one_pdb_model(mixed_pdb: Path) -> None:
    import gemmi

    cif = mixed_pdb.with_suffix(".cif")
    gemmi.read_structure(str(mixed_pdb)).make_mmcif_document().write_file(str(cif))
    text = rp.filtered_pdb(ReceptorConfig(model=2), cif)
    atoms = [line for line in text.splitlines() if line.startswith("ATOM")]
    assert len(atoms) == 1 and atoms[0][21] == "B"
    assert float(atoms[0][30:38]) == 8.0


@pytest.mark.parametrize("options", [{"model": 3}, {"chain": ["A", "Z"]}])
def test_invalid_receptor_selection(mixed_pdb: Path, options: dict) -> None:
    with pytest.raises(InputFormatInvalid):
        rp.filtered_pdb(ReceptorConfig(**options), mixed_pdb)


def test_legacy_receptors_require_verified_filtering_or_a_pinned_key(
    workdir: Path, mixed_pdb: Path, fixtures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spolia.config.models import SpoliaConfig
    from spolia.core.errors import ReceptorNotPrepared
    from spolia.core.paths import Workdir
    from spolia.receptor.resolve import resolve_receptor

    wd = Workdir.resolve(workdir)
    cfg = SpoliaConfig()
    plain = str(fixtures / "receptor" / "pocket.pdb")
    meta = {"receptor_key": "legacy", "pdb": plain, "clean_params": {}}
    monkeypatch.setattr(Workdir, "iter_prepared_receptors", lambda self: [workdir])
    monkeypatch.setattr(rp, "read_meta", lambda path: meta)
    assert resolve_receptor(wd, cfg) == meta
    meta["clean_params"] = {"chain": ["A"]}
    with pytest.raises(ReceptorNotPrepared):
        resolve_receptor(wd, cfg)
    meta.update(pdb=str(mixed_pdb), clean_params={})
    with pytest.raises(ReceptorNotPrepared):
        resolve_receptor(wd, cfg)
    cfg.dock.receptor = "legacy"
    assert resolve_receptor(wd, cfg) == meta


def test_path_selector_requires_current_structure_and_options(
    workdir: Path, mixed_pdb: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spolia.config.models import SpoliaConfig
    from spolia.core.errors import ReceptorAmbiguous, ReceptorNotPrepared
    from spolia.core.paths import Workdir
    from spolia.core.state import _receptor_status
    from spolia.receptor.resolve import resolve_receptor

    wd = Workdir.resolve(workdir)
    cfg = SpoliaConfig()
    cfg.project.ignore_tool_versions = True
    cfg.dock.receptor = mixed_pdb.name
    cfg.receptor.pdb = str(mixed_pdb)
    cfg.receptor.chain = ["B"]

    def preparation(chain: str) -> dict:
        rec = ReceptorConfig(pdb=str(mixed_pdb), chain=[chain])
        return {
            "receptor_key": rp.receptor_key_for(
                rec, mixed_pdb, ignore_tool_versions=True
            ),
            "pdb": rec.pdb,
            "clean_params": rp.clean_params(rec),
            "structure_filter_version": rp.STRUCTURE_FILTER_VERSION,
        }

    prepared = {"A": preparation("A")}
    monkeypatch.setattr(
        Workdir, "iter_prepared_receptors", lambda self: [workdir / k for k in prepared]
    )
    monkeypatch.setattr(rp, "read_meta", lambda path: prepared[path.parent.name])
    with pytest.raises(ReceptorNotPrepared):
        resolve_receptor(wd, cfg)
    status = _receptor_status(wd, cfg)
    assert status.state == "stale"
    assert "receptor.chain" in status.changed_params

    prepared["B"] = preparation("B")
    assert resolve_receptor(wd, cfg) == prepared["B"]
    assert _receptor_status(wd, cfg).key == prepared["B"]["receptor_key"]
    cfg.receptor.pdb = str(workdir / "another.pdb")
    with pytest.raises(ReceptorAmbiguous):
        resolve_receptor(wd, cfg)
    cfg.receptor.pdb = None
    assert resolve_receptor(wd, cfg) == prepared["B"]
    mixed_pdb.write_text(mixed_pdb.read_text().replace("7.000", "7.125"))
    with pytest.raises(ReceptorNotPrepared):
        resolve_receptor(wd, cfg)
    assert _receptor_status(wd, cfg).state == "stale"


def test_key_selector_pins_preparation_but_still_checks_box_and_flex(
    workdir: Path, mixed_pdb: Path, fixtures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spolia.config.models import SpoliaConfig
    from spolia.core.errors import ReceptorAmbiguous, ReceptorNotPrepared
    from spolia.core.hashing import short
    from spolia.core.paths import Workdir
    from spolia.receptor.resolve import resolve_receptor

    wd = Workdir.resolve(workdir)
    cfg = SpoliaConfig(receptor=_cfg(fixtures, chain=["A"]))
    cfg.receptor.pdb = str(mixed_pdb)
    key, box_key = rp.keys_for(cfg.receptor, mixed_pdb)
    meta = {"receptor_key": key, "pdb": str(mixed_pdb), "box_key": box_key}
    monkeypatch.setattr(Workdir, "iter_prepared_receptors", lambda self: [workdir])
    monkeypatch.setattr(rp, "read_meta", lambda path: meta)
    cfg.receptor.chain = ["B"]
    mixed_pdb.unlink()
    cfg.dock.receptor = key[-1]
    with pytest.raises(ReceptorAmbiguous):
        resolve_receptor(wd, cfg)
    for selector in (key, short(key), key.split(":")[1]):
        cfg.dock.receptor = selector
        assert resolve_receptor(wd, cfg) == meta

    meta["flex_pdbqt"] = "unsupported"
    with pytest.raises(ReceptorNotPrepared, match="flexible"):
        resolve_receptor(wd, cfg)
    meta.pop("flex_pdbqt")
    cfg.receptor.box.center_x = cfg.receptor.box.center[0] + 1.0
    with pytest.raises(ReceptorNotPrepared, match="box"):
        resolve_receptor(wd, cfg)


# --- template mismatch ------------------------------------------------------


def test_unknown_residue_raises_template_mismatch(tmp_path: Path) -> None:
    # Replay the failure because recent Meeko versions try to contact the
    # PDB chemical component dictionary for an unknown residue named XYZ.
    cmd = [rp.SCRIPT]
    proc = subprocess.CompletedProcess(
        cmd,
        1,
        "Input residues {'A:271': 'XYZ'} not in residue_templates\n"
        "Recommendations:\nUse --delete_residues to ignore them.\n",
        "",
    )
    with pytest.raises(ReceptorTemplateMismatch) as exc:
        rp._raise_prep_failure(cmd, proc, tmp_path / "broken.pdb")
    details = exc.value.details
    assert details["bad_residues"] == ["A:XYZ:271"]
    # Meeko's own advice is failure-specific and must be surfaced verbatim.
    assert details["meeko_recommendations"]
    assert any("delete_residues" in line for line in details["meeko_recommendations"])
    assert "A:XYZ:271" in exc.value.hint


def test_malformed_known_residue_fails_without_remote_templates(
    fixtures: Path, tmp_path: Path
) -> None:
    # A local GLY template cannot accommodate the extra atoms in this residue.
    # Exercise the actual subprocess without Meeko's unknown-residue lookup.
    pdb = _broken_pdb(fixtures, tmp_path)
    pdb.write_text(pdb.read_text().replace("XYZ", "GLY"))
    cfg = _cfg(fixtures)
    cfg.pdb = str(pdb)
    with pytest.raises(ReceptorTemplateMismatch) as exc:
        rp.prepare(cfg, out_dir=tmp_path / "rec")
    assert "A:271" in exc.value.details["stderr_tail"]
    assert "--delete-residue" in exc.value.hint


def test_the_recovery_the_hint_names_actually_works(
    fixtures: Path, tmp_path: Path
) -> None:
    """--delete-residue is the recovery the hint leads with; prove it recovers."""
    cfg = _cfg(fixtures, delete_residues=["A:271"])
    cfg.pdb = str(_broken_pdb(fixtures, tmp_path))
    prepared = rp.prepare(cfg, out_dir=tmp_path / "rec")
    assert prepared.atoms > 500


def test_missing_ccd_template_identifies_the_affected_residue(
    fixtures: Path, tmp_path: Path
) -> None:
    """Meeko 0.9 can fail while retrieving unknown templates even with -x."""
    cfg = _cfg(fixtures, delete_bad_res=True)
    pdb = _broken_pdb(fixtures, tmp_path)
    cmd = rp._build_command(rp.SCRIPT, cfg, pdb, tmp_path / "rec")
    assert "--delete_bad_res" in cmd
    proc = subprocess.CompletedProcess(
        cmd,
        1,
        "Residue name ZN templated from PDB CCD for A:300\n"
        "Residue name XYZ templated from PDB CCD for A:271\n"
        "Max retries reached. Could not download CIF file for XYZ.\n",
        "",
    )
    with pytest.raises(ReceptorTemplateMismatch) as exc:
        rp._raise_prep_failure(cmd, proc, pdb)
    assert exc.value.details["bad_residues"] == ["A:XYZ:271"]
    assert "--delete-residue" in exc.value.hint
    assert "--add-templates" in exc.value.hint


def test_residue_parsing_handles_meekos_dict_format() -> None:
    blob = "Input residues {'A:271': 'XYZ', 'B:15': 'LIG'} not in residue_templates"
    assert rp._residue_candidates(blob) == ["A:XYZ:271", "B:LIG:15"]


def test_residue_parsing_handles_triple_format() -> None:
    assert "A:LYS:271" in rp._residue_candidates("residue A:LYS:271 failed")


# --- CLI --------------------------------------------------------------------


def _flags(fixtures: Path, **over) -> list[str]:
    b = _box(fixtures)
    vals = {
        "--center-x": b["center"]["x"],
        "--center-y": b["center"]["y"],
        "--center-z": b["center"]["z"],
        "--size-x": b["size"]["x"],
        "--size-y": b["size"]["y"],
        "--size-z": b["size"]["z"],
    }
    vals.update(over)
    out = ["--pdb", str(fixtures / "receptor" / "pocket.pdb")]
    for k, v in vals.items():
        out += [k, str(v)]
    return out


def test_cli_without_box_is_exit_5(workdir: Path, fixtures: Path) -> None:
    res = run(
        "receptor",
        "prepare",
        "--pdb",
        str(fixtures / "receptor" / "pocket.pdb"),
        "--json",
    )
    assert res.exit_code == int(Exit.PRECONDITION)
    assert res.json["error"]["code"] == "BOX_REQUIRED"


def test_cli_prepare_then_cached(workdir: Path, fixtures: Path) -> None:
    first = run("receptor", "prepare", *_flags(fixtures), "--json")
    assert first.exit_code == 0
    assert first.json["status"] == "ok"
    assert first.json["result"]["atoms"] > 500
    assert any("dock run" in n["command"] for n in first.json["next"])

    second = run("receptor", "prepare", *_flags(fixtures), "--json")
    assert second.json["status"] == "noop"
    assert second.json["cache"]["hit"] is True


def test_cli_selection_reaches_meeko(workdir: Path, fixtures: Path) -> None:
    flags = _flags(fixtures)
    res = run("receptor", "prepare", *flags, "--chain", "A", "--json")
    assert res.exit_code == 0, res.stdout
    cleaned = Path(res.json["result"]["clean_pdb"])
    meta = json.loads((cleaned.parent / "meta.json").read_text())
    assert meta["structure_filter_version"] == rp.STRUCTURE_FILTER_VERSION
    assert meta["command"][meta["command"].index("--read_pdb") + 1] == str(cleaned)
    assert res.json["result"]["atoms"] > 500
    missing = run("receptor", "prepare", *flags, "--model", "2", "--json")
    assert missing.exit_code == int(Exit.INPUT_DATA), missing.stdout
    assert missing.json["error"]["details"]["model"] == 2
    unsupported = run("receptor", "prepare", *flags, "--flex-residue", "A:271", "--json")
    assert unsupported.exit_code == int(Exit.USAGE), unsupported.stdout
    assert unsupported.json["error"]["code"] == "UNKNOWN_OPTION"


def test_two_boxes_coexist_in_the_cache(workdir: Path, fixtures: Path) -> None:
    """Moving the box must not overwrite the previous preparation."""
    run("receptor", "prepare", *_flags(fixtures), "--json")
    run("receptor", "prepare", *_flags(fixtures, **{"--center-x": 16.0}), "--json")
    back = run("receptor", "prepare", *_flags(fixtures), "--json")
    assert back.json["status"] == "noop", "the first box was evicted"

    listed = run("receptor", "ls", "--json").json["result"]["receptors"]
    assert len({r["box_key"] for r in listed}) == 2


def test_cli_dry_run_writes_nothing(workdir: Path, fixtures: Path) -> None:
    before = sorted(str(p) for p in workdir.rglob("*"))
    res = run("receptor", "prepare", *_flags(fixtures), "--dry-run", "--json")
    assert res.json["result"]["dry_run"] is True
    assert sorted(str(p) for p in workdir.rglob("*")) == before


def test_status_reads_prepared_receptors_from_disk(workdir: Path, fixtures: Path) -> None:
    """A receptor prepared with flags is still prepared, config or not."""
    run("receptor", "prepare", *_flags(fixtures), "--json")
    stage = run("status", "--json").json["result"]["stages"]["receptor-prepare"]
    assert stage["state"] == "ready"
    assert stage["prepared"] == 1


def test_status_marks_receptor_stale_when_the_box_moves(
    workdir: Path, fixtures: Path
) -> None:
    run("receptor", "prepare", *_flags(fixtures), "--json")
    (workdir / "spolia.toml").write_text(
        f'schema_version = "1"\n'
        f'[receptor]\npdb = "{fixtures / "receptor" / "pocket.pdb"}"\n'
        f"[receptor.box]\n"
        f"center = {{ x = 99.0, y = 99.0, z = 99.0 }}\n"
        f"size = {{ x = 20.0, y = 20.0, z = 20.0 }}\n"
    )
    stage = run("status", "--json").json["result"]["stages"]["receptor-prepare"]
    assert stage["state"] == "stale"
    assert stage["reason"] == "box_changed"


def test_receptor_ls_is_empty_with_an_actionable_warning(workdir: Path) -> None:
    res = run("receptor", "ls", "--json")
    assert res.json["result"]["receptors"] == []
    warning = res.json["warnings"][0]
    assert warning["code"] == "NO_RECEPTORS"
    assert "Ask the human" in warning["hint"]


def test_timeout_bounds_the_external_receptor_prep(workdir: Path, fixtures: Path) -> None:
    """This stage is one external process, so --timeout can only bound it by
    handing the remaining budget to the subprocess. Checking a deadline after
    the call would report a timeout having already waited the whole run out --
    which is what happened: exit 0 after about 1.5 seconds."""
    import json as js
    import time

    from tests.cli_harness import run

    from spolia.core.exitcodes import Exit

    box = js.loads((fixtures / "receptor" / "pocket.box.json").read_text())
    argv = [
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
    ]
    started = time.monotonic()
    res = run(*argv, "--timeout", "0.001", "--json")
    elapsed = time.monotonic() - started
    assert res.exit_code == int(Exit.TIMEOUT), res.stdout
    assert res.json["error"]["code"] == "COMMAND_TIMEOUT"
    assert elapsed < 1.0, (
        f"the budget was not enforced on the subprocess ({elapsed:.2f}s)"
    )

    # Unlimited must still work.
    assert run(*argv, "--timeout", "0", "--json").exit_code == 0
