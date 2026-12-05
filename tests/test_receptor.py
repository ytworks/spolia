"""Receptor preparation: the box gate, caching, and the template-mismatch path.

Template mismatch is the most common real-world failure here, so its error must
carry a diagnosis an agent can act on -- and the recovery it names must
actually work, which is asserted rather than assumed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.cli_harness import run

from spolia.config.models import BoxConfig, ReceptorConfig
from spolia.core.errors import BoxRequired, InputUnreadable, ReceptorTemplateMismatch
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


# --- template mismatch ------------------------------------------------------


def test_unknown_residue_raises_template_mismatch(fixtures: Path, tmp_path: Path) -> None:
    cfg = _cfg(fixtures)
    cfg.pdb = str(_broken_pdb(fixtures, tmp_path))
    with pytest.raises(ReceptorTemplateMismatch) as exc:
        rp.prepare(cfg, out_dir=tmp_path / "rec")
    details = exc.value.details
    assert details["bad_residues"] == ["A:XYZ:271"]
    # Meeko's own advice is failure-specific and must be surfaced verbatim.
    assert details["meeko_recommendations"]
    assert any("delete_residues" in line for line in details["meeko_recommendations"])
    assert "A:XYZ:271" in exc.value.hint


def test_the_recovery_the_hint_names_actually_works(
    fixtures: Path, tmp_path: Path
) -> None:
    """--delete-residue is the recovery the hint leads with; prove it recovers."""
    cfg = _cfg(fixtures, delete_residues=["A:271"])
    cfg.pdb = str(_broken_pdb(fixtures, tmp_path))
    prepared = rp.prepare(cfg, out_dir=tmp_path / "rec")
    assert prepared.atoms > 500


def test_delete_bad_res_cannot_rescue_a_midchain_residue(
    fixtures: Path, tmp_path: Path
) -> None:
    """Meeko cannot delete a mid-chain residue, and the hint says so.

    This is why the hint does not lead with --delete-bad-res.
    """
    cfg = _cfg(fixtures, delete_bad_res=True)
    cfg.pdb = str(_broken_pdb(fixtures, tmp_path))
    with pytest.raises(ReceptorTemplateMismatch):
        rp.prepare(cfg, out_dir=tmp_path / "rec")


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
