"""Report building.

Every format must carry the caveats, because a report is where a misread score
does the most damage. And the SDF must have bonds: a coordinates-only SDF is
close to useless to a chemist, which is the bug these tests pin.
"""

from __future__ import annotations

import csv
import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from spolia.report import builders
from spolia.report.builders import CAVEATS, ReportInputs

pytestmark = pytest.mark.chem


def _inputs(sets: list[dict] | None = None) -> ReportInputs:
    return ReportInputs(
        sets=sets
        if sets is not None
        else [
            {
                "score": 25.4011,
                "score_per_fragment": 8.467,
                "terms": {"subpocket_coverage": 1.0, "overlap_penalty": 0.0},
                "geometry": {
                    "clashes": 0,
                    "min_centroid_dist": 7.1,
                    "subpockets": [1, 1, 2],
                },
                "feasible": True,
                "fragments": [
                    {
                        "fragment_id": "AAA-BBB-C",
                        "dock_key": "blake2b:1",
                        "mode_index": 0,
                        "inter": -5.39,
                        "ligand_efficiency": 0.539,
                        "heavy_atoms": 10,
                        "subpocket": 1,
                        "centroid": [1.0, 2.0, 3.0],
                        "smiles": "NC(=O)c1cccc(Cl)c1",
                    }
                ],
                "implied_linked": {
                    "heavy_atoms": 37,
                    "approx_mw": 492.0,
                    "exceeds_lead_like": True,
                },
            }
        ],
        search={
            "sampler": "bruteforce",
            "optimality": "proven",
            "trials": 4960,
            "space_size": 4960,
            "sampler_reason": "within budget",
        },
        space={"encoding": "canonical-pool", "space_size": 4960},
        subpockets={"method": "receptor", "count": 5, "occupied": 2},
        shortlist={"selected": 32, "poses_considered": 598},
        comparison=None,
        warnings=[{"code": "W", "message": "m", "hint": "h"}],
        receptor={"receptor_key": "blake2b:rk", "pdb": "/x/p.pdb"},
        library="default",
        spolia_version="0.1.0",
    )


@pytest.mark.parametrize("fmt", ["json", "md", "csv", "html"])
def test_every_text_format_states_the_caveats(fmt: str, tmp_path: Path) -> None:
    """The score invites misreading, so no format may omit the warning."""
    inputs = _inputs()
    path = tmp_path / f"report.{fmt}"
    {
        "json": builders.build_json,
        "md": builders.build_markdown,
        "csv": builders.build_csv,
        "html": builders.build_html,
    }[fmt](inputs, path, top_k=5)
    text = path.read_text()
    if fmt == "csv":
        # A CSV cannot carry prose, so it carries the derived flag instead.
        assert "implied_exceeds_lead_like" in text
        return
    assert "NOT a predicted binding affinity" in text
    assert "WITHIN THE SHORTLIST" in text
    assert "physiological pH" in text and "--no-neutralize" in text


def test_json_report_is_the_machine_artifact(tmp_path: Path) -> None:
    path = builders.build_json(_inputs(), tmp_path / "report.json", top_k=5)
    payload = json.loads(path.read_text())
    assert payload["search"]["optimality"] == "proven"
    assert payload["caveats"] == list(CAVEATS)
    assert len(payload["sets"]) == 1
    assert payload["sets"][0]["fragments"][0]["ligand_efficiency"] == 0.539


def test_csv_is_one_row_per_fragment(tmp_path: Path) -> None:
    path = builders.build_csv(_inputs(), tmp_path / "report.csv", top_k=5)
    rows = list(csv.DictReader(path.read_text().splitlines()))
    assert len(rows) == 1
    assert rows[0]["fragment_id"] == "AAA-BBB-C"
    assert rows[0]["ligand_efficiency"] == "0.539"
    assert rows[0]["implied_exceeds_lead_like"] == "True"


def test_markdown_warns_about_lead_like_size(tmp_path: Path) -> None:
    text = builders.build_markdown(_inputs(), tmp_path / "report.md", top_k=5).read_text()
    assert "Above lead-like size" in text
    assert "37 heavy" in text


def test_html_is_self_contained_and_theme_aware(tmp_path: Path) -> None:
    text = builders.build_html(_inputs(), tmp_path / "report.html", top_k=5).read_text()
    assert text.startswith("<!doctype html>")
    assert "prefers-color-scheme: dark" in text
    # No external *resources*: a shared report must render offline. An SVG
    # namespace URI is not a fetch, so the check is on linked resources.
    assert "src=" not in text
    assert 'href="http' not in text and "href='http" not in text
    assert "@import" not in text
    # The 2D structure is inlined, not linked.
    assert "<svg" in text


def test_html_degrades_without_images(tmp_path: Path) -> None:
    text = builders.build_html(
        _inputs(), tmp_path / "report.html", top_k=5, embed_images=False
    ).read_text()
    assert "<svg" not in text
    assert "AAA-BBB-C" in text


def test_html_escapes_untrusted_identifiers(tmp_path: Path) -> None:
    sets = _inputs().sets
    sets[0]["fragments"][0]["fragment_id"] = "<script>alert(1)</script>"
    sets[0]["fragments"][0].pop("smiles", None)
    text = builders.build_html(
        _inputs(sets), tmp_path / "report.html", top_k=5
    ).read_text()
    assert "<script>alert(1)</script>" not in text
    assert "&lt;script&gt;" in text


def test_empty_selection_produces_a_valid_but_empty_report(tmp_path: Path) -> None:
    path = builders.build_json(_inputs([]), tmp_path / "report.json", top_k=5)
    assert json.loads(path.read_text())["sets"] == []


# --- pose rebuilding --------------------------------------------------------


def test_coordinate_substitution_refuses_a_mismatch() -> None:
    from spolia.report.poses import substitute_coordinates

    pdbqt = (
        "ROOT\n"
        "ATOM      1  C   UNL     1       0.000   0.000   0.000  1.00  0.00    +0.0 C \n"
        "ENDROOT\nTORSDOF 0\n"
    )
    with pytest.raises(ValueError, match="scrambled"):
        substitute_coordinates(pdbqt, np.zeros((2, 3), dtype=np.float32))


def test_coordinate_substitution_writes_in_order() -> None:
    from spolia.report.poses import substitute_coordinates

    pdbqt = (
        "ROOT\n"
        "ATOM      1  C   UNL     1       0.000   0.000   0.000  1.00  0.00    +0.0 C \n"
        "ATOM      2  N   UNL     1       1.000   1.000   1.000  1.00  0.00    -0.1 N \n"
        "ENDROOT\nTORSDOF 0\n"
    )
    out = substitute_coordinates(
        pdbqt, np.array([[9.5, 8.25, 7.125], [1.5, 2.5, 3.5]], dtype=np.float32)
    )
    lines = [x for x in out.splitlines() if x.startswith("ATOM")]
    assert lines[0][30:54] == "   9.500   8.250   7.125"
    assert lines[1][30:54] == "   1.500   2.500   3.500"
    # Everything outside the coordinate columns is preserved.
    assert lines[0].endswith(" C ")


def test_complex_chains_elements_and_pymol_agree(tmp_path: Path) -> None:
    from spolia.cli.export_cmd import _pymol_script

    receptor = tmp_path / "receptor.pdbqt"
    receptor.write_text(
        "ATOM      1  CA  PHE A   1       1.000   0.000   0.000  1.00  0.00    +0.0 A\n"
        "ATOM      2  O   PHE A   1       2.000   0.000   0.000  1.00  0.00    -0.1 OA\n"
        "HETATM    3 ZN    ZN C   2       3.000   0.000   0.000  1.00  0.00    +2.0 Zn\n"
    )
    poses = [{"elements": ["Cl"], "coords": [(1, 2, 3)]}] * 2
    path = builders.build_complex_pdb(
        tmp_path / "complex.pdb", receptor_pdbqt=receptor, poses=poses
    )
    atoms = [
        line
        for line in path.read_text().splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]
    assert [a[21] for a in atoms] == ["A", "A", "C", "B", "D"]
    assert [a[76:78] for a in atoms] == [" C", " O", "ZN", "CL", "CL"]
    assert [int(a[6:11]) for a in atoms] == [1, 2, 3, 4, 5]
    assert atoms[2].startswith("HETATM")
    _, chains = builders.complex_layout(receptor, poses)
    script = _pymol_script({"fragments": poses}, 1, chains)
    assert "select frag1, resn LIG and chain B" in script
    assert "select frag2, resn LIG and chain D" in script


@pytest.mark.parametrize(("n_fragments", "n_atoms"), [(62, 1), (1, 99_999)])
def test_complex_rejects_pdb_overflows_before_writing(
    tmp_path: Path, n_fragments: int, n_atoms: int
) -> None:
    from spolia.core.errors import InputFormatInvalid

    receptor = tmp_path / "receptor.pdbqt"
    receptor.write_text(
        "ATOM      1  CA  PHE A   1       1.000   0.000   0.000  1.00  0.00    +0.0 C\n"
    )
    target = tmp_path / "complex.pdb"
    with pytest.raises(InputFormatInvalid, match="limits"):
        builders.build_complex_pdb(
            target,
            receptor_pdbqt=receptor,
            poses=[{"coords": [(0, 0, 0)] * n_atoms}] * n_fragments,
        )
    assert not target.exists()


# --- CLI, from the recorded cache -------------------------------------------


@pytest.fixture
def selected(workdir: Path, fixtures: Path) -> dict[str, str]:
    """A workdir with poses, a receptor and a completed selection."""
    from tests.cli_harness import rekey_pose_cache, run

    cache = fixtures / "cache" / "poses.sqlite"
    if not cache.is_file():
        pytest.skip("recorded pose cache fixture is absent")
    (workdir / "db").mkdir(parents=True, exist_ok=True)
    shutil.copy2(cache, workdir / "db" / "spolia.sqlite")

    box = json.loads((fixtures / "receptor" / "pocket.box.json").read_text())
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
    # Selection is scoped to a library: the manifest is what says which
    # fragments the caller is asking about.
    run(
        "library",
        "import",
        "--input",
        str(fixtures / "library" / "fragments40.smi"),
        "--json",
    )
    rekey_pose_cache(workdir)
    res = run("select", "run", "--set-size", "3", "--per-subpocket", "8", "--json")
    assert res.exit_code == 0, res.stdout
    con = sqlite3.connect(cache)
    try:
        rk, bk = con.execute("SELECT receptor_key, box_key FROM docks LIMIT 1").fetchone()
    finally:
        con.close()
    return {"receptor_key": rk, "box_key": bk}


def test_report_build_writes_the_text_formats(
    workdir: Path, fixtures: Path, selected: dict[str, str]
) -> None:
    from tests.cli_harness import run

    res = run(
        "report",
        "build",
        "--format",
        "json",
        "--format",
        "md",
        "--format",
        "csv",
        "--format",
        "html",
        "--json",
    )
    assert res.exit_code == 0, res.stdout
    written = {Path(p).name for p in res.json["result"]["written"]}
    assert written == {"report.json", "report.md", "report.csv", "report.html"}
    out = Path(res.json["result"]["out_dir"])
    assert json.loads((out / "report.json").read_text())["sets"]
    assert "NOT a predicted binding affinity" in (out / "report.html").read_text()


def test_report_before_selection_is_a_precondition_error(
    workdir: Path, fixtures: Path
) -> None:
    from tests.cli_harness import run

    from spolia.core.exitcodes import Exit

    res = run("report", "build", "--json")
    assert res.exit_code == int(Exit.PRECONDITION)
    assert "spolia select run" in res.json["error"]["hint"]


def test_report_replays_the_selection_warnings(
    workdir: Path, fixtures: Path, selected: dict[str, str]
) -> None:
    """A reader of the report must see what the search could not prove."""
    from tests.cli_harness import run

    # Create a genuine warning even when the cavity supports exclusive sets.
    picked = run(
        "select",
        "run",
        "--sampler",
        "random",
        "--trials",
        "200",
        "--per-subpocket",
        "8",
        "--json",
    )
    assert picked.exit_code == 0, picked.stdout
    key = picked.json["cache"]["key"]
    res = run("report", "build", "--select-key", key, "--format", "json", "--json")
    codes = {w["code"] for w in res.json["warnings"]}
    assert "OPTUNA_NOT_EXHAUSTIVE" in codes


def test_report_dry_run_writes_nothing(
    workdir: Path, fixtures: Path, selected: dict[str, str]
) -> None:
    from tests.cli_harness import run

    before = sorted(str(p) for p in workdir.rglob("*"))
    res = run("report", "build", "--format", "json", "--dry-run", "--json")
    assert res.json["result"]["dry_run"] is True
    assert sorted(str(p) for p in workdir.rglob("*")) == before


def test_sdf_has_bonds_not_just_coordinates(
    workdir: Path, fixtures: Path, selected: dict[str, str]
) -> None:
    """A coordinates-only SDF is nearly useless; connectivity is the point.

    Needs the cached ligand PDBQTs, so the library is prepared first.
    """
    from rdkit import Chem, RDLogger
    from tests.cli_harness import rekey_pose_cache, run

    RDLogger.DisableLog("rdApp.*")
    imported = run(
        "library",
        "import",
        "--input",
        str(fixtures / "library" / "fragments40.smi"),
        "--json",
    )
    assert imported.exit_code == 0
    assert run("library", "prepare", "--jobs", "1", "--json").exit_code == 0
    rekey_pose_cache(workdir)

    res = run("report", "build", "--format", "sdf", "--json")
    assert res.exit_code == 0, res.stdout
    sdf = Path(res.json["result"]["written"][0])
    assert sdf.name == "best_set.sdf"

    mols = list(Chem.SDMolSupplier(str(sdf), removeHs=False))
    assert mols and all(m is not None for m in mols)
    for mol in mols:
        assert mol.GetNumBonds() > 0, "the SDF has no connectivity"
        assert mol.GetConformer().Is3D()
        assert mol.HasProp("inter_kcal_per_mol")
        # A bonded molecule round-trips to a single connected SMILES.
        assert "." not in Chem.MolToSmiles(Chem.RemoveHs(mol))


def test_complex_pdb_holds_receptor_and_fragments(
    workdir: Path, fixtures: Path, selected: dict[str, str]
) -> None:
    from tests.cli_harness import rekey_pose_cache, run

    run(
        "library",
        "import",
        "--input",
        str(fixtures / "library" / "fragments40.smi"),
        "--json",
    )
    run("library", "prepare", "--jobs", "1", "--json")
    rekey_pose_cache(workdir)
    res = run("report", "build", "--format", "pdb-complex", "--json")
    assert res.exit_code == 0, res.stdout
    pdb = Path(res.json["result"]["written"][0])
    text = pdb.read_text()
    assert text.count("ATOM  ") > 500, "the receptor is missing"
    assert "HETATM" in text, "the fragments are missing"
    assert "LIG" in text
    # Each fragment is its own chain so they can be coloured separately.
    chains = {line[21] for line in text.splitlines() if line.startswith("HETATM")}
    assert len(chains) >= 2
    assert chains.isdisjoint(
        {line[21] for line in text.splitlines() if line.startswith("ATOM")}
    )
    pml = run("select", "export", "--rank", "1", "--format", "pymol", "--json")
    assert pml.exit_code == 0, pml.stdout
    script = Path(pml.json["result"]["out"]).read_text()
    assert all(f"resn LIG and chain {chain}" in script for chain in chains)
    assert "NOT a predicted affinity" in text


def test_report_describes_the_set_the_run_just_selected(
    workdir: Path, fixtures: Path, selected: dict[str, str]
) -> None:
    """With a cached selection, "newest sets.json on disk" is not "the set this
    run chose": re-running at an earlier set size returns 2 fragments from the
    cache while the report still described the 3-fragment sets written later."""
    import json as js

    from tests.cli_harness import run

    def run_slice(set_size: int) -> dict[str, object]:
        config = workdir / f"k{set_size}.json"
        config.write_text(
            js.dumps(
                {
                    "schema_version": "1",
                    "select": {"set_size": set_size, "per_subpocket": 8},
                    "report": {"format": ["json"]},
                }
            )
        )
        res = run(
            "run",
            "--config",
            str(config),
            "--from",
            "select",
            "--to",
            "report",
            "--json",
        )
        assert res.exit_code == 0, res.stdout
        stages = {s["stage"]: s for s in res.json["result"]["stages"]}
        report = js.loads(Path(stages["report"]["result"]["written"][0]).read_text())
        return {
            "selected": stages["select"]["result"]["best"]["fragments"],
            "reported": report["sets"][0]["fragments"],
        }

    import os

    first = run_slice(2)
    second = run_slice(3)
    assert len(first["selected"]) == 2 and len(second["selected"]) == 3, (
        "the fixture must support both sizes or the test cannot tell them apart"
    )

    # Make "newest on disk" unambiguously the wrong answer: in-process runs
    # can finish inside one mtime tick, which would let the old behaviour pass
    # by luck.
    newest = max(
        (workdir / "results" / "select").glob("*/sets.json"),
        key=lambda p: len(js.loads(p.read_text())["sets"][0]["fragments"]),
    )
    future = newest.stat().st_mtime + 60
    os.utime(newest, (future, future))

    again = run_slice(2)
    assert len(again["selected"]) == 2  # type: ignore[arg-type]
    assert len(again["reported"]) == 2, (
        "the report must describe this run's selection, not the newest file"
    )
    assert [f["fragment_id"] for f in again["reported"]] == [  # type: ignore[index]
        f["fragment_id"]
        for f in again["selected"]  # type: ignore[index]
    ]


def test_the_suggested_report_command_describes_this_selection(
    workdir: Path, fixtures: Path, selected: dict[str, str]
) -> None:
    """Following the suggestion after ``select run`` must report the selection
    that run produced. It reported the newest sets.json instead, so selecting
    at 2 fragments after 3 described the 3-fragment sets."""
    import json as js

    from tests.cli_harness import run

    def select(set_size: int) -> object:
        res = run(
            "select",
            "run",
            "--set-size",
            str(set_size),
            "--per-subpocket",
            "8",
            "--json",
        )
        assert res.exit_code == 0, res.stdout
        return res

    select(3)
    last = select(2)
    assert len(last.json["result"]["best"]["fragments"]) == 2

    # The suggestion names the selection it is about.
    suggested = [c["command"] for c in last.json["next"]]
    build = next(c for c in suggested if c.startswith("spolia report build"))
    assert "--select-key" in build, suggested
    res = run(*build.split()[1:])
    assert res.exit_code == 0, res.stdout
    report = js.loads(Path(res.json["result"]["written"][0]).read_text())
    assert len(report["sets"][0]["fragments"]) == 2

    # And a bare `report build` describes what this configuration implies,
    # not whichever file is newest.
    bare = run("report", "build", "--format", "json", "--json")
    assert bare.exit_code == 0, bare.stdout
    bare_report = js.loads(Path(bare.json["result"]["written"][0]).read_text())
    assert len(bare_report["sets"][0]["fragments"]) == 2


def test_the_manifest_records_the_selection_actually_described(
    workdir: Path, fixtures: Path, selected: dict[str, str]
) -> None:
    """Recording the *requested* key let a report built from a fallback claim
    to describe the current selection, and ``status`` then called that wrong
    report ready. The manifest records where the sets came from."""
    import json as js

    from tests.cli_harness import run

    def select(set_size: int) -> str:
        res = run(
            "select",
            "run",
            "--set-size",
            str(set_size),
            "--per-subpocket",
            "8",
            "--json",
        )
        assert res.exit_code == 0, res.stdout
        return str(res.json["cache"]["key"])

    two = select(2)

    # Change the configuration to a selection that has not been run (the
    # fixture already selected at 3), then report: the only sets available are
    # earlier ones, and the manifest must say which it used rather than
    # claiming the current key.
    (workdir / "spolia.toml").write_text(
        '[select]\nset_size = 4\nper_subpocket = 8\n\n[report]\nformat = ["json"]\n'
    )
    res = run("report", "build", "--json")
    assert res.exit_code == 0, res.stdout
    manifest = js.loads(
        (Path(res.json["result"]["out_dir"]) / "report.manifest.json").read_text()
    )
    from spolia.core.hashing import short

    # The key of the sets actually read, in the same shortened form the
    # directory and the suggested --select-key use.
    assert manifest["select_key"] == short(two)
    assert manifest["select_key"] == Path(manifest["sets_file"]).parent.name
    assert res.json["result"]["select_key"] == manifest["select_key"]
    assert any(
        w["code"] == "REPORT_NOT_CURRENT_SELECTION" for w in res.json["warnings"]
    ), res.json["warnings"]

    # status must not accept that report for the 4-fragment configuration.
    status = run("status", "--json")
    assert status.json["result"]["stages"]["report"]["state"] != "ready"

    # The short key the select stage suggests is the form the manifest uses,
    # so a report built as suggested is accepted.
    (workdir / "spolia.toml").write_text(
        '[select]\nset_size = 2\nper_subpocket = 8\n\n[report]\nformat = ["json"]\n'
    )
    assert run("report", "build", "--json").exit_code == 0
    assert run("status", "--json").json["result"]["stages"]["report"]["state"] == "ready"


def test_an_older_selection_without_a_library_field_keeps_the_right_name(
    workdir: Path, fixtures: Path, selected: dict[str, str]
) -> None:
    """A workdir carried over from before the library name was recorded has no
    such field in sets.json.

    When the stored selection is the one this configuration would produce, the
    configuration can supply the name. When it is some other old key, nothing
    establishes it -- and inventing one reported a selection over
    'chosen_library' as 'default', with the SMILES read from the wrong
    manifest. Then it says so instead."""
    import json as js

    from tests.cli_harness import run

    assert (
        run(
            "library",
            "import",
            "--input",
            str(fixtures / "library" / "fragments40.smi"),
            "--name",
            "chosen_library",
            "--json",
        ).exit_code
        == 0
    )
    (workdir / "spolia.toml").write_text(
        '[dock]\nlibrary = "chosen_library"\n\n'
        "[select]\nset_size = 3\nper_subpocket = 8\n\n"
        '[report]\nformat = ["json"]\n'
    )
    chosen = run("select", "run", "--json")
    assert chosen.exit_code == 0, chosen.stdout
    sets_file = Path(chosen.json["artifacts"][0]["path"])

    # Make it look like a selection written before the field existed.
    payload = js.loads(sets_file.read_text())
    assert payload.pop("library") == "chosen_library"
    sets_file.write_text(js.dumps(payload))

    same = run("report", "build", "--json")
    assert same.exit_code == 0, same.stdout
    assert same.json["result"]["library"] == "chosen_library"

    # A different configuration, reading that same old selection by key:
    # there is nothing to establish the library from, so it is not guessed.
    (workdir / "spolia.toml").write_text(
        '[select]\nset_size = 3\nper_subpocket = 8\n\n[report]\nformat = ["json"]\n'
    )
    other = run("report", "build", "--select-key", sets_file.parent.name, "--json")
    assert other.exit_code == 0, other.stdout
    assert other.json["result"]["library"] is None, other.json["result"]
    assert any(
        w["code"] == "SELECTION_LIBRARY_UNKNOWN" for w in other.json["warnings"]
    ), other.json["warnings"]
    report = js.loads(Path(other.json["result"]["written"][0]).read_text())
    assert all(
        "smiles" not in frag for entry in report["sets"] for frag in entry["fragments"]
    ), "SMILES must not be read from a manifest that may be the wrong one"
