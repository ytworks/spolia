"""Standardization, filtering and import.

Golden InChIKeys are asserted per input: standardization output *is* a
fragment's identity, so a silent change to it would silently re-key every
library.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from spolia.chem import filters, manifest, readers
from spolia.chem.importer import run_import
from spolia.chem.standardize import standardize
from spolia.config.models import LibraryImportConfig

pytestmark = pytest.mark.chem

# (input SMILES, expected standardized SMILES, expected InChIKey)
GOLDEN = [
    ("c1ccc2[nH]ccc2c1", "c1ccc2[nH]ccc2c1", "SIKJAQJRHWYJAI-UHFFFAOYSA-N"),
    ("Cc1ccc(N)cc1.Cl", "Cc1ccc(N)cc1", "RZXMPPFPUUCRFN-UHFFFAOYSA-N"),
    ("C[NH2+]Cc1ccccc1", "CNCc1ccccc1", "RIWRFSMVIUAEBX-UHFFFAOYSA-N"),
    ("CC(=O)[O-].[Na+]", "CC(=O)O", "QTBSBXVTEAMEQO-UHFFFAOYSA-N"),
]


@pytest.mark.parametrize("raw,smiles,inchikey", GOLDEN, ids=[g[0] for g in GOLDEN])
def test_standardization_is_stable(raw: str, smiles: str, inchikey: str) -> None:
    std = standardize(raw)
    assert std is not None
    assert std.smiles == smiles
    assert std.inchikey == inchikey


def test_unparseable_smiles_returns_none() -> None:
    assert standardize("this_is_not_a_smiles") is None


def test_largest_fragment_survives_desalting() -> None:
    std = standardize("c1ccccc1.OC(=O)c1ccccc1")
    assert std is not None and std.smiles == "O=C(O)c1ccccc1"


def test_skeleton_inchikey_is_the_first_block() -> None:
    std = standardize("c1ccc2[nH]ccc2c1")
    assert std is not None
    assert std.skeleton_inchikey == "SIKJAQJRHWYJAI"


def test_explicit_hydrogens_do_not_leak_into_smiles(fixtures: Path) -> None:
    """An SD file carries explicit Hs; identity must be the 2D form."""
    records = list(readers.read(fixtures / "library" / "five.sdf"))
    assert records
    for rec in records:
        from spolia.chem.standardize import standardize_mol

        std = standardize_mol(rec.mol)
        assert std is not None
        assert "[H]" not in std.smiles


def test_sdf_and_smi_fixtures_agree(fixtures: Path) -> None:
    """The same molecules via two readers must produce identical identities."""
    cfg_smi = LibraryImportConfig(input=[str(fixtures / "library" / "five.smi")])
    cfg_sdf = LibraryImportConfig(input=[str(fixtures / "library" / "five.sdf")])
    smi = {e.fragment_id: e.smiles for e in run_import(cfg_smi).kept}
    sdf = {e.fragment_id: e.smiles for e in run_import(cfg_sdf).kept}
    assert smi == sdf


# --- filters ---------------------------------------------------------------

FILTER_CASES = [
    ("c1ccc2[nH]ccc2c1", None),
    ("CO", "heavy_atoms_min"),
    ("CCCCCCCCCCCCCCCCCC(=O)O", "logp_max"),
    ("OCC(O)C(O)C(O)C(O)CO", "hbd_max"),
    ("[Fe]", "elements"),
]


@pytest.mark.parametrize(
    "smiles,expected", FILTER_CASES, ids=[c[0] for c in FILTER_CASES]
)
def test_rule_of_three_attribution(smiles: str, expected: str | None) -> None:
    std = standardize(smiles)
    assert std is not None
    props = filters.compute_props(std.mol)
    assert filters.check(std.mol, props, LibraryImportConfig()) == expected


def test_rule_of_three_can_be_disabled() -> None:
    std = standardize("CCCCCCCCCCCCCCCCCC(=O)O")
    assert std is not None
    props = filters.compute_props(std.mol)
    cfg = LibraryImportConfig(rule_of_three=False, heavy_atoms_max=40)
    assert filters.check(std.mol, props, cfg) is None


def test_explicit_hydrogens_do_not_trip_the_element_filter() -> None:
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccc2[nH]ccc2c1"))
    props = filters.compute_props(mol)
    assert filters.check(mol, props, LibraryImportConfig()) is None


def test_attrition_reports_per_rule_counts() -> None:
    att = filters.Attrition()
    for rule in ("mw_max", "logp_max", "logp_max"):
        att.record(rule)
    assert att.to_dict() == {"mw_max": 1, "logp_max": 2}
    assert att.worst_rule() == "logp_max"
    assert att.total == 3


# --- import ----------------------------------------------------------------


def test_import_counts_every_disposition(fixtures: Path) -> None:
    cfg = LibraryImportConfig(input=[str(fixtures / "library" / "five.smi")])
    result = run_import(cfg)
    c = result.counts
    assert c["read"] == 5
    assert c["parse_failed"] == 1
    assert c["kept"] == 3
    # Every input is accounted for exactly once.
    assert c["kept"] + c["parse_failed"] + c["filtered_out"] + c["deduped"] == c["read"]


def test_import_dedupes_by_inchikey(tmp_path: Path) -> None:
    src = tmp_path / "dupes.smi"
    src.write_text("c1ccc2[nH]ccc2c1 A\nc1cc2ccccc2[nH]1 B\nCc1ccc(N)cc1 C\n")
    result = run_import(LibraryImportConfig(input=[str(src)]))
    assert result.counts["deduped"] == 1
    assert result.counts["kept"] == 2


def test_import_dedupe_can_be_disabled(tmp_path: Path) -> None:
    src = tmp_path / "dupes.smi"
    src.write_text("c1ccc2[nH]ccc2c1 A\nc1cc2ccccc2[nH]1 B\n")
    result = run_import(LibraryImportConfig(input=[str(src)], dedupe_by="none"))
    assert result.counts["kept"] == 2


def test_import_raises_when_everything_is_filtered(tmp_path: Path) -> None:
    from spolia.core.errors import NoFragmentsKept

    src = tmp_path / "all_bad.smi"
    src.write_text("CO A\nC B\n")
    with pytest.raises(NoFragmentsKept) as exc:
        run_import(LibraryImportConfig(input=[str(src)]))
    assert exc.value.details["dominant_rule"] == "heavy_atoms_min"
    assert "--heavy-atoms" in exc.value.hint or "heavy_atoms" in exc.value.hint


def test_import_key_tracks_contents_not_path(tmp_path: Path) -> None:
    from spolia.chem.importer import key_for

    a, b = tmp_path / "a.smi", tmp_path / "b.smi"
    a.write_text("c1ccc2[nH]ccc2c1 X\n")
    b.write_text("c1ccc2[nH]ccc2c1 X\n")
    cfg_a = LibraryImportConfig(input=[str(a)])
    cfg_b = LibraryImportConfig(input=[str(b)])
    assert key_for(cfg_a, [a])[0] == key_for(cfg_b, [b])[0]
    b.write_text("Cc1ccc(N)cc1 Y\n")
    assert key_for(cfg_a, [a])[0] != key_for(cfg_b, [b])[0]


def test_import_key_changes_with_a_filter(tmp_path: Path) -> None:
    from spolia.chem.importer import key_for

    src = tmp_path / "a.smi"
    src.write_text("c1ccc2[nH]ccc2c1 X\n")
    strict = LibraryImportConfig(input=[str(src)], logp_max=3.0)
    loose = LibraryImportConfig(input=[str(src)], logp_max=7.0)
    assert key_for(strict, [src])[0] != key_for(loose, [src])[0]


def test_sample_is_reproducible(tmp_path: Path) -> None:
    src = tmp_path / "many.smi"
    src.write_text(
        "\n".join(
            f"{s} ID{i}"
            for i, s in enumerate(
                ["c1ccc2[nH]ccc2c1", "Cc1ccc(N)cc1", "CNCc1ccccc1", "c1ccncc1C(N)=O"]
            )
        )
    )
    cfg = LibraryImportConfig(input=[str(src)], sample=2)
    first = [e.fragment_id for e in run_import(cfg, seed=7).kept]
    second = [e.fragment_id for e in run_import(cfg, seed=7).kept]
    assert first == second and len(first) == 2
    other = [e.fragment_id for e in run_import(cfg, seed=99).kept]
    assert len(other) == 2


# --- readers ---------------------------------------------------------------


@pytest.mark.parametrize(
    "filename,expected",
    [("x.sdf", "sdf"), ("x.sdf.gz", "sdf-gz"), ("x.csv", "smiles-csv"), ("x.smi", "smi")],
)
def test_sniff_format_from_extension(
    tmp_path: Path, filename: str, expected: str
) -> None:
    p = tmp_path / filename
    p.write_bytes(b"")
    assert readers.sniff_format(p) == expected


def test_csv_without_a_smiles_column_names_the_columns(tmp_path: Path) -> None:
    from spolia.core.errors import InputFormatInvalid

    p = tmp_path / "bad.csv"
    p.write_text("id,structure\n1,CCO\n")
    with pytest.raises(InputFormatInvalid) as exc:
        list(readers.read(p))
    assert "structure" in exc.value.details["columns"]
    assert "--smiles-column" in exc.value.hint


def test_csv_reader_picks_up_ids(tmp_path: Path) -> None:
    p = tmp_path / "ok.csv"
    p.write_text("idnumber,smiles\nZ123,c1ccc2[nH]ccc2c1\n")
    recs = list(readers.read(p))
    assert [(r.source_id, r.smiles) for r in recs] == [("Z123", "c1ccc2[nH]ccc2c1")]


def test_manifest_round_trip(tmp_path: Path) -> None:
    entries = [
        manifest.Entry(
            fragment_id="AAA-BBB-C", source_id="Z1", smiles="CCO", mw=46.07, heavy_atoms=3
        )
    ]
    path = tmp_path / "manifest.csv"
    assert manifest.write_manifest(path, entries) == 1
    back = list(manifest.read_manifest(path))
    assert back[0].fragment_id == "AAA-BBB-C"
    assert back[0].smiles == "CCO"
    assert back[0].heavy_atoms == 3
    assert manifest.count_manifest(path) == 1
