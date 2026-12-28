"""Standardization, filtering and import.

Golden InChIKeys are asserted per input: standardization output *is* a
fragment's identity, so a silent change to it would silently re-key every
library.
"""

from __future__ import annotations

import gzip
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


@pytest.mark.parametrize(
    ("filename", "fmt"),
    [("catalog.sdf", "sdf-gz"), ("catalog.bin", "auto"), ("catalog.sdf.gz", "auto")],
)
def test_gzip_reader_respects_format_and_detection(
    tmp_path: Path, fixtures: Path, filename: str, fmt: str
) -> None:
    source = fixtures / "library" / "five.sdf"
    path = tmp_path / filename
    path.write_bytes(gzip.compress(source.read_bytes()))
    records = list(readers.read(path, fmt=fmt))
    assert [r.source_id for r in records] == [r.source_id for r in readers.read(source)]
    assert all(r.mol is not None for r in records)


def test_invalid_gzip_raises_input_error(fixtures: Path) -> None:
    from spolia.core.errors import InputFormatInvalid

    with pytest.raises(InputFormatInvalid, match="decompress"):
        list(readers.read(fixtures / "library" / "five.sdf", fmt="sdf-gz"))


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
    assert result.counts["unique_fragments"] == 1
    assert [entry.source_id for entry in result.kept] == ["A", "B"]


def test_ambiguous_manifest_identity_is_rejected() -> None:
    from spolia.core.errors import InputFormatInvalid

    rows = [
        manifest.Entry(fragment_id="same", source_id="catalog-A", smiles="CCO"),
        manifest.Entry(fragment_id="same", source_id="catalog-B", smiles="COC"),
    ]
    with pytest.raises(InputFormatInvalid) as exc:
        manifest.work_entries(rows)
    assert exc.value.details["source_ids"] == ["catalog-A", "catalog-B"]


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


# --- conformers and pdbqt --------------------------------------------------

PREPARABLE = [
    "c1ccc2[nH]ccc2c1",
    "Cc1ccc(N)cc1",
    "CNCc1ccccc1",
    "c1ccncc1C(N)=O",
    "OB(O)c1ccccc1",
    "C1CC1S(=O)(=O)N",
    "Fc1ccc(cc1)C#N",
    "O=C(O)c1ccc(Cl)cc1",
    "CC1=NOC(C)=C1Br",
]


@pytest.mark.parametrize("smiles", PREPARABLE)
def test_fragments_embed_and_write_pdbqt(smiles: str) -> None:
    from spolia.chem.conformers import embed
    from spolia.chem.pdbqt import to_pdbqt

    std = standardize(smiles)
    assert std is not None
    mol = embed(std.mol, inchikey=std.inchikey)
    assert mol.GetConformer().Is3D()
    text = to_pdbqt(mol)
    assert text.startswith("REMARK") or "ROOT" in text
    assert "TORSDOF" in text


def test_pdbqt_generation_is_byte_deterministic() -> None:
    """Same input, same seed, identical bytes -- the reproducibility claim."""
    from spolia.chem.conformers import embed
    from spolia.chem.pdbqt import to_pdbqt

    std = standardize("CNCc1ccccc1")
    assert std is not None
    first = to_pdbqt(embed(std.mol, inchikey=std.inchikey))
    second = to_pdbqt(embed(std.mol, inchikey=std.inchikey))
    assert first == second


def test_embedding_seed_is_derived_from_content_not_order() -> None:
    """Resharding or reordering a library must not change any geometry."""
    from spolia.core.hashing import derive_seed

    a = derive_seed("etkdg.v1", "SIKJAQJRHWYJAI-UHFFFAOYSA-N", 3)
    b = derive_seed("etkdg.v1", "SIKJAQJRHWYJAI-UHFFFAOYSA-N", 3)
    c = derive_seed("etkdg.v1", "RZXMPPFPUUCRFN-UHFFFAOYSA-N", 3)
    assert a == b != c


@pytest.mark.parametrize("n", range(200))
def test_derived_seeds_fit_a_signed_32_bit_int(n: int) -> None:
    """RDKit's randomSeed and Vina's seed are both signed ints."""
    from spolia.core.hashing import derive_seed

    assert 0 <= derive_seed("probe", n) < 2**31


def test_torsion_count_reads_torsdof() -> None:
    from spolia.chem.pdbqt import count_torsions

    assert count_torsions("ROOT\nATOM\nENDROOT\nTORSDOF 4\n") == 4


def test_unparseable_smiles_fails_the_worker_not_the_pool() -> None:
    from spolia.chem.preparer import Task, prepare_one

    task = Task(
        fragment_id="BAD",
        smiles="not_a_smiles",
        ligand_key="blake2b:00",
        out_path="/tmp/should-not-be-written.pdbqt",
        embed_params={},
        pdbqt_params={},
    )
    result = prepare_one(task)
    assert hasattr(result, "error")
    assert result.stage == "standardize"
    assert not Path("/tmp/should-not-be-written.pdbqt").exists()


@pytest.mark.parametrize(
    "jobs,n_tasks,expected", [(128, 3, 3), (4, 100, 4), (0, 10, 1), (8, 0, 0)]
)
def test_effective_workers_never_exceeds_the_work(
    jobs: int, n_tasks: int, expected: int
) -> None:
    from spolia.chem.preparer import effective_workers

    assert effective_workers(jobs, n_tasks) == expected


def test_prepare_keeps_the_protonation_the_import_chose(tmp_path: Path) -> None:
    """``--no-neutralize`` is a statement about which species to dock.

    ``prepare`` re-ran the default standardization, so the charged molecule's
    fragment id ended up pointing at the neutral molecule's PDBQT -- the
    opposite of what was asked for, with no error anywhere."""
    from spolia.chem.preparer import Task, prepare_one
    from spolia.chem.standardize import standardize

    charged = "[NH3+]c1ccc(Cl)cc1"
    kept = standardize(charged, desalt=False, neutralize=False, normalize=False)
    assert kept is not None
    assert "+" in kept.smiles, "the fixture must really be charged"
    # What the old code did, for contrast: the default pipeline neutralizes.
    assert "+" not in standardize(charged).smiles  # type: ignore[union-attr]

    out = tmp_path / "lig.pdbqt"
    result = prepare_one(
        Task(
            fragment_id=kept.inchikey,
            smiles=kept.smiles,
            ligand_key="blake2b:deadbeefdeadbeef",
            out_path=str(out),
            embed_params={},
            pdbqt_params={},
        )
    )
    assert getattr(result, "path", None) == str(out), result
    text = out.read_text()
    remark = next(
        (ln for ln in text.splitlines() if "SMILES" in ln and "REMARK" in ln), ""
    )
    assert "+" in remark, f"the prepared ligand lost its charge: {remark!r}"


def test_import_key_covers_what_changes_which_molecules_are_read(
    tmp_path: Path,
) -> None:
    """A key over the file digest and the filters was not enough: the column
    the SMILES are read from, and the sampling seed, change which molecules
    end up in the manifest, so they have to change the key too."""
    from spolia.chem.importer import key_for
    from spolia.config.models import LibraryImportConfig

    src = tmp_path / "two_columns.csv"
    src.write_text("primary,alternate\nc1ccccc1,CCO\nc1ccncc1,CCN\n")

    first = LibraryImportConfig(format="smiles-csv", smiles_column="primary")
    second = LibraryImportConfig(format="smiles-csv", smiles_column="alternate")
    assert key_for(first, [src])[0] != key_for(second, [src])[0]

    by_id = LibraryImportConfig(format="smiles-csv", id_column="primary")
    assert key_for(first, [src])[0] != key_for(by_id, [src])[0]

    # Under --max-records the order of the inputs decides which molecules are
    # read at all, so it has to be in the key; for a full read it cannot
    # change the outcome and must not be.
    a = tmp_path / "a.smi"
    a.write_text("c1ccccc1 A\n")
    b = tmp_path / "b.smi"
    b.write_text("CCO B\n")
    full = LibraryImportConfig(format="smi")
    capped = LibraryImportConfig(format="smi", max_records=1)
    assert key_for(full, [a, b])[0] == key_for(full, [b, a])[0]
    assert key_for(capped, [a, b])[0] != key_for(capped, [b, a])[0]

    # The seed only decides anything when --sample is in play, and then it
    # decides which molecules survive.
    sampled = LibraryImportConfig(format="smiles-csv", sample=1)
    assert key_for(sampled, [src], seed=1)[0] != key_for(sampled, [src], seed=2)[0]
    assert key_for(first, [src], seed=1)[0] == key_for(first, [src], seed=2)[0]


def test_sample_does_not_depend_on_the_order_the_inputs_were_listed(
    tmp_path: Path,
) -> None:
    """``random.sample`` walks the sequence it is given, so listing A then B
    and B then A picked different molecules under the same cache key -- the
    second run then reused the first one's manifest."""
    from spolia.chem.importer import run_import
    from spolia.config.models import LibraryImportConfig

    # Two molecules the default Ro3 filters keep, so the test is about the
    # sampling order and nothing else.
    a = tmp_path / "a.smi"
    a.write_text("c1ccc2[nH]ccc2c1 FRG-001" + "\n")
    b = tmp_path / "b.smi"
    b.write_text("Cc1ccc(N)cc1 FRG-002" + "\n")

    def kept(order: list[Path]) -> list[str]:
        cfg = LibraryImportConfig(format="smi", input=[str(p) for p in order], sample=1)
        return sorted(e.fragment_id for e in run_import(cfg, seed=42).kept)

    assert kept([a, b]) == kept([b, a]), (
        "the sampled molecule must depend on the inputs and the seed, "
        "not on the order the files were listed"
    )


def test_the_sampling_method_is_part_of_the_import_key(tmp_path: Path) -> None:
    """The sampler changed to draw from a canonical order, so a workdir keyed
    by the older input-order-dependent sampling must not return that result as
    if this version had produced it."""
    from spolia.chem import importer
    from spolia.chem.importer import key_for
    from spolia.config.models import LibraryImportConfig

    src = tmp_path / "in.smi"
    src.write_text("c1ccc2[nH]ccc2c1 A\nCc1ccc(N)cc1 B\n")

    sampled = LibraryImportConfig(format="smi", sample=1)
    key, _ = key_for(sampled, [src], seed=42)
    assert key_for(sampled, [src], seed=42)[0] == key, "stable for one version"

    # The method is in the key: a digest computed without it differs.
    from spolia.core.hashing import library_key

    without_version = library_key(
        input_digests=[i["digest"] for i in key_for(sampled, [src], seed=42)[1]],
        import_params={
            **{k: getattr(sampled, k) for k in importer.KEY_PARAMS},
            "sample_seed": 42,
        },
    )
    assert without_version != key

    # Without sampling the version is irrelevant and must not enter the key.
    plain = LibraryImportConfig(format="smi")
    before = key_for(plain, [src], seed=42)[0]
    assert key_for(plain, [src], seed=1)[0] == before
