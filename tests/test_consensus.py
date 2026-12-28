"""Fixed-coordinate consensus ranking and score provenance in exports."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from tests.test_select import _labelled

from spolia.cli.common import Ctx
from spolia.cli.export_cmd import _pymol_script, _rebuild
from spolia.config.models import SpoliaConfig
from spolia.core.errors import PosesNotCached
from spolia.geometry import PairIndex, Pose
from spolia.report import builders
from spolia.report import poses as pose_tools
from spolia.scoring import SetScorer
from spolia.select import pipeline
from spolia.subpockets import Subpockets


def _poses(vina: list[float], vinardo: list[float]) -> list[Pose]:
    poses = _labelled([0] * len(vina), vina)
    for pose, score in zip(poses, vinardo, strict=True):
        pose.vinardo = score
    return poses


def _config() -> SpoliaConfig:
    cfg = SpoliaConfig()
    cfg.dock.score_fn = "consensus"
    cfg.select.score.le_blend = 0.0
    return cfg


def _shortlist(cfg: SpoliaConfig, poses: list[Pose]) -> tuple[list[Pose], dict]:
    regions = Subpockets("file", {}, [(0.0, 0.0, 0.0)])
    selected, stats = pipeline.build_shortlist(cfg, poses, regions)
    return selected, stats.rejected_by_filter


def test_midranks_use_only_eligible_poses_and_are_order_and_scale_invariant() -> None:
    cfg = _config()
    poses = _poses(
        [-6, -6, -7, -9, -2, 1, -10],
        [-4, -8, -8, 1000, -20, -1, -21],
    )
    poses[-1].in_pocket = 0.1
    selected, rejected = _shortlist(cfg, poses)
    assert rejected == {
        "repulsive_vina": 1,
        "repulsive_vinardo": 1,
        "max_affinity": 1,
        "min_in_pocket_frac": 1,
    }
    # Vina ranks (0.25, 0.25, 1), Vinardo ranks (0, 0.75, 0.75).
    expected = {"F0": 0.125, "F1": 0.5, "F2": 0.875}
    assert {p.fragment_id: p.quality for p in selected} == expected
    for p in poses[:3]:
        assert p.vinardo is not None
        p.vinardo = 1000 * p.vinardo - 200
    reversed_order, _ = _shortlist(cfg, poses[::-1])
    assert {p.fragment_id: p.quality for p in reversed_order} == expected


def test_single_admissible_pose_gets_neutral_rank_even_with_relaxed_filter() -> None:
    cfg = _config()
    cfg.select.constraints.max_affinity = 5
    poses = _poses([1, -6], [-20, 0])
    selected, rejected = _shortlist(cfg, poses)
    assert rejected == {"repulsive_vina": 1}
    assert [p.quality for p in selected] == [0.5]
    poses[1].vinardo = 0.1
    assert _shortlist(cfg, poses)[0] == []


@pytest.mark.parametrize("engine", ["inter", "vinardo"])
@pytest.mark.parametrize("value", [None, np.nan, np.inf, -np.inf])
def test_incomplete_consensus_requires_new_docking_even_for_filtered_poses(
    engine: str, value: float | None
) -> None:
    poses = _poses([-7, -2], [-6, -5])
    setattr(poses[1], engine, value)
    with pytest.raises(PosesNotCached) as exc:
        _shortlist(_config(), poses)
    assert exc.value.details == {"dock_key": "d1", "mode_index": 0}


def test_le_adjustment_precedes_each_engine_rank() -> None:
    cfg = _config()
    poses = _poses([-8, -6], [-7, -5])
    poses[1].heavy_coords = poses[1].heavy_coords[:4]
    assert _shortlist(cfg, poses)[0][0].fragment_id == "F0"
    cfg.select.score.le_blend = 1.0
    selected, _ = _shortlist(cfg, poses)
    assert [(p.fragment_id, p.quality) for p in selected] == [("F1", 1), ("F0", 0)]


@pytest.mark.parametrize("engine", ["vina", "vinardo"])
def test_single_engine_keeps_adjusted_energy_and_raw_le(engine: str) -> None:
    cfg = _config().select
    poses = _labelled([0], [-9])
    scorer = SetScorer(
        poses,
        PairIndex(poses, clash_cutoff=cfg.constraints.clash_cutoff),
        score_fn=engine,
        score=cfg.score,
        constraints=cfg.constraints,
    )
    fragment = scorer.score_set((0,)).to_dict(poses)["fragments"][0]
    assert fragment["quality_method"] == "le_adjusted_inter"
    assert fragment["quality"] == 9
    assert fragment["ligand_efficiency"] == 1
    assert "vina_ligand_efficiency" not in fragment
    assert "vinardo_ligand_efficiency" not in fragment


def test_dock_export_uses_the_same_mode_for_both_les_without_inventing_a_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = Ctx(config=_config())
    row = {
        "fragment_id": "a",
        "mode_index": 2,
        "ligand_key": "key",
        "n_atoms": 10,
        "heavy_atoms": 10,
        "coords": bytes(120),
        "inter": -7,
        "vinardo": -6,
    }
    rebuild = Mock()
    monkeypatch.setattr(pose_tools, "rebuild", rebuild)
    _rebuild(ctx, [row])
    props = pose_tools.sdf_properties(rebuild.call_args.kwargs["fragment"])
    assert props["vina_ligand_efficiency"] == "0.7"
    assert props["vinardo_ligand_efficiency"] == "0.6"
    assert "quality" not in props and "ligand_efficiency" not in props


@pytest.fixture
def selection(tmp_path: Path) -> dict[str, Any]:
    cfg = _config()
    cfg.select.set_size = 2
    cfg.select.per_subpocket = 2
    cfg.select.constraints.linkable = "off"
    cfg.select.subpockets = "file"
    regions = tmp_path / "regions.json"
    regions.write_text('[{"center":[18,0,0],"radius":30}]')
    cfg.select.subpockets_file = str(regions)
    poses = _poses([-9, -8, -7, -6], [-8, -7, -6, -5])
    # The runner-up duplicates the first mode. Rank before collapsing it.
    poses[1] = replace(poses[0], pose_uid=1, mode_index=1, inter=-8, vinardo=-7)
    outcome = pipeline.run(
        cfg,
        poses=poses,
        receptor_key="r",
        box_key="b",
        receptor_pdbqt=None,
        center=(18, 0, 0),
        size=(48, 10, 10),
    )
    assert outcome.shortlist_stats.collapsed_duplicate_modes == 1
    assert [p.fragment_id for p in outcome.shortlist] == ["F0", "F2"]
    # Re-ranking after deduplication would give 1/2. After shortlisting, 0.
    assert outcome.scorer.quality.tolist() == pytest.approx([1, 1 / 3])
    return pipeline.write_results(
        tmp_path / "sets.json",
        outcome,
        select_key="blake2b:" + "1" * 32,
        top_k=1,
        library="default",
        receptor_key="r",
        box_key="b",
        dock_generations={p.dock_key: ("run", 1.0) for p in poses},
    )


def test_selection_and_reports_show_rank_and_each_engines_own_le(
    selection: dict[str, Any], tmp_path: Path
) -> None:
    inputs = builders.ReportInputs.from_payload(
        selection, receptor={}, library="default", spolia_version="test"
    )
    path = builders.build_json(inputs, tmp_path / "report.json", top_k=1)
    report = json.loads(path.read_text())
    assert report["quality_method"] == "mean_percentile_rank"
    assert report["sets"][0]["terms"]["quality_sum"] == 1.3333
    first = report["sets"][0]["fragments"][0]
    assert first["quality"] == 1.0
    assert first["ligand_efficiency"] is None
    assert first["vina_ligand_efficiency"] == 1.0
    assert first["vinardo_ligand_efficiency"] == 0.8889

    path = builders.build_csv(inputs, tmp_path / "report.csv", top_k=1)
    rows = list(csv.DictReader(path.read_text().splitlines()))
    assert rows[0]["quality_method"] == "mean_percentile_rank"
    assert rows[0]["quality"] == "1.0"
    assert rows[0]["ligand_efficiency"] == ""
    assert rows[0]["vina_ligand_efficiency"] == "1.0"
    assert rows[0]["vinardo_ligand_efficiency"] == "0.8889"
    for text in (
        builders.build_markdown(inputs, tmp_path / "report.md", top_k=1).read_text(),
        builders.build_html(inputs, tmp_path / "report.html", top_k=1).read_text(),
    ):
        assert "mean_percentile_rank" in text
        assert "Vina LE 1.0" in text and "Vinardo LE 0.8889" in text
        assert "0.3333" in text and "LE None" not in text
    script = _pymol_script(report["sets"][0], 1, ["A", "B"])
    assert "quality_method=mean_percentile_rank quality=1.0" in script
    assert "vina_ligand_efficiency=1.0" in script
    assert "vinardo_ligand_efficiency=0.8889" in script
    assert "None" not in script


@pytest.mark.chem
def test_sdf_score_properties_survive_both_writers(
    selection: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rdkit import Chem

    frag = selection["sets"][0]["fragments"][0]
    coords = np.zeros((9, 3))
    geometry = {**frag, "elements": ["C"] * 9, "coords": coords}
    plain = builders.build_sdf(tmp_path / "plain.sdf", poses=[geometry])
    pdbqt = tmp_path / "ligand.pdbqt"
    pdbqt.write_text(
        "ATOM      1  C   UNL     1       0.000   0.000   0.000  1.00  0.00    +0.0 C \n"
        * 9
    )
    monkeypatch.setattr(pose_tools, "to_rdkit", lambda text: Chem.MolFromSmiles("C" * 9))
    pose = pose_tools.rebuild(fragment=frag, ligand_pdbqt_path=pdbqt, coords=coords)
    assert pose is not None
    bonded = tmp_path / "bonded.sdf"
    assert pose_tools.write_sdf(bonded, [pose]) == 1
    for path in (plain, bonded):
        mol = Chem.SDMolSupplier(str(path))[0]
        assert mol.GetProp("quality_method") == "mean_percentile_rank"
        assert mol.GetProp("quality") == "1.0"
        assert not mol.HasProp("ligand_efficiency")
        assert mol.GetProp("vina_ligand_efficiency") == "1.0"
        assert mol.GetProp("vinardo_ligand_efficiency") == "0.8889"
