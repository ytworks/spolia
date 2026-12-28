"""Contract checks across docking, selection and status."""

from __future__ import annotations

import json
import shlex
import time
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from tests.cli_harness import run
from tests.test_select import _labelled, _scorer

from spolia.config.models import SpoliaConfig
from spolia.core import provenance, state
from spolia.core.errors import PosesNotCached
from spolia.core.paths import Workdir
from spolia.receptor import prepare
from spolia.select.keys import select_key_for
from spolia.select.pipeline import build_shortlist
from spolia.subpockets import Subpockets


@pytest.mark.parametrize(
    ("stage", "option", "value"),
    [
        ("library_prepare", "num_confs", 1),
        ("library_prepare", "prune_rms", 0.5),
        ("receptor", "flex_residue", []),
        ("dock", "vina_bin", None),
        ("select", "sampler", "nsga2"),
        ("select", "set_size_max", None),
    ],
)
def test_unsupported_settings_are_rejected_before_work(stage, option, value) -> None:
    with pytest.raises(ValidationError) as exc:
        SpoliaConfig.model_validate({stage: {option: value}})
    assert exc.value.errors()[0]["loc"] == (stage, option)


def test_removed_commands_and_settings_are_absent_from_schema(workdir: Path) -> None:
    schema = run("schema", "--json")
    assert schema.exit_code == schema.json["exit_code"] == 0
    result = schema.json["result"]
    commands = {c["command"]: c for c in result["commands"]}
    assert "spolia calibrate run" not in commands
    obsolete = run("calibrate", "run", "--json")
    assert obsolete.exit_code == obsolete.json["exit_code"] == 2
    for field in ("num_confs", "prune_rms", "flex_residue", "set_size_max", "vina_bin"):
        assert field not in schema.stdout
        assert "--" + field.replace("_", "-") not in schema.stdout
    for name in ("spolia select run", "spolia subpockets build"):
        options = {o["name"]: o for o in commands[name]["options"]}
        for flag in ("--min-blocked-rays", "--max-pockets"):
            assert options[flag]["affects_cache_key"] is True


def test_old_skeleton_reports_the_removed_key(workdir: Path) -> None:
    (workdir / "spolia.toml").write_text("[library.prepare]\nnum_confs = 1\n")
    result = run("config", "validate", "--json")
    assert result.exit_code == result.json["exit_code"] == 3
    assert "num_confs" in str(result.json["error"]["details"]["violations"])


def test_removed_settings_preserve_default_preparation_keys(fixtures: Path) -> None:
    from spolia.chem.preparer import prep_params
    from spolia.core.hashing import ligand_key

    cfg = SpoliaConfig()
    # Values recorded with the previous defaults and no tool versions.
    assert (
        ligand_key(
            inchikey="F1", prep_params=prep_params(cfg.library_prepare), tool_versions={}
        )
        == "blake2b:96bc2816489a9f4c158d05f6d3e611d2"
    )
    assert (
        prepare.receptor_key_for(
            cfg.receptor, fixtures / "receptor" / "pocket.pdb", ignore_tool_versions=True
        )
        == "blake2b:fa599abf33727d950d2a815a49f0e2ed"
    )
    assert "flex_residue" not in prepare.clean_params(cfg.receptor)


@pytest.mark.parametrize("route", ["receptor", "poses", "file"])
def test_selection_keys_cover_only_relevant_cavity_settings(route: str) -> None:
    cfg = SpoliaConfig.model_validate({"select": {"subpockets": route}})

    def key() -> str:
        return select_key_for(cfg, shortlist_key="same", subpockets_digest=None)

    default = key()
    cfg.select.min_blocked_rays = 17
    shallow = key()
    assert shallow != default  # Every route reports receptor voxel coverage.
    cfg.select.max_pockets = 4
    assert (key() != shallow) == (route == "receptor")


def test_lock_only_suggests_a_followable_read(workdir: Path) -> None:
    wd = Workdir.resolve(workdir).ensure()
    wd.lock_file.write_text(
        json.dumps({"heartbeat_at": time.time(), "command": "dock run"})
    )
    result = run("status", "--json").json["result"]
    assert result["lock"]["held"]
    assert len(result["next_commands"]) == 1
    command = shlex.split(result["next_commands"][0]["command"])
    assert command == ["spolia", "dock", "status", "--json"]
    assert run(*command[1:]).exit_code == 0


def test_version_override_includes_receptor_and_selection(
    monkeypatch, fixtures: Path
) -> None:
    cfg = SpoliaConfig()

    def keys(version: str, ignore: bool):
        cfg.project.ignore_tool_versions = ignore
        monkeypatch.setattr(prepare, "package_version", lambda _: version)
        monkeypatch.setattr(provenance, "package_version", lambda _: version)
        return (
            prepare.receptor_key_for(
                cfg.receptor,
                fixtures / "receptor" / "pocket.pdb",
                ignore_tool_versions=ignore,
            ),
            select_key_for(cfg, shortlist_key="shortlist", subpockets_digest=None),
        )

    assert keys("old", True) == keys("new", True)
    assert all(
        a != b for a, b in zip(keys("old", False), keys("new", False), strict=True)
    )


def test_consensus_changes_order_but_preserves_raw_filter() -> None:
    cfg = SpoliaConfig()
    cfg.select.per_subpocket = 1
    cfg.select.score.le_blend = 0
    regions = Subpockets("file", {}, [(0.0, 0.0, 0.0)])
    poses = _labelled([0, 0, 0, 0], [-7.0, -6.0, -5.0, -3.0])
    for pose, vinardo in zip(poses, [-1.0, -8.0, -2.0, -20.0], strict=True):
        pose.vinardo = vinardo
    selected, _ = build_shortlist(cfg, poses, regions)
    assert selected == [poses[0]]
    cfg.dock.score_fn = "consensus"
    selected, stats = build_shortlist(cfg, poses, regions)
    assert selected == [poses[1]]
    assert selected[0].quality == 0.75  # Vina 0.5, Vinardo 1.0
    assert stats.rejected_by_filter == {"max_affinity": 1}
    poses[0].vinardo = None
    with pytest.raises(PosesNotCached):
        build_shortlist(cfg, poses, regions)


def test_fragment_cap_is_shared_across_all_buckets() -> None:
    cfg = SpoliaConfig()
    cfg.select.max_poses_per_fragment = 1
    poses = _labelled([0, 1, 1, -1, -1], [-7.0, -8.0, -7.0, -9.0, -6.0])
    for i in (1, 3):
        poses[i].fragment_id = "F0"
        poses[i].mode_index = i
    regions = Subpockets("file", {}, [(0.0, 0.0, 0.0), (12.0, 0.0, 0.0)])
    selected, stats = build_shortlist(cfg, poses, regions)
    assert sorted(p.fragment_id for p in selected) == ["F0", "F2", "F4"]
    assert stats.capped_per_fragment == 2
    assert stats.unlabelled_kept == 1


def test_feasibility_checks_connectivity_after_adding_a_bridge_and_limits_size() -> None:
    scorer = _scorer(_labelled([0, 1, 2], [-7.0, -6.0, -5.0]))
    scorer.constraints.linkable = "hard"
    assert scorer.largest_feasible([0, 1, 2], 3)[0] == 1
    scorer.bridgeable = {(0, 2), (1, 2)}
    assert scorer.largest_feasible([0, 1, 2], 3)[0] == 3
    scorer.constraints.max_linked_hac = 21
    n, members = scorer.largest_feasible([0, 1, 2], 3)
    assert n == 2
    assert 2 in members


def test_status_respects_explicit_preparation_library(workdir: Path) -> None:
    cfg = SpoliaConfig()
    cfg.library_prepare.name = "other"
    result = state.collect(Workdir.resolve(workdir), cfg)
    st = result["stages"]["library-prepare"]
    assert st["library"] == "other"
    assert st["reason"] == "manifest_missing"


def test_supplied_sphere_radius_is_a_boundary_and_invalid_values_are_user_errors(
    tmp_path: Path,
) -> None:
    from spolia.core.errors import InputFormatInvalid
    from spolia.subpockets import from_file

    path = tmp_path / "regions.json"
    path.write_text('[{"center":[0,0,0],"radius":1}]')
    regions = from_file(path)
    assert regions.label(np.array([1.0, 0.0, 0.0])) == 0
    assert regions.label(np.array([2.0, 0.0, 0.0])) == -1
    for invalid in (
        "[]",
        "not json",
        "[[1, 2]]",
        "[[1, 2, NaN]]",
        '[{"center":[0,0,0],"radius":0}]',
    ):
        path.write_text(invalid)
        with pytest.raises(InputFormatInvalid):
            from_file(path)
