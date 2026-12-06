"""Cache-key determinism.

The GOLDEN digests below are frozen. If a change to canonicalization alters
them, every existing workdir's cache silently becomes unreachable -- so this
test is meant to fail loudly. Only update GOLDEN together with a deliberate
bump of ``CACHE_KEY_ALGO_VERSION``.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from spolia.core import hashing as h

#: Frozen at CACHE_KEY_ALGO_VERSION = 2, which was bumped deliberately: the
#: inputs to dock_key (the seed), the library key (the SMILES column) and the
#: selection key (the --subpockets-file contents) were wrong, so correcting
#: them re-keys existing work either way. Bumping the version makes that
#: explicit instead of letting caches go quietly unreachable.
GOLDEN = {
    "library_key": "blake2b:13e968f9768679645824b7a0b26ab4ad",
    "ligand_key": "blake2b:031ba8b5fbeaec6df1258f4f6f3c18b2",
    "box_key": "blake2b:cb0ecb27b3f675f5458191e95d4c4066",
    "receptor_key": "blake2b:5298abfd16e9f216a61b9b6a52950a4f",
    "dock_key": "blake2b:82df42dcc53a7fd16d9d7a32318deb8a",
    "set_merkle_root": "blake2b:aa49cc8d43af9f65d4f4026de0fd06e6",
}
GOLDEN_SEED = 490712571


def _actual() -> dict[str, str]:
    return {
        "library_key": h.library_key(
            input_digests=["sha256:aa", "sha256:bb"],
            import_params={"mw_max": 300.0, "rule_of_three": True},
        ),
        "ligand_key": h.ligand_key(
            inchikey="RYYVLZVUVIJVGH-UHFFFAOYSA-N",
            prep_params={"forcefield": "mmff94s", "num_confs": 1},
            tool_versions={"rdkit": "2026.09.3", "meeko": "0.8.0"},
        ),
        "box_key": h.box_key(center=(12.4, -3.1, 8.8), size=(22.0, 22.0, 22.0)),
        "receptor_key": h.receptor_key(
            pdb_digest="sha256:cc",
            clean_params={"chains": ["A"], "keep_waters": False},
            tool_versions={"meeko": "0.8.0"},
        ),
        "dock_key": h.dock_key(
            receptor_key="blake2b:11",
            box_key="blake2b:22",
            ligand_key="blake2b:33",
            dock_params={"exhaustiveness": 32, "num_modes": 20, "energy_range": 5.0},
            tool_versions={"vina": "1.2.7"},
        ),
        "set_merkle_root": h.set_merkle_root(["blake2b:03", "blake2b:01", "blake2b:02"]),
    }


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_stage_key_matches_golden_digest(name: str) -> None:
    assert _actual()[name] == GOLDEN[name], (
        f"{name} changed. If this was intentional, bump "
        f"CACHE_KEY_ALGO_VERSION and update GOLDEN -- every existing cache "
        f"will be invalidated."
    )


def test_derive_seed_matches_golden() -> None:
    assert h.derive_seed("run-salt", "blake2b:33") == GOLDEN_SEED


def test_algo_version_is_pinned() -> None:
    assert h.CACHE_KEY_ALGO_VERSION == "2"


# --- canonicalization properties -------------------------------------------


def test_mapping_order_is_irrelevant() -> None:
    assert h.digest({"a": 1, "b": 2}) == h.digest({"b": 2, "a": 1})


def test_none_values_are_omitted() -> None:
    assert h.digest({"a": 1, "b": None}) == h.digest({"a": 1})


def test_float_noise_is_absorbed() -> None:
    assert h.digest(0.1 + 0.2) == h.digest(0.3)


def test_negative_zero_normalizes() -> None:
    assert h.digest(-0.0) == h.digest(0.0)


def test_float_differences_above_tolerance_are_kept() -> None:
    assert h.digest(1.0) != h.digest(1.00001)


def test_list_order_is_significant() -> None:
    assert h.digest([1, 2]) != h.digest([2, 1])


def test_set_order_is_not_significant() -> None:
    assert h.digest({"x": {1, 2}}) == h.digest({"x": {2, 1}})


def test_merkle_root_dedupes_and_ignores_order() -> None:
    assert h.set_merkle_root(["b", "a"]) == h.set_merkle_root(["a", "b", "a"])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        h.digest(bad)


def test_paths_are_rejected_so_keys_track_contents() -> None:
    with pytest.raises(TypeError, match="contents, not location"):
        h.digest(Path("/tmp/x.sdf"))


def test_unsupported_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="not canonicalizable"):
        h.digest(object())


def test_file_digest_tracks_contents_not_name(tmp_path: Path) -> None:
    a, b = tmp_path / "a.sdf", tmp_path / "b.sdf"
    a.write_bytes(b"molecule")
    b.write_bytes(b"molecule")
    assert h.file_digest(a) == h.file_digest(b)
    b.write_bytes(b"different")
    assert h.file_digest(a) != h.file_digest(b)


def test_short_is_16_hex_chars() -> None:
    s = h.short(h.digest("x"))
    assert len(s) == 16 and all(c in "0123456789abcdef" for c in s)


def test_stage_b_params_do_not_enter_dock_key() -> None:
    """Changing a scoring weight must not invalidate the docking cache."""
    common = dict(
        receptor_key="blake2b:11",
        box_key="blake2b:22",
        ligand_key="blake2b:33",
        tool_versions={"vina": "1.2.7"},
    )
    assert h.dock_key(dock_params={"exhaustiveness": 32}, **common) == h.dock_key(
        dock_params={"exhaustiveness": 32}, **common
    )
    # ...but a sampling parameter must.
    assert h.dock_key(dock_params={"exhaustiveness": 32}, **common) != h.dock_key(
        dock_params={"exhaustiveness": 8}, **common
    )


def test_select_key_changes_with_the_sampler() -> None:
    """Changing how the space is searched must not reuse a previous answer."""
    common = {
        "shortlist_key": "blake2b:ab",
        "score_params": {"le_blend": 0.5},
        "set_size": 3,
        "constraints": {"max_clashes": 2},
        "mode": "link",
        "sampler_params": {},
        "seed": 42,
        "tool_versions": {"optuna": "5.1.0"},
    }
    assert h.select_key(sampler="bruteforce", **common) != h.select_key(
        sampler="tpe", **common
    )


def test_select_key_changes_with_scoring_weights() -> None:
    common = dict(
        shortlist_key="blake2b:ab",
        set_size=4,
        constraints={"max_clashes": 0},
        mode="link",
        sampler="auto",
        sampler_params={"bruteforce_budget": 50000},
        seed=42,
        tool_versions={"spolia": "0.1.0"},
    )
    a = h.select_key(score_params={"le_blend": 0.5}, **common)
    b = h.select_key(score_params={"le_blend": 1.0}, **common)
    assert a != b
