"""Validate file-defined sub-pockets before lookup and reuse those bytes."""

from __future__ import annotations

from pathlib import Path

import pytest

from spolia.config.models import SelectConfig
from spolia.core.errors import InputFormatInvalid, InputUnreadable
from spolia.core.hashing import file_digest
from spolia.select.pipeline import build_subpockets
from spolia.spheres import read_spheres
from spolia.subpockets import from_file


def test_spheres_use_the_same_snapshot_for_hashing_and_labelling(tmp_path: Path) -> None:
    path = tmp_path / "spheres.json"
    path.write_bytes(
        b'{"spheres": [[1,2,3], {"centre":[2,3,4],"radius":2.5}, '
        b'{"x":3,"y":4,"z":5}]}\r\n'
    )
    spheres = read_spheres(path)
    assert spheres.digest == file_digest(path)
    expected = from_file(path)
    assert expected.centres == [(1, 2, 3), (2, 3, 4), (3, 4, 5)]
    assert expected.radii == [5, 2.5, 5]
    assert from_file(path, assign_within=4).radii == [4, 2.5, 4]

    path.write_text("[[0, 0, 0]]")
    assert read_spheres(path).digest != spheres.digest
    cfg = SelectConfig(subpockets="file", subpockets_file=str(path))
    regions = build_subpockets(
        cfg,
        poses=[],
        receptor_pdbqt=None,
        center=(0, 0, 0),
        size=(1, 1, 1),
        spheres=spheres,
    )
    assert regions == expected


def test_missing_and_malformed_spheres_are_input_errors(tmp_path: Path) -> None:
    path = tmp_path / "spheres.json"
    with pytest.raises(InputUnreadable):
        read_spheres(path)
    for invalid in (
        b"\xff",
        b'{"spheres":[]}',
        b'{"spheres":[{"x":1,"y":2}]}',
        b"[[true,2,3]]",
        b"[[1,2,1e400]]",
        b'[{"center":[1,2,3],"radius":false}]',
        b'[{"center":[1,2,3],"radius":-1}]',
        b'[{"center":[1,2,3],"radius":Infinity}]',
    ):
        path.write_bytes(invalid)
        with pytest.raises(InputFormatInvalid):
            read_spheres(path)
