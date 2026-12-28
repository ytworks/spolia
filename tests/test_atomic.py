"""A reader sees the previous artifact until its replacement is complete."""

from __future__ import annotations

from pathlib import Path

import pytest

from spolia.core.atomic import atomic_path, write_json


def test_overlapping_writers_publish_independent_files(tmp_path: Path) -> None:
    path = tmp_path / "result" / "sets.json"
    with atomic_path(path) as first:
        first.write_text("first")
        assert not path.exists()
        with atomic_path(path) as second:
            assert first != second
            second.write_text("second")
        assert path.read_text() == "second"
        assert first.read_text() == "first"
    assert path.read_text() == "first"
    assert list(path.parent.iterdir()) == [path]


def test_interrupted_write_preserves_the_previous_result(tmp_path: Path) -> None:
    path = tmp_path / "sets.json"
    write_json(path, {"sets": []})
    original = path.read_bytes()
    with pytest.raises(RuntimeError), atomic_path(path) as tmp:
        tmp.write_text("{")
        raise RuntimeError("interrupted")
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
