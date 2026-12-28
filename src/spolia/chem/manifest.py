"""Library manifest read/write.

The manifest is the deliverable of ``library import``: a SMILES CSV plus a
JSON sidecar holding the cache key, the resolved parameters, per-rule attrition
counts and the producing tool versions.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from spolia.core.atomic import atomic_path, write_json
from spolia.core.errors import InputFormatInvalid

#: ``fragment_id`` *is* the standardized InChIKey -- stable, unique and
#: human-recognizable -- so no separate inchikey column is carried.
FIELDS = (
    "fragment_id",
    "source_id",
    "smiles",
    "mw",
    "logp",
    "hbd",
    "hba",
    "rotb",
    "tpsa",
    "heavy_atoms",
    "formal_charge",
)

REJECT_FIELDS = ("source_id", "smiles", "rule", "reason")


@dataclass(slots=True)
class Entry:
    fragment_id: str
    source_id: str
    smiles: str
    mw: float = 0.0
    logp: float = 0.0
    hbd: int = 0
    hba: int = 0
    rotb: int = 0
    tpsa: float = 0.0
    heavy_atoms: int = 0
    formal_charge: int = 0

    def to_row(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in FIELDS}


@dataclass(slots=True)
class Meta:
    key: str
    name: str
    created_at: str
    params: dict[str, Any] = field(default_factory=dict)
    counts: dict[str, Any] = field(default_factory=dict)
    inputs: list[dict[str, str]] = field(default_factory=list)
    tool_versions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_manifest(path: Path, entries: Iterable[Entry]) -> int:
    """Write the SMILES CSV atomically; returns the row count."""
    count = 0
    with atomic_path(path) as tmp, tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(FIELDS))
        writer.writeheader()
        for entry in entries:
            writer.writerow(entry.to_row())
            count += 1
    return count


def write_rejects(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with atomic_path(path) as tmp, tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(REJECT_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in REJECT_FIELDS})
            count += 1
    return count


def write_meta(path: Path, meta: Meta) -> None:
    write_json(path, meta.to_dict())


def read_meta(path: Path) -> Meta | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return Meta(
        key=data.get("key", ""),
        name=data.get("name", ""),
        created_at=data.get("created_at", ""),
        params=data.get("params", {}),
        counts=data.get("counts", {}),
        inputs=data.get("inputs", []),
        tool_versions=data.get("tool_versions", {}),
    )


def read_manifest(path: Path) -> Iterator[Entry]:
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            yield Entry(
                fragment_id=row["fragment_id"],
                source_id=row.get("source_id", ""),
                smiles=row["smiles"],
                mw=float(row.get("mw") or 0),
                logp=float(row.get("logp") or 0),
                hbd=int(row.get("hbd") or 0),
                hba=int(row.get("hba") or 0),
                rotb=int(row.get("rotb") or 0),
                tpsa=float(row.get("tpsa") or 0),
                heavy_atoms=int(row.get("heavy_atoms") or 0),
                formal_charge=int(row.get("formal_charge") or 0),
            )


def work_entries(entries: Iterable[Entry]) -> list[Entry]:
    """One work unit per molecule, preserving first occurrence order.

    With deduplication disabled the manifest records every catalogue row.
    Identical molecules share the same prepared file and dock, so scheduling
    them twice would give concurrent workers the same output path. Distinct
    standardized structures sharing one InChIKey cannot safely share it.
    """
    unique: dict[str, Entry] = {}
    for entry in entries:
        first = unique.setdefault(entry.fragment_id, entry)
        if first.smiles != entry.smiles:
            raise InputFormatInvalid(
                f"Different structures share fragment_id {entry.fragment_id}.",
                details={
                    "fragment_id": entry.fragment_id,
                    "source_ids": [first.source_id, entry.source_id],
                    "smiles": [first.smiles, entry.smiles],
                },
                hint=(
                    "Ask the human which structure to keep, then re-import the "
                    "corrected file with spolia library import --input <file> --json."
                ),
            )
    return list(unique.values())


def count_manifest(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(newline="", encoding="utf-8") as fh:
        return max(0, sum(1 for _ in fh) - 1)
