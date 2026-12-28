"""Input readers for fragment libraries.

Enamine ships SD files; users may also have SMILES CSVs. Readers yield
``(source_id, smiles_or_None, mol_or_None)`` so the SDF path can hand RDKit
molecules straight through without a SMILES round-trip.
"""

from __future__ import annotations

import csv
import gzip
import io
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from spolia.core.errors import InputFormatInvalid, InputUnreadable

SUPPORTED = ("sdf", "sdf-gz", "smiles-csv", "smi")

#: Property names Enamine and friends use for the catalogue id.
ID_PROPERTIES = (
    "idnumber",
    "ID",
    "Catalog ID",
    "catalog_id",
    "CatalogID",
    "Name",
    "_Name",
)
ID_COLUMNS = ("id", "idnumber", "catalog_id", "Catalog ID", "ID", "name")
SMILES_COLUMNS = ("smiles", "SMILES", "canonical_smiles", "Smiles")


@dataclass(slots=True)
class Record:
    source_id: str
    smiles: str | None = None
    mol: Any = None


def sniff_format(path: Path) -> str:
    """Infer the format from the extension, then from the first bytes."""
    name = path.name.lower()
    if name.endswith((".sdf.gz", ".sd.gz", ".mol.gz")):
        return "sdf-gz"
    if name.endswith((".sdf", ".sd", ".mol")):
        return "sdf"
    if name.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz")):
        return "smiles-csv"
    if name.endswith((".smi", ".smiles", ".smi.gz")):
        return "smi"
    try:
        with path.open("rb") as fh:
            head = fh.read(4096)
    except OSError as exc:
        raise InputUnreadable(f"Cannot read {path}", details={"path": str(path)}) from exc
    if head[:2] == b"\x1f\x8b":
        return "sdf-gz"
    if b"$$$$" in head or b"V2000" in head or b"V3000" in head:
        return "sdf"
    if b"," in head.split(b"\n")[0]:
        return "smiles-csv"
    return "smi"


def _open_text(path: Path) -> io.TextIOWrapper:
    opener: Any = gzip.open if path.name.lower().endswith(".gz") else open
    try:
        return opener(path, "rt", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise InputUnreadable(f"Cannot read {path}", details={"path": str(path)}) from exc


def _open_binary(path: Path, *, gzipped: bool) -> BinaryIO:
    opener: Any = gzip.open if gzipped or path.name.lower().endswith(".gz") else open
    try:
        return opener(path, "rb")
    except OSError as exc:
        raise InputUnreadable(f"Cannot read {path}", details={"path": str(path)}) from exc


def _pick(
    candidates: tuple[str, ...], available: list[str], explicit: str | None
) -> str | None:
    if explicit:
        return explicit
    lowered = {c.lower(): c for c in available}
    for cand in candidates:
        if cand in available:
            return cand
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    return None


def read_sdf(
    path: Path,
    *,
    id_property: str | None = None,
    gzipped: bool = False,
) -> Iterator[Record]:
    """Stream an SD file as RDKit molecules.

    Uses ``ForwardSDMolSupplier`` so a multi-gigabyte Enamine file streams
    rather than loading whole.
    """
    from rdkit import Chem

    stream = _open_binary(path, gzipped=gzipped)
    try:
        if isinstance(stream, gzip.GzipFile):
            # Validate the header here, before the C++ supplier can turn a
            # decompression failure into an apparently empty library.
            stream.peek(1)
        supplier = Chem.ForwardSDMolSupplier(stream, sanitize=True, removeHs=False)
        for index, mol in enumerate(supplier):
            if mol is None:
                yield Record(source_id=f"record-{index}", smiles=None, mol=None)
                continue
            source_id = ""
            props = set(mol.GetPropNames())
            for key in (id_property, *ID_PROPERTIES) if id_property else ID_PROPERTIES:
                if key and key in props:
                    source_id = str(mol.GetProp(key)).strip()
                    if source_id:
                        break
            if not source_id and mol.HasProp("_Name"):
                source_id = str(mol.GetProp("_Name")).strip()
            yield Record(source_id=source_id or f"record-{index}", mol=mol)
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise InputFormatInvalid(
            f"Cannot decompress the SD file {path}.",
            details={"path": str(path), "supported": list(SUPPORTED)},
            hint="Check the file is gzip-compressed, or use --format sdf for plain SD data.",
        ) from exc
    finally:
        stream.close()


def read_smiles_csv(
    path: Path,
    *,
    smiles_column: str | None = None,
    id_column: str | None = None,
) -> Iterator[Record]:
    with _open_text(path) as fh:
        sample = fh.read(8192)
        fh.seek(0)
        try:
            dialect: Any = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(fh, dialect=dialect)
        fields = list(reader.fieldnames or [])
        if not fields:
            raise InputFormatInvalid(
                f"{path} has no header row.",
                details={"path": str(path), "supported": list(SUPPORTED)},
            )
        smi_col = _pick(SMILES_COLUMNS, fields, smiles_column)
        if smi_col is None:
            raise InputFormatInvalid(
                f"No SMILES column found in {path}.",
                details={
                    "path": str(path),
                    "columns": fields,
                    "looked_for": list(SMILES_COLUMNS),
                    "supported": list(SUPPORTED),
                },
                hint=(
                    "Pass --smiles-column <name> naming the column that holds "
                    f"SMILES. Available columns: {', '.join(fields)}"
                ),
            )
        id_col = _pick(ID_COLUMNS, fields, id_column)
        for index, row in enumerate(reader):
            smiles = (row.get(smi_col) or "").strip()
            source_id = (row.get(id_col) or "").strip() if id_col else ""
            yield Record(source_id=source_id or f"row-{index}", smiles=smiles or None)


def read_smi(path: Path) -> Iterator[Record]:
    """Whitespace-delimited ``SMILES [id]``, one per line."""
    with _open_text(path) as fh:
        for index, line in enumerate(fh):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            parts = text.split()
            smiles = parts[0]
            source_id = parts[1] if len(parts) > 1 else f"line-{index}"
            yield Record(source_id=source_id, smiles=smiles)


def read(
    path: Path,
    *,
    fmt: str = "auto",
    smiles_column: str | None = None,
    id_column: str | None = None,
    id_property: str | None = None,
) -> Iterator[Record]:
    """Dispatch on format."""
    resolved = sniff_format(path) if fmt == "auto" else fmt
    if resolved in {"sdf", "sdf-gz"}:
        yield from read_sdf(path, id_property=id_property, gzipped=resolved == "sdf-gz")
    elif resolved == "smiles-csv":
        yield from read_smiles_csv(path, smiles_column=smiles_column, id_column=id_column)
    elif resolved == "smi":
        yield from read_smi(path)
    else:
        raise InputFormatInvalid(
            f"Unsupported format {resolved!r} for {path}.",
            details={"path": str(path), "format": resolved, "supported": list(SUPPORTED)},
        )
