"""``library import``: SDF/CSV -> standardized, filtered, deduped SMILES CSV."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spolia.chem import filters, manifest, readers
from spolia.chem.standardize import standardize, standardize_mol
from spolia.config.models import LibraryImportConfig
from spolia.core.envelope import utcnow_iso
from spolia.core.errors import InputUnreadable, LibrarySourceMissing, NoFragmentsKept
from spolia.core.hashing import file_digest, library_key
from spolia.core.provenance import tool_versions

#: Parameters that enter the library cache key.
KEY_PARAMS = (
    "format",
    "standardize",
    "desalt",
    "neutralize",
    "remove_stereo",
    "dedupe_by",
    "rule_of_three",
    "mw_min",
    "mw_max",
    "logp_max",
    "hbd_max",
    "hba_max",
    "rotb_max",
    "tpsa_max",
    "heavy_atoms_min",
    "heavy_atoms_max",
    "allow_elements",
    "max_abs_charge",
    "pains",
    "max_records",
    "sample",
    # These change which molecules are read, so they change the result:
    # switching --smiles-column between two SMILES columns in one CSV
    # produced a different manifest under the same key, and the second run
    # then reused the first one's manifest.
    "smiles_column",
    "id_column",
    "id_property",
)


@dataclass
class ImportResult:
    key: str
    name: str
    kept: list[manifest.Entry]
    rejects: list[dict[str, Any]]
    counts: dict[str, Any]
    inputs: list[dict[str, str]]
    params: dict[str, Any]


def _resolve_inputs(cfg: LibraryImportConfig) -> list[Path]:
    if not cfg.input:
        raise LibrarySourceMissing(
            "No fragment library input is configured.",
            details={"configured": [], "config_key": "library.import.input"},
        )
    paths: list[Path] = []
    missing: list[str] = []
    for raw in cfg.input:
        p = Path(raw).expanduser()
        if not p.is_file():
            missing.append(str(p))
        else:
            paths.append(p)
    if missing:
        raise InputUnreadable(
            f"{len(missing)} configured library input(s) do not exist.",
            details={"missing": missing, "found": [str(p) for p in paths]},
            hint=(
                "Ask the human for the correct path to the downloaded Enamine "
                "fragment SD file, then pass it as --input <path>. spolia does "
                "not download libraries."
            ),
        )
    return paths


def key_for(
    cfg: LibraryImportConfig, paths: list[Path], *, seed: int | None = None
) -> tuple[str, list[dict[str, str]]]:
    """Compute the library cache key from input *contents* plus parameters.

    ``seed`` only matters when ``--sample`` is in effect, and then it decides
    which molecules survive, so it belongs in the key exactly then: adding it
    unconditionally would re-key every library for no reason.
    """
    inputs = [{"path": str(p), "digest": file_digest(p)} for p in paths]
    params = {k: getattr(cfg, k) for k in KEY_PARAMS}
    if cfg.sample:
        params["sample_seed"] = seed
        # Version the selection method: a workdir keyed by the older,
        # input-order-dependent sampling would otherwise return that result
        # as if this version had produced it.
        params["sample_algo"] = 2
    if cfg.max_records:
        # library_key sorts the digests, because for a full read the order of
        # the files cannot change the outcome. Under --max-records it decides
        # which molecules are read at all, so the order has to be recorded:
        # reading A then B and B then A produced the same key and the second
        # run reused the first one's manifest.
        params["ordered_input_digests"] = [i["digest"] for i in inputs]
    return library_key(
        input_digests=[i["digest"] for i in inputs], import_params=params
    ), inputs


def run_import(
    cfg: LibraryImportConfig,
    *,
    seed: int = 42,
    check: Callable[[int], None] | None = None,
) -> ImportResult:
    """Read, standardize, filter and dedupe. Pure: writes nothing.

    ``check`` is called once per record with the count read so far, and may
    raise to abandon the import -- that is how ``--timeout`` bounds a large SD
    file. Nothing has been written at this point, so raising is safe.
    """
    paths = _resolve_inputs(cfg)
    key, inputs = key_for(cfg, paths, seed=seed)
    params = {k: getattr(cfg, k) for k in KEY_PARAMS}

    attrition = filters.Attrition()
    kept: list[manifest.Entry] = []
    rejects: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    read_count = parse_failed = deduped = 0

    for path in paths:
        for rec in readers.read(
            path,
            fmt=cfg.format,
            smiles_column=cfg.smiles_column,
            id_column=cfg.id_column,
            id_property=cfg.id_property,
        ):
            read_count += 1
            if check is not None:
                # Per record, not per batch: standardizing one molecule costs
                # milliseconds, so a monotonic clock read is noise, and a
                # small input must still honour a small --timeout.
                check(read_count)
            if cfg.max_records and read_count > cfg.max_records:
                read_count -= 1
                break

            std = (
                standardize_mol(
                    rec.mol,
                    desalt=cfg.desalt,
                    neutralize=cfg.neutralize,
                    normalize=cfg.standardize,
                    remove_stereo=cfg.remove_stereo,
                )
                if rec.mol is not None
                else (
                    standardize(
                        rec.smiles,
                        desalt=cfg.desalt,
                        neutralize=cfg.neutralize,
                        normalize=cfg.standardize,
                        remove_stereo=cfg.remove_stereo,
                    )
                    if rec.smiles
                    else None
                )
            )
            if std is None:
                parse_failed += 1
                rejects.append(
                    {
                        "source_id": rec.source_id,
                        "smiles": rec.smiles or "",
                        "rule": "parse_failed",
                        "reason": "could not be parsed or standardized",
                    }
                )
                continue

            props = filters.compute_props(std.mol)
            rule = filters.check(std.mol, props, cfg)
            if rule is not None:
                attrition.record(rule)
                rejects.append(
                    {
                        "source_id": rec.source_id,
                        "smiles": std.smiles,
                        "rule": rule,
                        "reason": _reason(rule, props, cfg),
                    }
                )
                continue

            dedupe_on = _dedupe_value(cfg.dedupe_by, std)
            if dedupe_on is not None:
                if dedupe_on in seen:
                    deduped += 1
                    rejects.append(
                        {
                            "source_id": rec.source_id,
                            "smiles": std.smiles,
                            "rule": "duplicate",
                            "reason": f"same {cfg.dedupe_by} as {seen[dedupe_on]}",
                        }
                    )
                    continue
                seen[dedupe_on] = rec.source_id

            kept.append(
                manifest.Entry(
                    # The InChIKey *is* the identity: stable, unique and
                    # human-recognizable. Never truncate it.
                    fragment_id=std.inchikey,
                    source_id=rec.source_id,
                    smiles=std.smiles,
                    **props.to_row(),
                )
            )

    if cfg.sample and len(kept) > cfg.sample:
        # Sample from a canonical order, not from the order the files happened
        # to be read in: random.sample walks the sequence it is given, so
        # listing A then B and B then A picked different molecules under the
        # same key.
        rng = random.Random(seed)
        pool = sorted(kept, key=lambda e: e.fragment_id)
        kept = sorted(rng.sample(pool, cfg.sample), key=lambda e: e.fragment_id)

    counts = {
        "read": read_count,
        "parse_failed": parse_failed,
        "filtered_out": attrition.total,
        "filtered_out_by": attrition.to_dict(),
        "deduped": deduped,
        "kept": len(kept),
        "unique_fragments": (
            len(manifest.work_entries(kept))
            if cfg.dedupe_by in {"none", "smiles"}
            else len(kept)
        ),
    }

    if not kept:
        raise NoFragmentsKept(
            f"All {read_count} input molecule(s) were rejected.",
            details={
                "counts": counts,
                "dominant_rule": attrition.worst_rule(),
                "inputs": [i["path"] for i in inputs],
            },
        )

    return ImportResult(
        key=key,
        name=cfg.name,
        kept=kept,
        rejects=rejects,
        counts=counts,
        inputs=inputs,
        params=params,
    )


def _dedupe_value(mode: str, std: Any) -> str | None:
    if mode == "inchikey":
        return std.inchikey
    if mode == "inchikey-skeleton":
        return std.skeleton_inchikey
    if mode == "smiles":
        return std.smiles
    return None


def _reason(rule: str, props: filters.Props, cfg: LibraryImportConfig) -> str:
    limits = {
        "mw_min": (props.mw, cfg.mw_min, "<"),
        "mw_max": (props.mw, cfg.mw_max, ">"),
        "logp_max": (props.logp, cfg.logp_max, ">"),
        "hbd_max": (props.hbd, cfg.hbd_max, ">"),
        "hba_max": (props.hba, cfg.hba_max, ">"),
        "rotb_max": (props.rotb, cfg.rotb_max, ">"),
        "tpsa_max": (props.tpsa, cfg.tpsa_max, ">"),
        "heavy_atoms_min": (props.heavy_atoms, cfg.heavy_atoms_min, "<"),
        "heavy_atoms_max": (props.heavy_atoms, cfg.heavy_atoms_max, ">"),
        "max_abs_charge": (abs(props.formal_charge), cfg.max_abs_charge, ">"),
    }
    if rule in limits:
        got, limit, op = limits[rule]
        got_s = f"{got:.2f}" if isinstance(got, float) else str(got)
        return f"{rule}: {got_s} {op} {limit}"
    if rule == "elements":
        bad = sorted(props.elements - (set(cfg.allow_elements) | {"H"}))
        return f"disallowed element(s): {', '.join(bad)}"
    if rule == "pains":
        return "matched a PAINS substructure filter"
    return rule


def persist(
    result: ImportResult,
    *,
    manifest_path: Path,
    meta_path: Path,
    rejects_path: Path,
    keep_rejects: bool,
) -> dict[str, Any]:
    """Write the manifest, rejects and metadata sidecar."""
    rows = manifest.write_manifest(manifest_path, result.kept)
    reject_rows = (
        manifest.write_rejects(rejects_path, result.rejects) if keep_rejects else 0
    )
    manifest.write_meta(
        meta_path,
        manifest.Meta(
            key=result.key,
            name=result.name,
            created_at=utcnow_iso(),
            params=result.params,
            counts=result.counts,
            inputs=result.inputs,
            tool_versions=tool_versions(),
        ),
    )
    return {"manifest_rows": rows, "reject_rows": reject_rows}
