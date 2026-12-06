"""Canonical hashing and cache keys.

Idempotency and resumability for the whole tool rest on these functions, so the
canonicalization rules are fixed and covered by golden-digest tests: an
accidental change becomes a loud failure instead of a silent cache wipe.

Rules
-----
* JSON with sorted keys, ``None`` values omitted, no whitespace.
* Floats formatted to 6 decimal places, fixed-width, so ``0.1 + 0.2`` and
  ``0.3`` agree and platform float noise cannot reorder a shortlist.
* File inputs contribute the SHA-256 of their *contents*, never their path.
* blake2b, 16-byte digest, rendered as ``blake2b:<32 hex>``.

Granularity is deliberate: ``ligand_key`` and ``dock_key`` are per-ligand, so
changing one import filter does not invalidate thousands of docking results and
a crash costs a single ligand.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

#: Bump only on an intentional, breaking change to how cache keys are formed.
#:
#: 2: the inputs several keys are built from were wrong, so their values were
#: not trustworthy -- ``dock_key`` ignored the seed the workers derive each
#: ligand seed from, the library key ignored which column the SMILES are read
#: from, and the selection key ignored the contents of --subpockets-file.
#: Correcting those re-keys existing work, so the version says so out loud
#: rather than letting caches go quietly unreachable.
CACHE_KEY_ALGO_VERSION = "2"

_DIGEST_BYTES = 16
_FLOAT_FMT = "{:.6f}"
_READ_CHUNK = 1 << 20


def _canonicalize(value: Any) -> Any:
    """Recursively convert ``value`` into a JSON-stable form."""
    if value is None or isinstance(value, (str, bool, int)):
        # bool before int matters only for ordering; json handles both.
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"non-finite float is not hashable: {value!r}")
        # Normalize -0.0 to 0.0 so the two never produce different keys.
        return _FLOAT_FMT.format(value + 0.0)
    if isinstance(value, Mapping):
        return {
            str(k): _canonicalize(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            if v is not None
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v) for v in value if v is not None]
    if isinstance(value, (set, frozenset)):
        # Sets are unordered; sort their canonical forms for stability.
        return sorted(
            (_canonicalize(v) for v in value),
            key=lambda v: json.dumps(v, sort_keys=True),
        )
    if isinstance(value, Path):
        raise TypeError(
            "refusing to hash a Path by name; pass file_digest(path) instead "
            "so the key tracks contents, not location"
        )
    raise TypeError(f"not canonicalizable: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Return the canonical JSON text used as hash input."""
    return json.dumps(
        _canonicalize(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def digest(*parts: Any, prefix: str = "blake2b") -> str:
    """Hash ``parts`` into a stable ``<prefix>:<hex>`` key."""
    payload = canonical_json(list(parts)).encode("utf-8")
    return f"{prefix}:{hashlib.blake2b(payload, digest_size=_DIGEST_BYTES).hexdigest()}"


def short(key: str) -> str:
    """16 hex chars of ``key``, for directory names."""
    return key.split(":", 1)[-1][:16]


def file_digest(path: str | Path) -> str:
    """SHA-256 of a file's contents, streamed."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(_READ_CHUNK):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def set_merkle_root(keys: Iterable[str]) -> str:
    """Order-independent digest of a set of keys.

    Used so that ``select`` is invalidated when the underlying pose set changes,
    but re-running it over the same poses is a no-op regardless of the order in
    which those poses were produced or sharded.
    """
    return digest("merkle.v1", sorted(set(keys)))


# --- stage keys -------------------------------------------------------------
# Each takes already-canonical inputs. Note that Stage B parameters never enter
# dock_key: changing a scoring weight re-runs selection in seconds, while
# changing exhaustiveness correctly invalidates the docking cache.


def library_key(*, input_digests: Iterable[str], import_params: Mapping[str, Any]) -> str:
    return digest(
        "lib.v1", CACHE_KEY_ALGO_VERSION, sorted(input_digests), dict(import_params)
    )


def ligand_key(
    *,
    inchikey: str,
    prep_params: Mapping[str, Any],
    tool_versions: Mapping[str, str],
) -> str:
    return digest(
        "lig.v1",
        CACHE_KEY_ALGO_VERSION,
        inchikey,
        dict(prep_params),
        dict(tool_versions),
    )


def box_key(
    *, center: tuple[float, float, float], size: tuple[float, float, float]
) -> str:
    return digest("box.v1", CACHE_KEY_ALGO_VERSION, list(center), list(size))


def receptor_key(
    *,
    pdb_digest: str,
    clean_params: Mapping[str, Any],
    tool_versions: Mapping[str, str],
) -> str:
    return digest(
        "rec.v1",
        CACHE_KEY_ALGO_VERSION,
        pdb_digest,
        dict(clean_params),
        dict(tool_versions),
    )


def dock_key(
    *,
    receptor_key: str,
    box_key: str,
    ligand_key: str,
    dock_params: Mapping[str, Any],
    tool_versions: Mapping[str, str],
) -> str:
    return digest(
        "dock.v1",
        CACHE_KEY_ALGO_VERSION,
        receptor_key,
        box_key,
        ligand_key,
        dict(dock_params),
        dict(tool_versions),
    )


def shortlist_key(
    *,
    pose_set_root: str,
    shortlist_params: Mapping[str, Any],
    pose_filters: Mapping[str, Any],
    subpockets_digest: str,
) -> str:
    return digest(
        "short.v1",
        CACHE_KEY_ALGO_VERSION,
        pose_set_root,
        dict(shortlist_params),
        dict(pose_filters),
        subpockets_digest,
    )


def select_key(
    *,
    shortlist_key: str,
    score_params: Mapping[str, Any],
    set_size: int,
    constraints: Mapping[str, Any],
    mode: str,
    sampler: str,
    sampler_params: Mapping[str, Any],
    seed: int,
    tool_versions: Mapping[str, str],
) -> str:
    return digest(
        "select.v1",
        CACHE_KEY_ALGO_VERSION,
        shortlist_key,
        dict(score_params),
        set_size,
        dict(constraints),
        mode,
        sampler,
        dict(sampler_params),
        seed,
        dict(tool_versions),
    )


def derive_seed(*parts: Any, bits: int = 31) -> int:
    """Derive a reproducible seed from content.

    Content-derived rather than index-derived so partial re-runs, resharding and
    library reordering all reproduce exactly.

    Defaults to 31 bits because both RDKit's ``randomSeed`` and Vina's ``seed``
    take a *signed* 32-bit int: a 32-bit value overflows for roughly half of all
    inputs, which fails non-deterministically from the caller's point of view.
    """
    raw = canonical_json(list(parts)).encode("utf-8")
    h = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(h, "big") % (1 << bits)
