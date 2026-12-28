"""Apply receptor selections before passing one PDB model to Meeko."""

from __future__ import annotations

from pathlib import Path

from spolia.config.models import ReceptorConfig
from spolia.core.errors import DependencyMissing, InputFormatInvalid, InputUnreadable


def needs_filter(cfg: ReceptorConfig, path: Path) -> bool:
    """Keep ordinary PDBs byte-for-byte intact, including their cache keys.

    The key is also computed by status, where importing Gemmi is unnecessary.
    """
    if (
        cfg.model != 1
        or cfg.chain
        or cfg.keep_hetero
        or cfg.keep_waters
        or cfg.altloc != "first"
        or path.suffix.lower() not in {".pdb", ".ent"}
    ):
        return True
    with path.open("rb") as stream:
        for line in stream:
            if line.startswith((b"HETATM", b"MODEL ")):
                return True
            if line.startswith(b"ATOM  ") and (
                line[16:17] != b" " or line[17:20] in {b"HOH", b"WAT", b"DOD", b"H2O"}
            ):
                return True
    return False


def filtered_pdb(cfg: ReceptorConfig, path: Path) -> str:
    """Return one model with unambiguous chain, residue and atom identities."""
    try:
        import gemmi
    except ImportError as exc:
        raise DependencyMissing(
            "Gemmi is required for receptor filtering.",
            details={"package": "gemmi", "extra": "chem"},
        ) from exc

    try:
        structure = gemmi.read_structure(str(path), format=gemmi.CoorFormat.Detect)
    except OSError as exc:
        raise InputUnreadable(
            f"Cannot read {path}.", details={"path": str(path)}
        ) from exc
    except (ValueError, RuntimeError) as exc:
        raise InputFormatInvalid(
            f"Cannot parse receptor {path}.",
            details={"path": str(path), "supported": ["PDB", "mmCIF"]},
            hint="Ask the human for a valid PDB or mmCIF receptor structure.",
        ) from exc

    if cfg.model > len(structure):
        raise InputFormatInvalid(
            f"Receptor model {cfg.model} is unavailable.",
            details={"path": str(path), "models": len(structure), "model": cfg.model},
            hint="Choose a 1-based --model index present in the receptor file.",
        )
    for i in reversed(range(len(structure))):
        if i != cfg.model - 1:
            del structure[i]
    model = structure[0]
    wanted = set(cfg.chain)
    available = {chain.name for chain in model}
    if wanted - available:
        raise InputFormatInvalid(
            "Requested receptor chains are missing from the selected model.",
            details={
                "missing": sorted(wanted - available),
                "available": sorted(available),
            },
            hint="Check --model and choose --chain values from details.available.",
        )

    hetero = {name.upper() for name in cfg.keep_hetero}
    for i in reversed(range(len(model))):
        chain = model[i]
        if wanted and chain.name not in wanted:
            del model[i]
            continue
        if len(chain.name) > 1:
            raise InputFormatInvalid(
                "Meeko's PDB input requires single-character chain IDs.",
                details={"chain": chain.name},
                hint="Ask the human for a receptor with single-character chain IDs.",
            )
        for j in reversed(range(len(chain))):
            res = chain[j]
            if res.is_water():
                keep = cfg.keep_waters
            else:
                keep = res.het_flag != "H" or res.name.upper() in hetero
            if not keep:
                del chain[j]
                continue

            # Choose once per residue so that A and B side chains cannot mix.
            # Atoms with a blank alternate location are common to every choice.
            chosen: str = cfg.altloc
            if chosen == "first":
                chosen = next((a.altloc for a in res if a.has_altloc()), "none")
            for k in reversed(range(len(res))):
                atom = res[k]
                if atom.has_altloc() and atom.altloc != chosen:
                    del res[k]
                else:
                    atom.altloc = "\0"
            if not len(res):
                del chain[j]

    structure.remove_empty_chains()
    if not model.count_atom_sites():
        raise InputFormatInvalid(
            "No receptor atoms remain after filtering.",
            details={"path": str(path), "model": cfg.model, "chain": cfg.chain},
            hint="Check --chain, --model, --altloc and the HETATM selection.",
        )
    return structure.make_minimal_pdb()
