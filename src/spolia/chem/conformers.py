"""3D conformer generation.

SMILES -> ETKDGv3 embedding -> force-field minimization. One conformer is the
default: Vina samples torsions itself, so extra conformers only buy ring and
pyramidal-nitrogen diversity.

Determinism: the embedding seed is derived from the molecule's own InChIKey, not
from its position in the library, so partial re-runs and resharding reproduce
exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spolia.core.hashing import derive_seed


@dataclass(frozen=True, slots=True)
class EmbedParams:
    num_confs: int = 1
    etkdg_version: int = 3
    embed_max_iters: int = 400
    prune_rms: float = 0.5
    forcefield: str = "mmff94s"
    ff_max_iters: int = 500
    add_hydrogens: bool = True


class ConformerError(RuntimeError):
    """Embedding or minimization failed for this molecule."""


def _etkdg(version: int, seed: int, params: EmbedParams) -> Any:
    from rdkit.Chem import rdDistGeom

    factory = {
        1: rdDistGeom.ETKDG,
        2: rdDistGeom.ETKDGv2,
        3: rdDistGeom.ETKDGv3,
    }[version]
    ps: Any = factory()  # RDKit exposes mutable parameters through its C++ bindings.
    ps.randomSeed = seed
    ps.maxIterations = params.embed_max_iters
    ps.useRandomCoords = False
    if params.num_confs > 1 and params.prune_rms > 0:
        ps.pruneRmsThresh = params.prune_rms
    return ps


def embed(
    mol: Any,
    *,
    inchikey: str,
    params: EmbedParams | None = None,
) -> Any:
    """Return a molecule with explicit Hs and at least one 3D conformer."""
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

    params = params or EmbedParams()
    seed = derive_seed("etkdg.v1", inchikey, params.etkdg_version)

    work = Chem.AddHs(Chem.Mol(mol)) if params.add_hydrogens else Chem.Mol(mol)
    ps = _etkdg(params.etkdg_version, seed, params)
    cids = list(rdDistGeom.EmbedMultipleConfs(work, numConfs=params.num_confs, params=ps))
    if not cids:
        # Distance-geometry can fail on strained or heavily constrained inputs;
        # random starting coordinates usually succeed where it does not.
        ps = _etkdg(params.etkdg_version, seed, params)
        ps.useRandomCoords = True
        cids = list(
            rdDistGeom.EmbedMultipleConfs(work, numConfs=params.num_confs, params=ps)
        )
    if not cids:
        raise ConformerError("ETKDG could not generate a 3D conformer")

    if params.forcefield != "none":
        try:
            _minimize(work, params, rdForceFieldHelpers)
        except Exception as exc:
            raise ConformerError(
                f"{params.forcefield} minimization failed: {exc}"
            ) from exc
    return work


def _minimize(mol: Any, params: EmbedParams, helpers: Any) -> None:
    if params.forcefield.startswith("mmff"):
        variant = "MMFF94s" if params.forcefield == "mmff94s" else "MMFF94"
        if helpers.MMFFHasAllMoleculeParams(mol):
            helpers.MMFFOptimizeMoleculeConfs(
                mol, maxIters=params.ff_max_iters, mmffVariant=variant
            )
            return
        # MMFF lacks parameters for some elements; UFF covers the periodic table.
        if helpers.UFFHasAllMoleculeParams(mol):
            helpers.UFFOptimizeMoleculeConfs(mol, maxIters=params.ff_max_iters)
            return
        raise ConformerError(
            f"neither {variant} nor UFF has parameters for this molecule"
        )
    if params.forcefield == "uff":
        if not helpers.UFFHasAllMoleculeParams(mol):
            raise ConformerError("UFF has no parameters for this molecule")
        helpers.UFFOptimizeMoleculeConfs(mol, maxIters=params.ff_max_iters)
