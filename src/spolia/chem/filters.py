"""Fragment-likeness filters.

Rule-of-Three plus element and charge guards. Every rejection records *which*
rule fired, because "I imported 52,000 and got 400" is otherwise undebuggable
by an agent -- the import envelope reports per-rule attrition counts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from spolia.config.models import LibraryImportConfig

#: Order matters only for attribution: the first failing rule is reported.
RULE_ORDER = (
    "elements",
    "heavy_atoms_min",
    "heavy_atoms_max",
    "mw_min",
    "mw_max",
    "logp_max",
    "hbd_max",
    "hba_max",
    "rotb_max",
    "tpsa_max",
    "max_abs_charge",
    "pains",
)


@dataclass(frozen=True, slots=True)
class Props:
    """Cheap descriptors, computed once per molecule."""

    mw: float
    logp: float
    hbd: int
    hba: int
    rotb: int
    tpsa: float
    heavy_atoms: int
    formal_charge: int
    elements: frozenset[str]

    def to_row(self) -> dict[str, Any]:
        return {
            "mw": round(self.mw, 3),
            "logp": round(self.logp, 3),
            "hbd": self.hbd,
            "hba": self.hba,
            "rotb": self.rotb,
            "tpsa": round(self.tpsa, 2),
            "heavy_atoms": self.heavy_atoms,
            "formal_charge": self.formal_charge,
        }


@lru_cache(maxsize=1)
def _descriptors() -> Any:
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

    return (Descriptors, Crippen, rdMolDescriptors)


def compute_props(mol: Any) -> Props:
    Descriptors, Crippen, rdMD = _descriptors()
    return Props(
        mw=Descriptors.MolWt(mol),
        logp=Crippen.MolLogP(mol),
        hbd=rdMD.CalcNumHBD(mol),
        hba=rdMD.CalcNumHBA(mol),
        rotb=rdMD.CalcNumRotatableBonds(mol),
        tpsa=rdMD.CalcTPSA(mol),
        heavy_atoms=mol.GetNumHeavyAtoms(),
        formal_charge=sum(a.GetFormalCharge() for a in mol.GetAtoms()),
        elements=frozenset(a.GetSymbol() for a in mol.GetAtoms()),
    )


@lru_cache(maxsize=1)
def _pains_catalog() -> Any:
    from rdkit.Chem import FilterCatalog

    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


def check(
    mol: Any,
    props: Props,
    cfg: LibraryImportConfig,
) -> str | None:
    """Return the name of the first rule that rejects this molecule, else None.

    Hydrogens are excluded from the element check: ``allow_elements`` describes
    heavy atoms, and an explicit-H molecule must not be rejected for it.
    """
    if cfg.allow_elements:
        allowed = set(cfg.allow_elements) | {"H"}
        if not props.elements <= allowed:
            return "elements"
    if props.heavy_atoms < cfg.heavy_atoms_min:
        return "heavy_atoms_min"
    if props.heavy_atoms > cfg.heavy_atoms_max:
        return "heavy_atoms_max"
    if abs(props.formal_charge) > cfg.max_abs_charge:
        return "max_abs_charge"
    if not cfg.rule_of_three:
        return _pains_rule(mol, cfg)
    if props.mw < cfg.mw_min:
        return "mw_min"
    if props.mw > cfg.mw_max:
        return "mw_max"
    if props.logp > cfg.logp_max:
        return "logp_max"
    if props.hbd > cfg.hbd_max:
        return "hbd_max"
    if props.hba > cfg.hba_max:
        return "hba_max"
    if props.rotb > cfg.rotb_max:
        return "rotb_max"
    if props.tpsa > cfg.tpsa_max:
        return "tpsa_max"
    return _pains_rule(mol, cfg)


def _pains_rule(mol: Any, cfg: LibraryImportConfig) -> str | None:
    if cfg.pains and _pains_catalog().HasMatch(mol):
        return "pains"
    return None


class Attrition:
    """Per-rule rejection counter, reported in the import envelope."""

    def __init__(self) -> None:
        self._counter: Counter[str] = Counter()

    def record(self, rule: str) -> None:
        self._counter[rule] += 1

    @property
    def total(self) -> int:
        return sum(self._counter.values())

    def to_dict(self) -> dict[str, int]:
        """Ordered by RULE_ORDER so the report reads consistently."""
        known = {r: self._counter[r] for r in RULE_ORDER if self._counter[r]}
        extra = {
            k: v for k, v in sorted(self._counter.items()) if k not in set(RULE_ORDER)
        }
        return {**known, **extra}

    def worst_rule(self) -> str | None:
        return self._counter.most_common(1)[0][0] if self._counter else None
