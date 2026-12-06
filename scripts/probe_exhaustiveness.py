"""Measure what docking exhaustiveness actually buys for fragments.

Produced the table in ``docs/benchmarks.md``, which is why spolia defaults to
``--exhaustiveness 16`` rather than Vina's 8 or the 32 originally planned.

Usage::

    spolia receptor prepare --pdb fixtures/receptor/pocket.pdb \
        --center-x 15.614 --center-y 53.38 --center-z 15.455 \
        --size-x 18.7 --size-y 26.7 --size-z 23.5 --json
    # then point SPOLIA_PROBE_MAPS at the written map prefix
    python scripts/probe_exhaustiveness.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

MAPS = os.environ.get("SPOLIA_PROBE_MAPS", "maps/receptor")
OUT = Path(os.environ.get("SPOLIA_PROBE_OUT", "exh_results.json"))
EXHAUSTIVENESS = (8, 16, 32)
WORKERS = int(os.environ.get("SPOLIA_PROBE_WORKERS", "24"))

SMILES = [
    "c1ccc2[nH]ccc2c1",
    "Cc1ccc(N)cc1",
    "CNCc1ccccc1",
    "c1ccncc1C(N)=O",
    "O=C(O)c1ccc(Cl)cc1",
    "C1CC1S(=O)(=O)N",
    "Fc1ccc(cc1)C#N",
    "CC1=NOC(C)=C1Br",
]


def job(args: tuple[str, int]) -> dict[str, Any]:
    from vina import Vina

    from spolia.chem.conformers import embed
    from spolia.chem.pdbqt import to_pdbqt
    from spolia.chem.standardize import standardize

    smiles, exhaustiveness = args
    std = standardize(smiles)
    assert std is not None
    text = to_pdbqt(embed(std.mol, inchikey=std.inchikey))

    v = Vina(sf_name="vina", cpu=1, seed=42, verbosity=0)
    v.load_maps(MAPS)
    v.set_ligand_from_string(text)
    start = time.time()
    v.dock(exhaustiveness=exhaustiveness, n_poses=20)
    elapsed = time.time() - start

    energies = v.energies(n_poses=20, energy_range=5.0)
    poses = v.poses(n_poses=20, energy_range=5.0, coordinates_only=True)
    return {
        "smiles": smiles,
        "exhaustiveness": exhaustiveness,
        "seconds": round(elapsed, 2),
        # Column 1 is the intermolecular term, which is what a set score sums.
        "best_inter": round(float(energies[0][1]), 3),
        "n_poses": len(energies),
        # Includes polar hydrogens, not just heavy atoms.
        "pdbqt_atoms": int(poses.shape[1]),
    }


def main() -> None:
    tasks = [(s, e) for s in SMILES for e in EXHAUSTIVENESS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(job, tasks))
    OUT.write_text(json.dumps(results, indent=1) + "\n")

    by_smiles: dict[str, dict[int, dict[str, Any]]] = {}
    for r in results:
        by_smiles.setdefault(r["smiles"], {})[r["exhaustiveness"]] = r
    print(f"{'fragment':24s}" + "".join(f"{f'exh {e}':>20s}" for e in EXHAUSTIVENESS))
    totals = dict.fromkeys(EXHAUSTIVENESS, 0.0)
    for smiles, row in by_smiles.items():
        line = f"{smiles:24s}"
        for e in EXHAUSTIVENESS:
            line += f"  {row[e]['best_inter']:9.3f}/{row[e]['seconds']:6.2f}s"
            totals[e] += row[e]["seconds"]
        print(line)
    n = len(by_smiles)
    print(
        "\nmean seconds per ligand: "
        + ", ".join(f"exh {e}={totals[e] / n:.2f}s" for e in EXHAUSTIVENESS)
    )
    gains = [
        row[EXHAUSTIVENESS[0]]["best_inter"] - row[EXHAUSTIVENESS[-1]]["best_inter"]
        for row in by_smiles.values()
    ]
    print(
        f"exh {EXHAUSTIVENESS[-1]} vs {EXHAUSTIVENESS[0]} gain (kcal/mol): "
        f"mean={sum(gains) / len(gains):+.3f} max={max(gains):+.3f}"
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
