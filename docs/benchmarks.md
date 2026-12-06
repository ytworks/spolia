# Measurements behind spolia's defaults

Numbers here were measured, not assumed. Reproduce them with
`scripts/probe_exhaustiveness.py` (needs `[chem,vina]` and a prepared
receptor).

## Docking exhaustiveness: 16, not Vina's 8 and not 32

Eight fragment-like molecules docked into the 1IEP pocket fixture
(`fixtures/receptor/pocket.pdb`), `cpu=1`, `seed=42`, best intermolecular
score in kcal/mol and single-core wall time:

| fragment | exh 8 | exh 16 | exh 32 | gain, 32 over 8 |
|---|---|---|---|---|
| `c1ccc2[nH]ccc2c1` | -6.432 / 1.95s | -6.432 / 3.72s | -6.432 / 7.43s | +0.000 |
| `Cc1ccc(N)cc1` | -5.968 / 2.62s | -5.968 / 5.01s | -5.968 / 10.07s | +0.000 |
| `CNCc1ccccc1` | -6.423 / 3.84s | -6.423 / 7.51s | -6.423 / 15.16s | +0.000 |
| `c1ccncc1C(N)=O` | -5.793 / 2.93s | -5.793 / 6.38s | -5.793 / 11.53s | +0.000 |
| `O=C(O)c1ccc(Cl)cc1` | -6.913 / 4.03s | -6.913 / 7.93s | -6.919 / 15.61s | +0.006 |
| `C1CC1S(=O)(=O)N` | -4.509 / 2.93s | -4.509 / 6.20s | -4.509 / 11.70s | +0.000 |
| `Fc1ccc(cc1)C#N` | -6.203 / 2.00s | -6.203 / 3.94s | -6.205 / 7.77s | +0.002 |
| `CC1=NOC(C)=C1Br` | -5.042 / 1.95s | -5.042 / 3.81s | -5.043 / 7.37s | +0.001 |

Mean per ligand: **2.78s at exh 8, 5.56s at exh 16, 10.83s at exh 32.**

Raising exhaustiveness from 8 to 32 improved the best score by a mean of
**+0.001 kcal/mol** (worst case +0.006) while costing **3.9x** the compute. No
fragment improved by more than 0.006. For scale, Vina's error against
experiment is 2-3 kcal/mol and spolia treats sub-0.5 kcal/mol differences as
noise — so the gain is roughly two orders of magnitude below the threshold at
which it could mean anything.

**Default: `--exhaustiveness 16`.** Search at 8 had already converged on every
probe fragment; 16 keeps a 2x margin for the more flexible end of
Rule-of-Three space (up to 3 rotatable bonds) at half the cost of 32, which
measurably buys nothing. Raise it only with a measurement that justifies it.

Budget at exh 16: 5,000 fragments on 128 cores is roughly **4 minutes** of
docking.

## Affinity maps: compute once, load per worker

For the 18.7 x 26.7 x 23.5 A fixture box at the default 0.375 A spacing:

- `compute_vina_maps` + `write_maps`: **2.9s**, producing **20 files / 29 MiB**
- `load_maps` in a fresh process: **0.57s**

Maps depend only on the receptor and the box, not on ligand atom types, so they
are computed once in the parent and loaded by each worker. The saving is per
*worker*, not per ligand (about 2.3s each), which matters mainly because it
also pins every pose to byte-identical maps.

The 29 MiB is resident per worker, so memory scales with `--jobs`: ~3.7 GiB at
128 workers for this box, more for a larger one. `--jobs 0` sizes itself to the
cgroup quota, but on a memory-constrained host set it explicitly.

`write_maps` requires its output directory to exist and raises an **uncaught
C++ `file_error` that aborts the process** if it does not, so spolia creates it
first.

## Reproducibility

`cpu=1` with a fixed seed is byte-identical across runs; a different seed moves
the best score by ~0.004 kcal/mol on the probe set. spolia pins `cpu=1` and
parallelizes across processes, which is also the faster arrangement.

## Pose coordinates include polar hydrogens

`poses(coordinates_only=True)` returns the **PDBQT** atoms, not just heavy
atoms: Meeko merges non-polar hydrogens but keeps polar ones. On the probe set
the array held 8-11 atoms for molecules with 7-10 heavy atoms. Clash counting
and ligand-efficiency normalization must therefore filter by PDBQT atom type
rather than trusting the array length.
