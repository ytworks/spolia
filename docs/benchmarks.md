# Measurements behind spolia's defaults

The docking probes use `scripts/probe_exhaustiveness.py` with `[chem,vina]`
and a prepared receptor. The selection measurements use the fixtures below.

## Receptor regions and search size

The Linux container run in the README used the 1IEP receptor and box in
`docker/smoke.json`, `fixtures/library/fragments40.smi`, seed 42 and
exhaustiveness 16. With the 598 saved Vina poses and a set size of three,
the default 20 blocked directions and 1 Å grid yielded one connected cavity.
All 231 voxels were assigned to five regions of 80, 55, 47, 28 and 21 voxels.
The nearest two centres were 4.84 Å apart. Four regions had shortlisted poses.

| Per region | Shortlisted | Unassigned within shortlist | Points evaluated | Infeasible | Feasible | Coverage of rank 1 |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 33 | 2 | 2,607 | 2,261 | 346 | 64.07% |
| 16 | 57 | 2 | 11,735 | 10,805 | 930 | 57.14% |

Both searches exhausted the encoded space. The default weight of zero on
voxel coverage allows a higher-scoring set to cover fewer voxels. These
counts are specific to the poses from that run. The separately recorded
`fixtures/cache/poses.sqlite` has different pose coordinates and scores.

For a capacity check, fill each region with 16 poses and add 8 unassigned
poses. With three slots and at most one pose per labelled region, five
regions give 63,736 points and eight give 290,360. The default budget of
150,000 selects exhaustive search for the first case and TPE for the second.
These counts come from the encoding before geometric feasibility checks.

## Consensus score scale

The small `docker/smoke.json` run with `dock.score_fn = "consensus"` stored
60 paired scores. A positive Vinardo score excluded one pose and the Vina
cutoff excluded another 26. Independent midrank calculations over the 33
eligible poses matched the reported qualities to four decimal places.
Nine poses reached the shortlist, with 29 encoded pairs and 11 feasible pairs.

To reproduce the comparison, pair scores by dock key and mode index.
The per-fragment `best_inter` uses Vina mode 0 by total score, while
`best_vinardo` uses the lowest intermolecular rescore across modes. The
corresponding ligand efficiencies can therefore describe different poses.

For the first ranked pair, the two percentile-based qualities summed to
1.4844. Region coverage contributed 1.5 and link coverage contributed 1.0,
giving 3.9844 before division by two. A pair can contribute at most 2 from
the quality term, so these weights can give geometry more influence than
the pose rankings. This check verifies the score calculation. Measuring
predictive accuracy would require independent reference data.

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

At exhaustiveness 16, 5,000 fragments on 128 cores take roughly **4 minutes**
under the estimate below, including the grid loads.

## Affinity maps and time estimates

For the 18.7 x 26.7 x 23.5 A fixture box at the default 0.375 A spacing:

- `compute_vina_maps` + `write_maps`: **2.9s**, producing **20 files / 29 MiB**
- `load_maps` in a fresh process: **0.57s**

The parent builds each missing map set once per receptor, box and scoring
function. Workers validate the primary maps on startup. The
[Vina 1.2.7 Python API](https://github.com/ccsb-scripps/AutoDock-Vina/blob/v1.2.7/build/python/vina/vina.py)
accepts a seed when constructing the engine. To keep each ligand's seed
independent of worker assignment, the worker creates a fresh engine and
reloads the same maps for every ligand. Consensus also loads a separate
Vinardo map set once per worker for rescoring all docked poses.

The benchmark timer starts after loading the maps. For a dry run with no
usable timing history, spolia adds 0.6 s per ligand to the extrapolated
search time. Historical per-ligand times already include that load. The
estimate divides the total ligand time by the number of active workers
and adds 2.9 s for each missing grid set plus 0.6 s per set for parallel
worker startup. A fully cached run reports zero. A first run can take
longer due to rescoring, uneven task durations or I/O contention.

At 29 MiB per map set, 128 workers hold roughly 3.6 GiB of maps on this
box, or about twice that for consensus. `--jobs 0` sizes itself to the
cgroup quota. On a memory-constrained host set it explicitly.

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
