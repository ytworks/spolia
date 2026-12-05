# spolia

Find a **set of 3-5 Enamine fragments that together cover a binding pocket**,
using AutoDock Vina for docking and a deterministic combinatorial solver for
set selection. The output is a ranked list of complementary fragment sets to
use as seeds for fragment linking or merging — not a single best hit.

spolia is built to be driven by an AI agent: stdout is always exactly one JSON
object, exit codes are stable and documented, every stage is idempotent and
resumable, and `spolia schema --json` describes the whole CLI to its caller.
Humans get `--text`.

## Status

Working end to end. One command takes a fragment library to ranked, ranked
fragment sets with reports:

```bash
spolia run --config spolia.toml --json
```

On the bundled 40-fragment fixture against the 1IEP pocket that is about 15
seconds on 128 cores: 30 fragments survive import, dock into 598 poses, and
yield 22 diverse 3-fragment sets found by exhaustive search
(`optimality: proven`).

## Install

The container is the recommended route: AutoDock Vina's PyPI wheels are
x86_64-only, while conda-forge covers linux/amd64, linux/arm64 and macOS, so
the image bundles a consistent RDKit + Boost + Vina stack.

```bash
docker run --rm --user $(id -u):$(id -g) \
  -v "$PWD/work":/work \
  -v /data/enamine:/data/library:ro \
  ghcr.io/ytworks/spolia:latest doctor --json
```

`doctor` is the canonical "is my setup right" call: it checks the Vina backend,
the chemistry stack, the cgroup-aware core count, free disk, and whether SQLite
WAL works on the filesystem you mounted (it does not on NFS, and that is worth
knowing before hour nine of a docking run).

From source:

```bash
uv venv && uv pip install -e ".[chem,vina,dev]"
spolia doctor --json      # verifies vina, rdkit, cores, disk, SQLite WAL
```

## Quickstart

Two inputs must come from you; spolia will not invent them (see
[Scientific caveats](#scientific-caveats)):

1. an Enamine fragment SD file, downloaded from
   <https://enamine.net/fragments>, and
2. the docking box — center and size. spolia has no pocket detection.

```bash
spolia config init \
  --library-sdf /data/library/Enamine_Fragment_Library.sdf \
  --receptor-pdb /data/receptor/7xyz.pdb \
  --center-x 12.4 --center-y -3.1 --center-z 8.8 \
  --size-x 22 --size-y 22 --size-z 22 \
  --set-size 3 --json

spolia status --json          # tells you the next valid command
```

## How it works

```
[Enamine SDF] --import--> [SMILES CSV] --prepare--> [ligand pdbqt cache]
                                                           |
[PDB + box] --receptor prepare--> [receptor pdbqt] --+--> Stage A: dock all
                                                     |     (maps computed once)
                                                     v
                                              [pose cache: SQLite]
                                                     |
                                                     v
                                              Stage B: k-set selection
                                                     |
                                                     v
                                  JSON / complex PDB+SDF / CSV / HTML
```

**Stage A** docks every fragment once and caches all poses. It is the expensive
part and it runs once. **Stage B** selects the best k-fragment set from those
cached poses with no re-docking, so changing a scoring weight or `--set-size`
re-runs in seconds rather than hours.

## How the set is chosen

Optuna is the only optimizer. That makes one question unavoidable: how do you
know the answer is good? Two ways, and spolia always says which one you got.

**When the encoded search space is small enough, it is enumerated.** The
encoding is deliberately aggressive — sub-pocket assignments are enumerated
outside Optuna, and only the top `--per-subpocket` poses per region are
considered — so a 3-fragment problem typically comes to a few thousand points.
`--sampler auto` computes that size and picks Optuna's `BruteForceSampler`
whenever it fits `--bruteforce-budget`, which reports `optimality: proven`.

**When it does not fit, you get `optimality: not_proven` and a warning saying
so.** TPE has been measured scoring *identically to random search* on this
problem shape, so `--compare` runs random as a control and warns when the
sampler is not earning its budget. A third warning fires when the best set
first appeared in the last tenth of the run, which means the search was still
improving when it stopped.

Proven optimality is **within the shortlist**, never within the library. Every
report says so, and reports what was searched.

Fragments get `--num-modes 20 --energy-range 5.0` rather than Vina's
defaults, because the defaults truncate by energy and discard exactly the
alternative-site poses a coverage objective exists to find.
`--exhaustiveness` defaults to 16 on the strength of a measurement rather than
a hunch: 32 bought a mean of 0.001 kcal/mol over 8 across eight probe
fragments while costing 3.9x the compute. See
[`docs/benchmarks.md`](docs/benchmarks.md).

## Scientific caveats

These are limitations of the method, not of the implementation, and they are
repeated in every report:

- **The set score is not a predicted affinity.** Vina affinities are not
  additive across separate ligands — each already contains its own desolvation
  and buried-surface terms, so summing them double-counts. The score ranks
  candidate seeds; it is not in kcal/mol and the output never labels it ΔG.
- **You are optimizing inside the noise floor.** Vina's error against
  experiment is ~2-3 kcal/mol, and the whole dynamic range for 8-22 heavy-atom
  fragments is about -3.5 to -7.0. Differences below ~0.5 kcal/mol are not
  information, which is why spolia reports the top 30 sets rather than a winner.
- **Docking is weakest exactly here.** Enrichment degrades below MW 300 because
  scoring functions are calibrated on drug-sized ligands. Ligand-efficiency
  normalization is therefore on by default, and a Vinardo consensus option is
  available.
- **A 3-5 fragment set is not one drug-like molecule.** k=5 implies roughly 83
  heavy atoms (MW ~1150); even k=3 gives ~49. Read a set as a map of
  complementary sub-pocket hypotheses and growth vectors.
- **The receptor is rigid**, so which sub-pockets exist is a property of the one
  conformer you supplied.

## Documentation

- [`AGENTS.md`](AGENTS.md) — the protocol for agent callers. Start here if you
  are one.
- [`docs/cli.md`](docs/cli.md) — full flag reference (generated).
- [`docs/errors.md`](docs/errors.md) — every error code and its recovery
  command (generated).

## License

Apache-2.0. See [LICENSE](LICENSE). Enamine fragment libraries are not
distributed with spolia; download them from Enamine under their terms.
