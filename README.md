# spolia

[![CI](https://github.com/ytworks/spolia/actions/workflows/ci.yml/badge.svg)](https://github.com/ytworks/spolia/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue.svg)](pyproject.toml)

**English** | [日本語](README.ja.md)

Find a **set of 3-5 fragments that together cover a binding pocket**, drawn from
a commercial fragment library — Enamine's, or any SMILES/SDF set you have.
spolia docks every fragment once with AutoDock Vina, then runs a set-selection
step that enumerates the shortlist exhaustively when it fits a budget and tells
you when it did not. The output is a ranked list of complementary fragment sets
to use as seeds for fragment linking or merging — not a single best hit, and not
a linked molecule.

spolia is built to be driven by an AI agent: stdout is always exactly one JSON
object, exit codes are stable and documented, every stage is idempotent and
resumable, and `spolia schema --json` describes the whole CLI to its caller.
Humans get `--text`.

> **Status: v0.1.0, unreleased.** No tag has been cut, so there is nothing on
> PyPI or ghcr.io yet — install from source. What is held stable is the CLI
> contract: one JSON object on stdout, the exit codes, and `spolia schema
> --json`. The Python API is not, and will change.

Driving spolia from an agent? [`AGENTS.md`](AGENTS.md) is the contract; this
README is the method.

## What a run produces

One ranked set, as it appears in `report.json` (trimmed):

```json
{
  "score_per_fragment": 8.0848,
  "feasible": true,
  "fragments": [
    {"smiles": "O=C(O)c1ccc(Cl)cc1",   "inter": -5.636, "ligand_efficiency": 0.5636, "subpocket": 1},
    {"smiles": "c1ccc(-c2cc[nH]n2)cc1", "inter": -5.501, "ligand_efficiency": 0.5001, "subpocket": 1},
    {"smiles": "c1ccc2ncccc2c1",        "inter": -6.905, "ligand_efficiency": 0.6905, "subpocket": 2}
  ],
  "terms": {"quality_sum": 23.0545, "overlap_penalty": 0.8,
            "subpocket_coverage": 1.0, "link_coverage": 0.5},
  "geometry": {"clashes": 2, "min_centroid_dist": 7.241, "subpockets": [1, 1, 2]},
  "implied_linked": {"heavy_atoms": 37, "approx_mw": 492.0, "lead_like_limit": 25,
                     "exceeds_lead_like": true}
}
```

That record is the whole idea: three fragments, where each sits, what each
contributes, and an explicit warning that linking them would give a 37-heavy-atom
molecule — already above lead-like at k=3.

**Measured on 2026-12-10**, `main` at `4f90aff`, installed from source on a
128-core host: `fixtures/library/fragments40.smi` docked into
`fixtures/receptor/pocket.pdb` (a 1,154-atom 1IEP pocket) at `set_size = 3` and
otherwise stock defaults.

| Stage | Result | Time |
|---|---|---|
| `library import` | 40 read → **30 kept** (10 filtered: 5 under the heavy-atom floor, 3 on TPSA, 1 on logP, 1 on elements; 0 parse failures, 0 duplicates) | 0.1 s |
| `library prepare` | 30 ligands embedded and written as PDBQT, 0 failures | 0.5 s |
| `receptor prepare` | 1,154 atoms | 1.0 s |
| `dock run` | 30 fragments → **594 poses**, 0 failures, 30 workers at 5.7 ligands/s (2.5 s of it computing affinity maps: 20 files, 29 MiB resident per worker) | 13 s |
| `subpockets build` | **5 sub-pockets** found from the receptor, of which **2 hold any shortlisted pose** | — |
| `select run` | 594 poses → 71 rejected on `max_affinity` → **32 shortlisted**; encoded space **4,960 points**, searched exhaustively (`optimality: proven`), 4,913 of 4,960 trials infeasible, **19 diverse sets** kept | 61 s |
| `report build` | top 10 sets as `json` + `md` + `html` | 0.3 s |

**76 s end to end, 471 MiB peak RSS.** Note where the time goes: docking 30
fragments took 13 s, and proving optimality over 4,960 points took 61 s. Stage B
is cheap *relative to re-docking*, not cheap in absolute terms.

This run raises one warning, and it is worth reading rather than skipping:
`FEWER_SUBPOCKETS_THAN_SET_SIZE` — only 2 of the 5 sub-pockets hold a
shortlisted pose while `--set-size` is 3, so exclusivity could not be enforced
and two fragments share sub-pocket 1 (visible as `"subpockets": [1, 1, 2]`
above). On a small fixture that is the correct outcome, not a defect; on a real
target it is the signal to lower `--set-size` or supply your own regions.

## Install

**From source — the path that works today.**

```bash
git clone https://github.com/ytworks/spolia && cd spolia
uv venv && uv pip install -e ".[chem,vina]"
spolia doctor --json
```

AutoDock Vina's PyPI wheels are **x86_64-only**. On arm64 Linux or Apple
Silicon, drop `vina` from the extras and use the container below, or install
Vina from conda-forge, which covers linux/amd64, linux/arm64 and macOS.

**Container, built locally.**

```bash
make image        # docker build -f docker/Dockerfile -t spolia:dev .

docker run --rm --user $(id -u):$(id -g) \
  -v "$PWD/work":/work \
  -v /data/enamine:/data/library:ro \
  spolia:dev doctor --json
```

The image bundles a consistent RDKit + Boost + Vina stack from conda-forge for
the reason above, and pins `OMP_NUM_THREADS` and friends to 1 so that N docking
workers do not each spawn their own BLAS pool.

> **Nothing is published yet.** There is no PyPI package and no `ghcr.io` image,
> because no release tag has been cut.
> [`.github/workflows/release.yml`](.github/workflows/release.yml) publishes both
> on the first `v*` tag — PyPI by trusted publishing, and a multi-arch image to
> `ghcr.io/ytworks/spolia` with provenance and an SBOM. Until then: source, or
> build the image.

`doctor` is the canonical "is my setup right" call, whichever route you took. It
checks the Vina backend, the chemistry stack, the cgroup-aware core count, free
disk, and whether SQLite WAL works on the filesystem you mounted — it does not
on NFS, and that is worth knowing before hour nine of a docking run.

One `doctor` finding is expected from a source install and is **not** a missing
dependency: it exits 6 reporting that the BLAS/OpenMP thread pins are unset.
That is a performance guard. Either use the container, which bakes them in, or:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

## Quickstart

Two inputs must come from you, and spolia will not invent either (see
[Scientific caveats](#scientific-caveats)):

1. **A fragment library.** An Enamine fragment SD file, downloaded from
   <https://enamine.net/fragments> — or any `.sdf` / `.smi` set. spolia never
   fetches a library: an unattended download yields an HTML login page saved as
   `.sdf`, which is worse than failing.
2. **The docking box** — center and size. spolia has no pocket detection and no
   box measurement, by design. A fabricated box produces confident, worthless
   results.

```bash
spolia config init \
  --library-sdf /data/library/Enamine_Fragment_Library.sdf \
  --receptor-pdb /data/receptor/7xyz.pdb \
  --center-x 12.4 --center-y -3.1 --center-z 8.8 \
  --size-x 22 --size-y 22 --size-z 22 \
  --set-size 3 --json

spolia status --json          # read result.next_commands
spolia run --config spolia.toml --json
```

`spolia status` is read-only, never takes the workdir lock, works while another
process is mid-dock, and always answers. Asked in an empty directory it returns
no `next_commands` and instead explains every stage:

```json
{"stage": "receptor-prepare",
 "reason": "box_not_provided",
 "hint": "Ask the human for the docking box, then: spolia receptor prepare
          --pdb <file> --center-x <X> ... Do not infer the box from the PDB."}
```

That is the loop: run `status`, run what it tells you, repeat. It terminates —
when there is nothing to suggest, every stage appears in `blocked[]` with a
reason and a hint naming either a command or a question for a human.

You now have a pipeline that runs. Where to go next:

| If you are… | Read |
|---|---|
| deciding whether the method is sound | [How it works](#how-it-works) → [How the set is chosen](#how-the-set-is-chosen) → [Why these defaults](#why-these-defaults) → [Scientific caveats](#scientific-caveats) |
| writing an agent or a script | [`AGENTS.md`](AGENTS.md), then `spolia schema --json`. Do not parse `--help`. |
| looking for one flag | [`docs/cli.md`](docs/cli.md), or `spolia schema --json` |

## How it works

```
[fragment SDF/SMI] --import--> [SMILES manifest] --prepare--> [ligand pdbqt cache]
                                                                      |
                                                                      v
[PDB + box] --receptor prepare--> [receptor pdbqt] --+--> Stage A: dock all
                                                     |      (maps computed once)
                                                     |              |
                                                     |              v
                                                     |      [pose cache: SQLite]
                                                     |              |
                                                     +--> [sub-pockets] --+
                                                                          |
                                                                          v
                                                          Stage B: k-set selection
                                                                          |
                                                                          v
                                            JSON / Markdown / HTML / CSV / SDF /
                                                    receptor-plus-fragments PDB
```

**Stage A** docks every fragment once and caches all poses. It is the expensive
part and it runs once. **Stage B** selects the best k-fragment set from those
cached poses with no re-docking, so changing a scoring weight or `--set-size`
re-runs without touching the pose cache — 61 s on the fixture above, against 13 s
of docking that does not have to happen again. On a real library that trade is
minutes against hours.

Selection depends on **two** independent prerequisites, which is why this is a
DAG and not a line: the pose cache, and the sub-pocket decomposition. Both come
from stages you can run and inspect on their own.

## How the set is chosen

The score of a set `S` of `k` poses, reported as `F(S)/k`:

```
F(S) = Σ qᵢ(λ)                     pose quality, blended toward ligand efficiency
     − w_c · Σᵢ<ⱼ Φ(i,j)           overlap, normalized by the smaller fragment
     + w_s · C_sub(S)              distinct sub-pockets occupied
     + w_l · C_link(S)             connectivity of the bridgeability graph
     + w_m · Σᵢ<ⱼ [contacts ≥ t]   merge mode only
     + w_v · V(S)                  voxel union — computed and reported, weight 0
```

Two of those terms carry most of the design. **Bridgeability** asks not only
whether two fragments are 3-6 Å apart but whether the straight path between the
closest heavy atoms is clear of the receptor — the occlusion check most tools
omit, and the one that decides whether a linker could physically be built.
**Voxel coverage** is computed, reported, and given weight 0 on purpose: under a
non-overlap constraint the union equals the sum, so optimizing it degenerates
into "pick the biggest fragments" and fights the ligand-efficiency
normalization.

Sub-pockets come from one of three routes. The default, `receptor`, voxelizes
the box, erodes the free space, takes connected components and splits any lobe
wider than ~6 Å — it is independent of the scoring function. `poses` clusters
pose hot spots instead and is **circular by construction**: the hot spots come
from the same scoring function being optimized. spolia says so in its own
output. `file` takes your spheres.

**Optuna is the only optimizer.** That makes one question unavoidable: how do
you know the answer is good? Two ways, and spolia always reports which one you
got.

**When the encoded space is small enough, it is enumerated — and the encoding is
what makes that possible.** Sub-pocket assignments are enumerated outside
Optuna, pose choice is deliberately left out of the space, permutation symmetry
is removed, and only the top `--per-subpocket` poses per region are considered.
The fixture run above came to 4,960 points, well inside the default
`--bruteforce-budget` of 150,000, so `--sampler auto` chose Optuna's
`BruteForceSampler` and reported `optimality: proven`. The real work there is
done by the encoding and by exhaustive search, not by a clever sampler.

**When it does not fit, you get `optimality: not_proven` and a warning saying
so.** On this problem shape, at the sizes measured, TPE scored *identically to
random search* — so `--compare` runs random as a control and warns when the
sampler is not earning its budget. A third warning fires when the best set first
appeared in the last tenth of the run, which means the search was still
improving when it stopped. All three exit 0, so you must read `warnings[]`
rather than trust the exit code.

Proven optimality is **within the shortlist, never within the library**. On the
fixture that shortlist was 32 poses out of 594 docked — 16 per occupied
sub-pocket, at most 3 per fragment, after 71 were rejected for being weaker than
`max_affinity`. Every report states the shortlist it searched.

## Why these defaults

Four defaults differ from the obvious choice, each for a measured reason.
Details and the raw tables are in [`docs/benchmarks.md`](docs/benchmarks.md).

- **`--exhaustiveness 16`**, not Vina's 8 and not 32. Across eight probe
  fragments, raising it from 8 to 32 improved the best score by a mean of
  **0.001 kcal/mol** — worst case 0.006 — while costing **3.9x** the compute.
  Search had already converged at 8; 16 keeps a 2x margin for the flexible end
  of Rule-of-Three space at half the cost of 32.
- **`--num-modes 20 --energy-range 5.0`**, not Vina's 9 and 3.0. The defaults
  truncate by energy and so discard exactly the alternative-site poses that a
  coverage objective exists to find.
- **A 3.0 Å clash cutoff**, not 4.0. C–C contacts sit near 3.4 Å and C–O near
  3.2 Å, so below 3.0 is genuine interpenetration — while a 4.0 Å cutoff would
  penalize the 3.4-4.5 Å contacts you *want* between linkable fragments.
- **`cpu = 1` per dock, always.** Vina with `cpu > 1` is not bit-reproducible
  even with a fixed seed. spolia parallelizes across processes instead, which is
  also the faster arrangement, and derives every seed from a content hash rather
  than an enumeration index.

## Scientific caveats

These are limitations of the method, not of the implementation, and all five are
repeated in every report format:

- **The set score is not a predicted affinity.** Vina scores are not additive
  across separate ligands — each already carries its own desolvation and
  buried-surface terms, so summing them double-counts. The score ranks candidate
  seeds; it is not in kcal/mol and the output never labels it ΔG.
- **You are optimizing inside the noise floor.** Vina's error against experiment
  is 2-3 kcal/mol, and the whole dynamic range for 8-22 heavy-atom fragments is
  roughly −3.5 to −7.0. Differences below ~0.5 kcal/mol are not information,
  which is why `select` keeps the top 30 sets and a report shows the top 10,
  rather than naming a winner.
- **Docking is weakest exactly here.** Enrichment degrades below MW 300 because
  scoring functions are calibrated on drug-sized ligands. Ligand-efficiency
  normalization is therefore on by default, and a Vinardo consensus is available
  via `--score-fn consensus` — but that is a Stage A option baked into the
  docking cache key, so switching it means re-docking, not re-selecting.
- **A fragment set is not one drug-like molecule.** At the median fragment size
  the scoring assumes (16 heavy atoms), linking k fragments with 3-atom linkers
  gives `16k + 3(k−1)` heavy atoms: 54 at k=3, 92 at k=5 (MW ~1220), against a
  lead-like limit of 25. The fixture's best set implies 37 heavy atoms. Every
  report prints this. Read a set as a map of complementary sub-pocket hypotheses
  and growth vectors.
- **The receptor is rigid**, so which sub-pockets exist is a property of the one
  conformer you supplied.

`--set-size` accepts 2-8; 3-5 is the useful range, for the size reason above.
spolia performs **no linking or merging** — `--mode link|merge` only changes
which score terms are active, and `select export --format sdf` writes each
fragment as its own molecule, never a bonded product.

## Commands

30 commands in 7 groups. Seven of them advance the pipeline, and this is the
whole DAG:

| Command | Does | Needs | Gives |
|---|---|---|---|
| `library import` | Standardize, filter and dedupe an input library into a SMILES manifest | — | `library_imported` |
| `library prepare` ⏳ | Generate 3D conformers and PDBQT files | `library_imported` | `ligands_prepared` |
| `receptor prepare` | Convert a receptor PDB plus a box into a docking-ready PDBQT | — | `receptor_prepared` |
| `dock run` ⏳ | Dock all prepared fragments into the box | `receptor_prepared`, `ligands_prepared` | `poses_cached` |
| `subpockets build` | Build and inspect the sub-pocket decomposition | `receptor_prepared` | `subpockets_defined` |
| `select run` | Find the best k-fragment sets from the cached poses | `poses_cached`, `subpockets_defined` | `sets_selected` |
| `report build` | Build report artifacts from a selection | `sets_selected` | `report_built` |

⏳ = long-running; background it and poll. `spolia run` chains all seven from a
config file, and `spolia status` tells you which one is next — so you rarely
invoke them by hand.

The other 23 inspect, export, tune or clean up:

| Group | Verbs | For |
|---|---|---|
| top level | `status`, `doctor`, `schema`, `describe`, `version`, `run` | state and the next command; environment; the machine-readable CLI; one record in full; versions; the whole pipeline |
| `config` | `init`, `show`, `validate` | write `spolia.toml`; print the resolved config with per-key provenance; validate without side effects |
| `library` | `ls` | libraries imported into this workdir |
| `receptor` | `ls` | receptors prepared in this workdir |
| `dock` | `status`, `ls`, `export` | progress while a run is in flight; per-fragment results with ligand efficiency; the best poses as a bonded SDF |
| `select` | `ls`, `show`, `export` | selection runs; one set in full; one set as SDF, a receptor-plus-fragments complex, or a PyMOL script |
| `cache` | `ls`, `stats`, `gc`, `clear`, `migrate` | what each stage holds; sizes plus the compute the pose cache represents; reclaim derived artifacts; clear a named stage; upgrade an older workdir |
| `calibrate` | `run` | tune scoring weights against reference poses, scored on pose recovery rather than on score |

Use `spolia describe --object {fragment,receptor,dock,set,run,subpockets} --id <id>`
rather than stitching a record together from several `ls` calls.

Every flag, type, default and `affects_cache_key` lives in
[`docs/cli.md`](docs/cli.md), generated from the code, or in
`spolia schema --json`. Do not parse `--help`.

## Configuration

`spolia config init` writes a `spolia.toml` that documents itself. Abridged, as
generated:

```toml
# Precedence, highest first: CLI flag > SPOLIA_* env var > this file > default.
# `spolia config show --json` reports where every value came from.
schema_version = "1"

[library.import]
# Enamine fragment SD files are never fetched automatically: an unattended
# download yields an HTML login page saved as .sdf. Ask a human for the path.
input = ["/data/library/Enamine_Fragment_Library.sdf"]
rule_of_three = true

[receptor.box]
# Supplied by a human. spolia has no pocket detection and never guesses a box.
center = { x = 12.4, y = -3.1, z = 8.8 }
size = { x = 22.0, y = 22.0, z = 22.0 }

[dock]
exhaustiveness = 16       # measured: 32 buys ~0.001 kcal/mol for 3.9x cost
num_modes = 20            # not Vina's default 9: keeps alternative-site poses
energy_range = 5.0        # not Vina's default 3.0

[select]
set_size = 3
sampler = "auto"          # exhaustive when the space fits, else TPE
per_subpocket = 16        # keeps the space inside --bruteforce-budget
top_k = 30                # never a single winning set

[select.score]
le_blend = 0.5            # 0 = raw affinity, 1 = pure ligand efficiency
voxel_coverage_weight = 0.0   # reported, not optimized -- see docs
```

The ten sections are `project`, `library.import`, `library.prepare`, `receptor`,
`receptor.box`, `dock`, `select`, `select.score`, `select.constraints` and
`report`. TOML or JSON both work, unknown keys are a hard error with a
`did_you_mean`, and `--config -` reads JSON from stdin.

Every option in `spolia schema --json` carries `affects_cache_key`. Changing one
where that is true invalidates cached work; for `dock run` that can mean hours
of re-docking. The Stage B options — scoring weights, `--set-size`, `--mode`,
`--sampler` — deliberately do not affect the docking cache.

## Driving spolia from an agent

[`AGENTS.md`](AGENTS.md) is the contract. In short:

- **stdout is exactly one JSON object**, on every exit code including failures.
  Compact, single-line, UTF-8, never ANSI. Its keys are `schema_version`,
  `spolia_version`, `command`, `argv_digest`, `status`, `exit_code`, `run_id`,
  `workdir`, `started_at`, `finished_at`, `duration_s`, `result`, `artifacts`,
  `warnings`, `next`.
- **Human output goes to stderr. Never parse stderr.** `--json` is implied
  whenever stdout is not a TTY.
- `envelope.exit_code` always equals the process exit status, across 14 stable
  codes and 30 error codes. There is no interactive prompt; nothing ever waits
  for input.
- `result.next` and `status`'s `result.next_commands` tell you the next move.
  Use them instead of inferring one.
- Warnings exit 0. Read `warnings[]` and `result.search.optimality` before
  reporting any set as "the best".

The full protocol — the loop, the exit-code table, sharding long runs, and the
two inputs you must ask a human for — is in [`AGENTS.md`](AGENTS.md), and the
machine-readable form is `spolia schema --json`.

## Documentation

| | |
|---|---|
| [`AGENTS.md`](AGENTS.md) | The protocol for agent callers. Start here if you are one. |
| [`docs/benchmarks.md`](docs/benchmarks.md) | The measurements behind the defaults, and how to reproduce them. |
| [`docs/cli.md`](docs/cli.md) | Full flag reference. *Generated — do not edit.* |
| [`docs/errors.md`](docs/errors.md) | Every error code and its recovery command. *Generated.* |
| [`docs/schema/cli.v1.json`](docs/schema/cli.v1.json) | The machine-readable capability description. *Generated.* |
| [`docs/schema/envelope.v1.schema.json`](docs/schema/envelope.v1.schema.json) | JSON Schema for the stdout envelope. |

## Development

```bash
make install    # uv pip install -e ".[chem,vina,dev]" into .venv
make check      # what CI runs on a pull request: lint + fast tests
make test-all   # includes real docking (-m vina)
make schema     # regenerate the committed schema and docs artifacts
make fmt        # ruff autofix + format
make image      # build the container for this architecture
```

Tests are marked: `chem` needs rdkit/meeko, `vina` needs a real docking backend.
CI runs `-m "not vina"` on pull requests; the nightly workflow runs everything,
including the full pipeline on the 40-fragment fixture.

Two rules worth knowing before a first pull request. **The four generated
artifacts under `docs/` are never hand-edited** — run `make schema`, and CI
fails on drift. And **changing `README.md` means either updating
[`README.ja.md`](README.ja.md) in the same commit, or leaving it alone** — the
two are kept in step by that rule, not by tooling.

## Contributing and project maturity

At v0.1.0 those are the same question, so: this section is the contributing
guide, and there is no `CONTRIBUTING.md` yet.

What is actually held in place is the agent-facing contract, and it is held by
tests rather than by intent — the envelope is total (`test_envelope_is_total.py`),
every error hint names a command you can really run
(`test_hints_are_followable.py`), `--dry-run` has no side effects
(`test_dry_run_purity.py`), no code path returns an internal error
(`test_no_internal_errors.py`), the `status` loop terminates
(`test_status_loop.py`), and the generated docs cannot drift from the code
(`test_schema_drift.py`, plus a required CI gate). That is 318 test functions,
777 cases with parametrization, across Python 3.11, 3.12 and 3.13, with a
coverage floor enforced on `src/spolia/{cli,core,config}`. mypy runs advisory.

If you are sending a patch:

- Run `make check` first.
- Never hand-edit the generated files under `docs/`; run `make schema`.
- Every new error class needs a unique `code`, an `exit_code`, and a non-empty
  `hint` naming a runnable command or telling the caller to ask a human.
  `tests/test_errors.py` enforces it.
- `src/spolia/cli/*` contains no science: parse, delegate to one service call,
  serialize an envelope.
- Do not change `GOLDEN` in `tests/test_hashing.py` without a deliberate bump of
  `CACHE_KEY_ALGO_VERSION` — it invalidates every existing user's cache.
- Report security issues through GitHub's private vulnerability reporting, not
  a public issue.

There is no paper. Cite the repository and a commit SHA.

## License, and the data spolia does not ship

Apache-2.0. See [LICENSE](LICENSE).

**Fragment libraries are not distributed with spolia.** Download them from their
vendor under their terms; Enamine publishes its fragment libraries at
<https://enamine.net/fragments>. Enamine is a trademark of Enamine Ltd., and
this project is neither affiliated with nor endorsed by Enamine.

The bundled fixtures contain no licensed data: `fixtures/library/` is
hand-written molecules chosen to exercise specific code paths, and
`fixtures/receptor/pocket.pdb` is a pocket carved from PDB entry 1IEP with
unmodified RCSB coordinates.
