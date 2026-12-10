# Driving spolia as an agent

This is a protocol document, not a tutorial. Every fact about flags comes from
`spolia schema --json` at runtime — do not rely on this file for flag names,
because documentation that can go stale is a liability for a caller that trusts
it literally.

## 1. Invariants

- **stdout is exactly one JSON object.** Parse it on every exit code, including
  failures. It is compact, single-line, UTF-8, LF-terminated, never ANSI.
- **Human output goes to stderr. Never parse stderr.**
- `--json` is implied whenever stdout is not a TTY, so you normally do not need
  the flag. Pass it anyway if you want to be explicit.
- The envelope's `exit_code` always equals the process exit status.
- **There is no interactive prompt.** Nothing ever waits for input.
- `result.next` (and `result.next_commands` from `status`) tells you the next
  move. Use it instead of inferring one.

## 2. The loop

```
spolia status --json          # read result.next_commands
<run result.next_commands[0].command>
repeat
```

`spolia status` is read-only, never takes the workdir lock, and works even
while another process is mid-dock.

Two properties of that loop are tested, so you can rely on them:

- a command in `next_commands` either succeeds or exits 7 (NO_RESULTS),
  meaning it did the work and found nothing. Exit 7 is where you change the
  parameters its `hint` names -- no other exit code comes from following the
  advice;
- the loop terminates. When `next_commands` is empty, every stage that is not
  `ready` appears in `blocked[]` with a `reason` and a `hint` naming a command
  or a question for a human. `status` never asks for the same command twice
  with nothing having changed.

## 3. Exit codes

| Code | Name | What to do |
|---|---|---|
| 0 | OK | Continue. |
| 1 | INTERNAL | A bug. Report it; do not retry. |
| 2 | USAGE | Fix argv from `error.details.did_you_mean` / `available_verbs`. |
| 3 | CONFIG | Fix the keys in `error.details.violations`. |
| 4 | INPUT_DATA | Ask the human for a valid input file. |
| 5 | PRECONDITION | Run the command in `error.hint`. |
| 6 | EXTERNAL_TOOL | `spolia doctor --json`. |
| 7 | NO_RESULTS | Relax the parameters named in `error.hint`. |
| 8 | TIMEOUT | Raise `--timeout`, or split with `--shard`. |
| 9 | CANCELLED | Re-run the same command; it resumes. |
| 10 | PARTIAL | Inspect `warnings`, then re-run with `--resume`. |
| 11 | RESOURCES | Free disk, or lower `--jobs`. |
| 12 | LOCKED | Retryable. Poll `spolia status --json`. |
| 13 | SCHEMA_MISMATCH | Upgrade spolia, or `spolia cache migrate`. |

`spolia schema --json` emits this table plus every error code, so you never
need to hardcode it. Full reference: `docs/errors.md`.

## 4. Two things you must ask the human for

These are the only inputs spolia cannot derive, and **inventing them is the
most damaging thing you can do.**

**The fragment library.** Enamine fragment SD files are not fetched
automatically: an unattended download yields an HTML login page saved as
`.sdf`. On `LIBRARY_SOURCE_MISSING`, ask:

> Which Enamine fragment SD file should I use, and where is it on this machine?

Enamine publishes its fragment libraries at <https://enamine.net/fragments>.

**The docking box.** spolia has **no pocket detection and no box measurement**,
by design. It will not guess a box and neither should you — a fabricated box
produces confident, worthless results. On `BOX_REQUIRED`, ask:

> What box center (x, y, z) and size (x, y, z) should I dock into for this
> target?

## 5. Running the whole pipeline

`spolia run` chains every stage from a config file and takes no stage-specific
flags, so there is one place to look:

```bash
spolia run --config spolia.toml --json
spolia run --config - --json < config.json      # config on stdin
spolia run --to dock --json                     # stop after docking
spolia run --from select --json                 # resume from selection
```

The config accepts either layout: TOML's `[library.import]` sections, or the
flat model field names (`library_import`) you see in `spolia schema --json`.
Both work identically.

Each stage reports its own mini-envelope under `result.stages[]`. If a stage
fails, **the run surfaces that stage's own error** — code, hint and all — plus
`details.stage` and `details.stages_remaining`, so you act on the real problem
rather than on "a stage failed".

`--force` is never cascaded across stages: use `--force-stage <stage>` to redo
exactly one. Forcing everything would re-dock the whole library.

`select` answers about one library: the one named by `[dock] library`, or the
imported library when that is unset. It reads only the poses docked for that
manifest under the current dock parameters, so a workdir holding poses from an
earlier library needs that library imported before selection can see them. If
nothing is in scope it exits 5 (PRECONDITION) rather than selecting whatever
else the pose database holds.

## 6. Getting the result out

`spolia report build --json` writes the artifacts: `report.json` is the machine
one and the only one you need. For a viewer, `spolia select export --rank 1
--format {sdf,pdb-complex,pymol}` writes the chosen set as a bonded SDF, as a
receptor-plus-fragments complex, or as a PyMOL script that colours each
fragment. `spolia dock export --top-k N` writes the best individual poses.

## 7. Long-running work

`dock run` and `library prepare` are marked `long_running: true` in
`spolia schema --json`. For those:

```bash
spolia dock run --jobs 0 --json > dock.json 2> dock.log &
spolia dock status --json          # poll; works regardless of how it started
```

`--timeout <seconds>` bounds the whole call: it is checked between units of
work -- between ligands, between stages, between trials -- and exits 8 with
everything finished so far already checkpointed, so re-running resumes.

If your tool invocation has a hard timeout, use `--shard I/N` as well: it turns
one unbounded call into N bounded ones. Shards are a stable hash partition, so they
never overlap and together cover everything.

```bash
for i in 0 1 2 3 4; do spolia dock run --shard "$i/5" --json; done
```

Progress arrives on stderr as JSONL when you pass `--log-format json` (which is
also the default whenever stdout is JSON):

```json
{"ts":"...","lvl":"info","ev":"progress","command":"dock run","run_id":"...","message":"docked 1203/4821 (ok 1201, failed 2, 11.4/s)"}
```

Work is checkpointed per ligand, so an interrupted run resumes where it
stopped. There is no `--detach`: background the process yourself and poll
`spolia dock status --json`, which reads the database and therefore works no
matter who launched the run.

## 8. Do not

- **Do not parse `--help`.** Use `spolia schema --json`.
- **Do not use `--force` to "fix" something.** Read `spolia status --json`
  first. `--force` can discard a day of docking and cannot be undone.
- **Do not guess a docking box**, or a library path. See §4.
- **Do not set `--jobs` above the cgroup quota.** `--jobs 0` sizes itself
  correctly; `spolia doctor --json` reports the quota.
- **Do not edit anything under `<workdir>/cache/`, `derived/` or `db/`.** Use
  `spolia cache ls|stats|gc|clear` instead; `gc` only ever removes regenerable
  artifacts and never the pose cache.
- **Do not stitch a record together from several `ls` calls.** `spolia describe
  --object {fragment,receptor,dock,set,run,subpockets} --id <id>` returns
  everything known about one object.
- Do not re-run a stage because it printed `status: "noop"`. That means the
  cache was complete and there was nothing to do.

## 9. Cost awareness

Every option in `spolia schema --json` carries `affects_cache_key`. Changing an
option where that is `true` invalidates cached work; for `dock run` that can
mean hours of re-docking. Stage-B options (scoring weights, `--set-size`,
`--mode`, `--sampler`) deliberately do **not** affect the docking cache, so
re-selecting with different weights costs seconds.

`spolia cache stats --json` reports `docking_seconds_cached`: the compute the
pose cache represents. `spolia cache clear --stage poses` refuses without
`--yes` and tells you how many core-hours you would be discarding.

If a dependency upgrade would otherwise orphan an expensive docking cache,
`--ignore-tool-versions` excludes tool versions from the keys. It adds a
`TOOL_VERSION_MISMATCH` warning to every envelope while it is in effect.

**Set it from the start, or not at all.** Turning it on mid-project re-keys the
*ligand* cache too, so previously prepared ligands stop being found and the
project looks unprepared — which defeats the point of saving the docking cache.
Put it in `[project] ignore_tool_versions = true` so it applies consistently
rather than passing it on one command.

## 10. What the results do and do not mean

Read this before reporting findings to a human.

- The set score is **not a predicted binding affinity** and is not in kcal/mol.
  Vina affinities are not additive across separate ligands. The output ranks
  candidate seeds for fragment linking or merging; nothing more.
- Differences below ~0.5 kcal/mol are **inside Vina's noise floor** and are not
  information. For this reason `select` keeps the top 30 sets and a report
  shows the top 10 by default — there is no single "best" set.
- A 3-5 fragment set implies a linked molecule far above lead-like size. At the
  median fragment size the scoring assumes (16 heavy atoms), k=5 plus 3-atom
  linkers is 5x16 + 3x4 = 92 heavy atoms (MW ~1220) and k=3 is 54 (MW ~720),
  against a lead-like limit of 25. The report prints the implied size
  as a warning. Treat a set as a map of sub-pocket hypotheses and growth
  vectors, not as a blueprint for one molecule.
- **Read `result.search.optimality` before reporting a set as "the best".**
  `proven` means the encoded space was enumerated, so the set is optimal
  *within the shortlist* — only the top `--per-subpocket` poses per sub-pocket
  (plus the shortlisted poses no sub-pocket claims) were considered, never the
  whole library. `not_proven` means a sampler searched part of the space and
  found this; it may not be the best that exists.
- Three warnings qualify the answer and all of them exit 0, so you must read
  them rather than rely on the exit code: `OPTUNA_NOT_EXHAUSTIVE` (no proof),
  `OPTUNA_UNDER_BUDGETED` (raise `--trials`), and
  `OPTUNA_NO_BETTER_THAN_RANDOM` (the sampler is not helping; lower
  `--per-subpocket` for an exhaustive run instead of trusting it). A tie with
  random on a small space is a *correct* outcome, not a failure.
- `SUBPOCKETS_NOT_RESOLVED` means coverage could not discriminate at all,
  because only one region held any pose. Prefer `--subpockets receptor`, which
  decomposes the cavity independently of the scoring function; clustering pose
  hot spots resolves one region on real data where the cavity route resolves
  five.
