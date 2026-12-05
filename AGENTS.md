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

## 5. Long-running work

`dock run` and `library prepare` are marked `long_running: true` in
`spolia schema --json`. For those:

```bash
spolia dock run --jobs 0 --json > dock.json 2> dock.log &
spolia dock status --json          # poll; works regardless of how it started
```

If your tool invocation has a hard timeout, prefer either:

- `--detach`, which returns `{"status":"started","run_id":...,"poll_command":...}`
  immediately, or
- `--shard I/N`, which turns one unbounded call into N bounded ones. Shards are
  a stable hash partition: they never overlap and together cover everything.

Progress arrives on stderr as JSONL when you pass `--log-format json`. Work is
checkpointed per ligand, so an interrupted run resumes.

## 6. Do not

- **Do not parse `--help`.** Use `spolia schema --json`.
- **Do not use `--force` to "fix" something.** Read `spolia status --json`
  first. `--force` can discard a day of docking and cannot be undone.
- **Do not guess a docking box**, or a library path. See §4.
- **Do not set `--jobs` above the cgroup quota.** `--jobs 0` sizes itself
  correctly; `spolia doctor --json` reports the quota.
- **Do not edit anything under `<workdir>/cache/`, `derived/` or `db/`.**
- Do not re-run a stage because it printed `status: "noop"`. That means the
  cache was complete and there was nothing to do.

## 7. Cost awareness

Every option in `spolia schema --json` carries `affects_cache_key`. Changing an
option where that is `true` invalidates cached work; for `dock run` that can
mean hours of re-docking. Stage-B options (scoring weights, `--set-size`,
`--mode`, `--optimizer`) deliberately do **not** affect the docking cache, so
re-selecting with different weights costs seconds.

If a dependency upgrade would otherwise orphan an expensive docking cache,
`--ignore-tool-versions` excludes tool versions from the keys. It adds a
permanent `TOOL_VERSION_MISMATCH` warning to every later envelope.

## 8. What the results do and do not mean

Read this before reporting findings to a human.

- The set score is **not a predicted binding affinity** and is not in kcal/mol.
  Vina affinities are not additive across separate ligands. The output ranks
  candidate seeds for fragment linking or merging; nothing more.
- Differences below ~0.5 kcal/mol are **inside Vina's noise floor** and are not
  information. spolia reports the top 30 sets for this reason — there is no
  single "best" set.
- A 3-5 fragment set implies a linked molecule far above lead-like size
  (k=5 is roughly 83 heavy atoms, MW ~1150). The report prints the implied size
  as a warning. Treat a set as a map of sub-pocket hypotheses and growth
  vectors, not as a blueprint for one molecule.
