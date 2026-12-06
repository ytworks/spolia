@AGENTS.md

---

# Working on spolia itself

The import above is for *driving* the tool. This section is about *building*
it, which is a different audience.

## Commands

```bash
make install    # uv pip install -e ".[chem,vina,dev]" into .venv
make check      # what CI runs on a PR: lint + fast tests
make test       # fast tests (-m "not vina")
make test-all   # includes real docking (-m vina)
make schema     # regenerate committed schema/docs artifacts
make fmt        # ruff autofix + format
```

Tests are marked: `chem` needs rdkit/meeko, `vina` needs a real docking
backend. CI runs `-m "not vina"` on pull requests and the full suite in the
container.

## Rules

- **Never hand-edit** `docs/schema/cli.v1.json`, `docs/schema/envelope.v1.schema.json`,
  `docs/cli.md` or `docs/errors.md`. They are generated; run `make schema`.
  CI fails on drift.
- `src/spolia/core/paths.py` is the **only** module that constructs workdir
  paths.
- `src/spolia/cli/*` contains **no science**. Each command function parses,
  delegates to one service call, and serializes an envelope.
- Import rdkit, optuna, vina and scipy **inside** command bodies, never at
  module scope. `tests/test_startup.py` enforces this; an agent calls
  `spolia status` in a loop and the latency budget is ~400 ms.
- Changing `GOLDEN` in `tests/test_hashing.py` invalidates every existing
  user's cache. Only do it alongside a deliberate bump of
  `CACHE_KEY_ALGO_VERSION`.
- Every new error class needs a unique `code`, an `exit_code`, and a non-empty
  `hint` that names a runnable command or tells the agent to ask a human.
  `tests/test_errors.py` enforces it.
- Docking must stay reproducible: `cpu=1` always (Vina with `cpu>1` is not
  bit-reproducible even with a fixed seed), and seeds are derived from content
  hashes, never from enumeration indices.
