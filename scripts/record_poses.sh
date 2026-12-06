#!/usr/bin/env bash
# Regenerate fixtures/cache/poses.sqlite -- the recorded pose cache that lets
# `select` and `report` be tested without docking.
#
# Needs the [chem,vina] extras. Takes about 15 seconds on 128 cores.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

SPOLIA="${SPOLIA:-spolia}"
cd "$WORK"

"$SPOLIA" library import --input "$ROOT/fixtures/library/fragments40.smi" --json >/dev/null
"$SPOLIA" library prepare --json >/dev/null
"$SPOLIA" receptor prepare \
  --pdb "$ROOT/fixtures/receptor/pocket.pdb" \
  --center-x 15.614 --center-y 53.38 --center-z 15.455 \
  --size-x 18.7 --size-y 26.7 --size-z 23.5 --json >/dev/null
"$SPOLIA" dock run --exhaustiveness 16 --seed 42 --json >/dev/null

python3 - "$WORK/db/spolia.sqlite" "$ROOT/fixtures/cache/poses.sqlite" <<'PY'
import shutil, sqlite3, sys
src, dst = sys.argv[1], sys.argv[2]
con = sqlite3.connect(src)
con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
con.close()
shutil.copy2(src, dst)
con = sqlite3.connect(dst)
con.execute("DELETE FROM runs")
con.execute("VACUUM")
con.commit()
print(
    "docks", con.execute("SELECT COUNT(*) FROM docks").fetchone()[0],
    "poses", con.execute("SELECT COUNT(*) FROM poses").fetchone()[0],
)
con.close()
PY
echo "wrote $ROOT/fixtures/cache/poses.sqlite"
