#!/usr/bin/env bash
# End-to-end smoke test for the spolia container image.
#
# Verifies the three things that are easy to get wrong in an image and that no
# unit test can cover: the whole pipeline runs inside the container, the
# artifacts land on a host bind mount, and they are owned by the invoking user
# rather than by root (the image runs as uid 1000 with group 0 and a
# group-writable /work precisely so that works for an arbitrary uid).
#
#   ./scripts/image_smoke.sh [image-tag]
set -euo pipefail

IMAGE="${1:-spolia:dev}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

WORK="$(mktemp -d)"
cleanup() { chmod -R u+w "$WORK" 2>/dev/null || true; command rm -rf -- "$WORK"; }
trap cleanup EXIT
chmod 0777 "$WORK"

echo "image:   $IMAGE"
echo "workdir: $WORK"

# -i so the piped config actually reaches the container's stdin.
docker run --rm -i --user "$(id -u):$(id -g)" \
  -v "$WORK:/work" \
  -v "$ROOT/fixtures:/fixtures:ro" \
  "$IMAGE" run --config - --json < "$ROOT/docker/smoke.json" > "$WORK/run.json"

python3 - "$WORK/run.json" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1]))
assert payload["status"] == "ok", payload.get("error") or payload["status"]
stages = {s["stage"]: s for s in payload["result"]["stages"]}
assert len(stages) == 6, sorted(stages)
for name, stage in stages.items():
    assert stage["exit_code"] == 0, f"{name}: {stage}"
print("  pipeline:", " ".join(f"{n}={s['status']}" for n, s in stages.items()))
PY

test -s "$WORK/db/spolia.sqlite" || { echo "no pose database was written"; exit 1; }
report="$(find "$WORK/reports" -name report.json -print -quit)"
test -n "$report" || { echo "no report was written"; exit 1; }

owner="$(python3 -c 'import os, sys; print(os.stat(sys.argv[1]).st_uid)' "$WORK/db/spolia.sqlite")"
if [ "$owner" != "$(id -u)" ]; then
  echo "artifacts are owned by uid $owner, not $(id -u): a bind mount would be unusable"
  exit 1
fi

echo "  artifacts: $(find "$WORK" -type f | wc -l) files, owned by uid $owner"
echo "image smoke test passed"
