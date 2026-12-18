#!/bin/sh
# scripts/run_results.sh OUT_DIR [RUNS] [scene ids...]
# Simulate inputs serially. Run the checks after the last GPU job in each
# repetition. Keep the binary trajectories for measurement and replay.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:?output directory}
COUNT=${2:-1}
if [ "$#" -lt 2 ]; then shift; else shift 2; fi
case "$COUNT" in ''|0*|*[!0-9]*) echo "Expected a positive run count" >&2; exit 2;; esac
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
cd "$ROOT"
revision() {
  node --input-type=module -e "import { cleanRevision } from './src/revision.js'; console.log(cleanRevision())"
}
REV=$(revision)
export VERIFY_PY="$ROOT/verify.py"
if [ "$#" -eq 0 ]; then
  for file in scenarios/*.json examples/*.json; do
    set -- "$@" "$(basename "$file" .json)"
  done
fi
scene_file() {
  if [ -f "scenarios/$1.json" ]; then echo "scenarios/$1.json"; else echo "examples/$1.json"; fi
}
for id in "$@"; do
  case "$id" in ''|*[!a-zA-Z0-9_-]*) echo "Invalid scene id" >&2; exit 2;; esac
  test -f "$(scene_file "$id")" || { echo "Unknown scene $id" >&2; exit 2; }
done
run=1
failed=0
while [ "$run" -le "$COUNT" ]; do
  D="$OUT/run$run"
  mkdir "$D"
  echo "$REV" > "$D/revision"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$D/started"
  for id in "$@"; do
    f=$(scene_file "$id")
    ./sdf-sim "$f" "$D/$id" > "$D/$id.log" 2>&1 || echo "SIM-FAILED exit=$?" >> "$D/$id.log"
  done
  for id in "$@"; do scene_file "$id"; done | xargs -P "${JOBS:-4}" -n 1 sh scripts/check_scene.sh "$D" || failed=1
  ok=0
  for id in "$@"; do
    if ! grep -Eq 'SIM-FAILED|CHECK-FAILED' "$D/$id.log" && grep -q '\[PASS\]' "$D/$id.verify.txt" && ! grep -q '\[FAIL\]' "$D/$id.verify.txt"; then
      ok=$((ok+1))
    else
      failed=1
    fi
  done
  test "$REV" = "$(revision)"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$D/finished"
  echo "run $run: $ok of $# scenes pass every check"
  run=$((run+1))
done
exit "$failed"
