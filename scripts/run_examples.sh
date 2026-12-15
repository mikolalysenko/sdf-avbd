#!/bin/sh
# Run every scene in examples/ through ./sdf-sim, verify.py check and the extra oracles.
# usage: scripts/run_examples.sh OUT_DIR [ENGINE_DIR] [EXAMPLES_DIR]
# OUT_DIR receives NAME.json/.bin trajectories, NAME.verify.txt and NAME.oracle.txt (put it on a big disk).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT=${1:?output directory}
ENGINE=${2:-$REPO}
EX=${3:-$REPO/examples}
export VERIFY_PY=${VERIFY_PY:-$REPO/verify.py}
PY="uv run --with numpy python3"
mkdir -p "$OUT"
for f in "$EX"/*.json; do
  id=$(basename "$f" .json)
  (cd "$ENGINE" && ./sdf-sim "$f" "$OUT/$id" > "$OUT/$id.log" 2>&1)
  if grep -q '"type": *"grid"' "$f"; then
    # verify.py (read-only) has no grid shapes: scenes with baked meshes use the JS checker
    node "$REPO/scripts/mesh_check.mjs" "$f" "$OUT/$id" > "$OUT/$id.verify.txt" 2>&1
    : > "$OUT/$id.oracle.txt"
  else
    $PY "$VERIFY_PY" check "$f" "$OUT/$id" > "$OUT/$id.verify.txt" 2>&1
    $PY "$HERE/example_oracles.py" "$f" "$OUT/$id" > "$OUT/$id.oracle.txt" 2>&1
  fi
  case "$id" in ring_raceways*|lobed_rotors|gyroid_interlock_*) $PY "$HERE/pair_budget.py" "$f" "$OUT/$id" >> "$OUT/$id.oracle.txt" 2>&1 ;; esac
  printf '%-30s %s  step_p50=%s ms  failed checks: %s\n' "$id" "$(head -1 "$OUT/$id.verify.txt" | grep -o 'PASS\|FAIL' || echo ERR)" \
    "$(grep -o 'step_p50=[0-9.]*' "$OUT/$id.log" | cut -d= -f2)" "$(grep -c '\[FAIL\]' "$OUT/$id.verify.txt")"
done
