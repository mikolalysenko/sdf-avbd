#!/bin/sh
# scripts/run_examples.sh OUT_DIR [ENGINE_DIR] [EXAMPLES_DIR]
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:?output directory}
ENGINE=$(cd "${2:-$ROOT}" && pwd)
EX=$(cd "${3:-$ROOT/examples}" && pwd)
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export VERIFY_PY=${VERIFY_PY:-"$ROOT/verify.py"}
failed=0
for file in "$EX"/*.json; do
  id=$(basename "$file" .json)
  if (cd "$ENGINE" && ./sdf-sim "$file" "$OUT/$id") > "$OUT/$id.log" 2>&1 && sh "$ROOT/scripts/check_scene.sh" "$OUT" "$file"; then
    echo "PASS $id"
  else
    echo "FAIL $id"
    failed=1
  fi
done
exit "$failed"
