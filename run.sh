#!/bin/sh
# Run the solver across every official scenario in scenarios/ (with sleeping disabled)
# and write trajectories into OUT_DIR.
# Usage: ./run.sh [SOLVER_BIN] [OUT_DIR]
set -eu

SOLVER="${1:-./sdf-sim}"
OUT_DIR="${2:-./results}"

if [ ! -x "$SOLVER" ]; then
  echo "error: solver executable not found or not executable: $SOLVER" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

for scn in scenarios/*.json; do
  base="$(basename "$scn" .json)"
  stem="$OUT_DIR/$base"
  echo "==> Running $base"
  "$SOLVER" "$scn" "$stem"
done

echo "All 14 scenarios executed into $OUT_DIR"
