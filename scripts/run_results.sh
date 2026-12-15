#!/bin/sh
# Simulate and check every scene (the 14 official ones and everything in examples/), RUNS times over.
#
#   scripts/run_results.sh OUT_DIR [RUNS] [scene ids...]
#
# OUT_DIR/runN/ID.json is the trajectory header with the engine's own step statistics, ID.log the simulator's
# output, ID.verify.txt one [PASS]/[FAIL] line per check, ID.oracle.txt the extra oracles for the example scenes.
# Trajectory data (ID.bin) is deleted once it has been checked; put OUT_DIR on a big disk all the same, because
# each run holds every scene's trajectory until its checks start. Then:
#
#   node scripts/collect_results.mjs OUT_DIR > web/data/results.json
#
# Simulations run one at a time with nothing else on the GPU, so that the step times mean something; the checks
# run afterwards, four at a time.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
OUT=${1:?output directory}
RUNS=${2:-1}
[ $# -ge 2 ] && shift 2 || shift $#
cd "$REPO" || exit 1
mkdir -p "$OUT" || exit 1
OUT=$(cd "$OUT" && pwd)
export VERIFY_PY="$REPO/verify.py"

if [ $# -eq 0 ]; then
  set -- $(ls scenarios/*.json examples/*.json | xargs -n1 basename | sed 's/\.json$//')
fi

scene_file() { if [ -f "scenarios/$1.json" ]; then echo "scenarios/$1.json"; else echo "examples/$1.json"; fi; }

cat > "$OUT/check_one.sh" <<'CHK'
#!/bin/sh
# check_one.sh REPO RUN_DIR SCENE_FILE : verify one finished run, then drop its trajectory data
REPO=$1; D=$2; f=$3; id=$(basename "$f" .json)
cd "$REPO" || exit 1
if grep -q '"type": *"grid"' "$f"; then
  # verify.py is read-only and has no baked-grid shapes: those scenes use the JS checker
  node scripts/mesh_check.mjs "$f" "$D/$id" > "$D/$id.verify.txt" 2>&1
  : > "$D/$id.oracle.txt"
else
  uv run -q --with numpy python3 verify.py check "$f" "$D/$id" > "$D/$id.verify.txt" 2>&1
  case "$f" in
    examples/*)
      uv run -q --with numpy python3 scripts/example_oracles.py "$f" "$D/$id" > "$D/$id.oracle.txt" 2>&1
      case "$id" in ring_raceways*|lobed_rotors|gyroid_interlock_*)
        uv run -q --with numpy python3 scripts/pair_budget.py "$f" "$D/$id" >> "$D/$id.oracle.txt" 2>&1 ;;
      esac ;;
    *) : > "$D/$id.oracle.txt" ;;
  esac
fi
rm -f "$D/$id.bin"
CHK
chmod +x "$OUT/check_one.sh"

run=1
while [ "$run" -le "$RUNS" ]; do
  D="$OUT/run$run"; mkdir -p "$D"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$D/started"
  for id in "$@"; do
    f=$(scene_file "$id")
    ./sdf-sim "$f" "$D/$id" > "$D/$id.log" 2>&1 || echo "SIM-FAILED exit=$?" >> "$D/$id.log"
  done
  for id in "$@"; do scene_file "$id"; done | xargs -P 4 -n 1 "$OUT/check_one.sh" "$REPO" "$D"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$D/finished"
  ok=0
  for id in "$@"; do
    if grep -q '\[PASS\]' "$D/$id.verify.txt" 2>/dev/null && ! grep -q '\[FAIL\]' "$D/$id.verify.txt" && ! grep -q 'SIM-FAILED' "$D/$id.log"; then ok=$((ok + 1)); fi
  done
  echo "run $run: $ok of $# scenes pass every check"
  run=$((run + 1))
done
