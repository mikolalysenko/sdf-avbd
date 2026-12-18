#!/bin/sh
# Verify one completed trajectory. Supplemental oracles have their own log
# so their diagnostics cannot be mistaken for verifier results.
set -eu
D=$1
file=$2
id=$(basename "$file" .json)
HERE=$(cd "$(dirname "$0")/.." && pwd)
export VERIFY_PY=${VERIFY_PY:-"$HERE/verify.py"}
stem="$D/$id"
check_scene() {
  if grep -Eq '"type"[[:space:]]*:[[:space:]]*"grid"' "$file"; then
    node "$HERE/scripts/mesh_check.mjs" "$file" "$stem" > "$stem.verify.txt" 2>&1 || return 1
    : > "$stem.oracle.txt"
  else
    uv run -q --with numpy python3 "$VERIFY_PY" check "$file" "$stem" > "$stem.verify.txt" 2>&1 || return 1
    case "$file" in
      scenarios/*|*/scenarios/*) : > "$stem.oracle.txt" ;;
      *)
        uv run -q --with numpy python3 "$HERE/scripts/example_oracles.py" "$file" "$stem" > "$stem.oracle.txt" 2>&1 || return 1
        case "$id" in
          ring_raceways*|lobed_rotors|gyroid_interlock_*)
            uv run -q --with numpy python3 "$HERE/scripts/pair_budget.py" "$file" "$stem" >> "$stem.oracle.txt" 2>&1 || return 1 ;;
        esac ;;
    esac
  fi
  grep -q '\[PASS\]' "$stem.verify.txt" && ! grep -q '\[FAIL\]' "$stem.verify.txt"
}
if ! check_scene; then
  echo 'CHECK-FAILED' >> "$stem.log"
  printf 'Check failed for %s\n' "$id" >&2
  exit 1
fi
