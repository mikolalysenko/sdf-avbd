#!/bin/sh
# Rebuild all the scene recordings and the 17 alternate views on the same time grids.
set -eu
out=${1:?output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")/.."
set --
for file in scenarios/*.json examples/*.json; do
  id=$(basename "$file" .json)
  case "$id" in 13_gyroid_blocks_16k|14_gyroid_stack_100k) continue ;; esac
  set -- "$@" "$id"
done
node scripts/render_media.mjs "$out" --min-seconds 6 13_gyroid_blocks_16k 14_gyroid_stack_100k
node scripts/render_media.mjs "$out" "$@"
node scripts/render_media.mjs "$out" --contacts box_stack_ten_high mesh_pile_512 04_vthread_nut_and_bolt
node scripts/render_media.mjs "$out" --camera Cutaway 04_vthread_nut_and_bolt opposed_threads reversing_thread
node scripts/render_media.mjs "$out" --min-seconds 6 --camera Cutaway 13_gyroid_blocks_16k
node scripts/render_media.mjs "$out" --min-seconds 6 --camera 'Impact Zone' 14_gyroid_stack_100k
node scripts/render_media.mjs "$out" --camera Overview marble_conveyor
node scripts/render_media.mjs "$out" --follow hopper_3 loco_crowd
node scripts/render_media.mjs "$out" --follow balance 05_mechanical_clock
node scripts/render_media.mjs "$out" --camera 'Open Face' 07_squishy_toy_stack
node scripts/render_media.mjs "$out" --camera 'Fine-Scale Detail' 10_chains_squash_and_scale
node scripts/render_media.mjs "$out" --follow squash_ball 10_chains_squash_and_scale
node scripts/render_media.mjs "$out" --follow card_05 12_thin_plates_and_cards
node scripts/render_media.mjs "$out" --camera Top-Down painted_tunnel
node scripts/render_media.mjs "$out" --camera Cutaway --contacts 04_vthread_nut_and_bolt
