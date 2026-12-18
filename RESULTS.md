# Results

**14/14 official scenarios** and **56/56 examples** passed in every measured run.
The checkers reported 627 measured passes and 2 automatic skips. The tables exclude skipped checks.

Each scene ran once on 2026-12-17 UTC. The engine ran with sleeping off on Apple M6 through Dawn (npm webgpu 0.6.2), headless, Node v26.13.0, Darwin 27.2.0 arm64.
The measurement build was 44eaa95. See [every check](https://mikolalysenko.github.io/sdf-avbd/results/) or the [raw results](web/data/results.json).

The CLI ran each input through the GPU solver. The verifier checked the output trajectories, with the mesh checker handling baked grids.
At 10 Hz the verifier skips the automatic velocity check. See the [settling data](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#settling) for those piles.

## Benchmark suite

Step is the median GPU step time with sleeping disabled. Each limit comes from the scene itself.

| Scene | Moving bodies | Step (ms) | Limit (ms) | Measured passes per run | Status |
|---|---:|---:|---:|---|---|
| `01_crossed_lenses` | 2 | 0.178 | 1.5 | 6/6 | passes |
| `02_bowl_and_jacks` | 11 | 0.284 | 2 | 6/6 | passes |
| `03_gyroid_sorter` | 3 | 0.308 | 1.5 | 6/6 | passes |
| `04_vthread_nut_and_bolt` | 1 | 0.133 | 1.5 | 8/8 | passes |
| `05_mechanical_clock` | 3 | 0.155 | 2 | 7/7 | passes |
| `06_all_terrain_car` | 9 | 0.185 | 2 | 9/9 | passes |
| `07_squishy_toy_stack` | 6 | 0.255 | 2.5 | 10/10 | passes |
| `08_portable_hole_and_wave` | 3 | 0.175 | 1.5 | 6/6 | passes |
| `09_conservation_oracles` | 4 | 0.060 | 1 | 9/9 | passes |
| `10_chains_squash_and_scale` | 37 | 0.179 | 2.5 | 8/8 | passes |
| `11_deformable_zoo_pile` | 64 | 0.382 | 3.5 | 5/5 | passes |
| `12_thin_plates_and_cards` | 16 | 0.298 | 2.5 | 7/7 | passes |
| `13_gyroid_blocks_16k` | 16,384 | 1.58 | 18 | 4/4 | passes |
| `14_gyroid_stack_100k` | 102,401 | 7.48 | 45 | 5/5 | passes |

## What fails

Nothing.
## Examples

| Scene | Moving bodies | Step (ms) | Measured passes per run | Status |
|---|---:|---:|---|---|
| `box_stack_ten_high` | 10 | 0.109 | – | 4/4 | passes |
| `burr_puzzle_three_ways` | 19 | 0.971 | – | 5/5 | passes |
| `chainmail_four_in_one` | 575 | 1.68 | – | 2/2 | passes |
| `chainmail_four_in_one_2304` | 2,303 | 2.04 | – | 2/2 | passes |
| `complex_sdf_tower` | 35 | 0.483 | – | 4/4 | passes |
| `domino_run` | 12 | 0.336 | – | 5/5 | passes |
| `free_tops` | 3 | 0.103 | – | 10/10 | passes |
| `gyroid_interlock_array_1296` | 2,592 | 0.806 | – | 7/7 | passes |
| `gyroid_interlock_array_64` | 128 | 0.521 | – | 7/7 | passes |
| `gyroid_interlock_pair` | 2 | 0.228 | – | 7/7 | passes |
| `gyroid_ledges` | 64 | 0.510 | – | 8/8 | passes |
| `heavy_tip_torus_chain` | 11 | 0.349 | – | 4/4 | passes |
| `heavy_top_box_stack` | 10 | 0.109 | – | 5/5 | passes |
| `linked_rings_chain` | 6 | 0.533 | – | 4/4 | passes |
| `lobed_rotors` | 72 | 0.265 | – | 4/4 | passes |
| `loco_caterpillar` | 2 | 0.364 | – | 7/7 | passes |
| `loco_circle` | 4 | 0.452 | – | 6/6 | passes |
| `loco_course` | 17 | 0.832 | – | 15/15 | passes |
| `loco_crabs` | 5 | 0.706 | – | 9/9 | passes |
| `loco_crawlers` | 7 | 0.516 | – | 12/12 | passes |
| `loco_crowd` | 71 | 1.05 | – | 146/146 | passes |
| `loco_hoppers` | 6 | 0.237 | – | 12/12 | passes |
| `loco_millipede` | 2 | 0.422 | – | 5/5 | passes |
| `loco_octopus` | 6 | 1.17 | – | 10/10 | passes |
| `loco_pen` | 11 | 0.911 | – | 11/11 | passes |
| `loco_tidepool` | 11 | 0.987 | – | 13/13 | passes |
| `loco_walkers` | 8 | 0.374 | – | 13/13 | passes |
| `loco_wave_bars` | 3 | 0.361 | – | 8/8 | passes |
| `long_spiked_wheel` | 1 | 0.130 | – | 6/6 | passes |
| `marble_conveyor` | 256 | 1.00 | – | 2/2 | passes |
| `mesh_drop_pair` | 2 | 0.285 | – | 4/4 | passes |
| `mesh_pile_16k` | 16,384 | 67.9 | – | 4/4 | passes |
| `mesh_pile_4k` | 4,096 | 19.5 | – | 5/5 | passes |
| `mesh_pile_512` | 512 | 4.74 | – | 5/5 | passes |
| `mesh_rain_4k_stress` | 4,096 | 17.4 | – | 5/5 | passes |
| `mesh_shoot_16k` | 16,960 | 17.9 | – | 4/4 | passes |
| `mesh_shoot_200k` | 202,912 | 255.3 | – | 4/4 | passes |
| `mesh_shoot_4k` | 4,352 | 6.27 | – | 4/4 | passes |
| `opposed_threads` | 3 | 0.225 | – | 13/13 | passes |
| `painted_tunnel` | 3 | 0.113 | – | 6/6 | passes |
| `pendulum_wave` | 256 | 0.479 | – | 4/4 | passes |
| `puffer_press` | 9 | 0.493 | – | 8/8 | passes |
| `reversing_thread` | 1 | 0.130 | 1.5 | 19/19 | passes |
| `ring_raceways` | 32 | 0.178 | – | 6/6 | passes |
| `ring_toss` | 3 | 0.135 | – | 4/4 | passes |
| `rings_on_tilted_rod` | 3 | 0.163 | – | 3/3 | passes |
| `rolling_ball` | 1 | 0.096 | – | 5/5 | passes |
| `slip_to_roll` | 4 | 0.140 | – | 15/15 | passes |
| `sprung_lander` | 2 | 2.61 | – | 10/10 | passes |
| `squeeze_toy` | 5 | 0.617 | – | 13/13 | passes |
| `tentacle_anemones` | 8 | 0.250 | – | 8/8 | passes |
| `tentacle_conveyor` | 4 | 0.234 | – | 6/6 | passes |
| `tentacle_stir` | 114 | 0.908 | – | 7/7 | passes |
| `tentacle_tangle` | 16 | 0.763 | – | 3/3 | passes |
| `torus_chainmail_drape` | 280 | 0.497 | – | 3/3 | passes |
| `toy_box` | 11 | 1.25 | – | 10/10 | passes |

## Making them again

```sh
npm ci
scripts/run_results.sh OUT_DIR 1
node scripts/collect_results.mjs OUT_DIR > OUT_DIR/results.json
cp OUT_DIR/results.json web/data/results.json
node scripts/results_md.mjs > RESULTS.md
```
