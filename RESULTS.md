# Results

Every scene was simulated 3 times with `./sdf-sim` and checked with `verify.py` on 2026-12-15
(Apple M6 through Dawn (npm webgpu 0.6.2), headless, Node v26.13.0, Darwin 27.2.0 arm64, island sleeping off, source revision `d61c5af`).
This file is generated from `web/data/results.json` by `scripts/results_md.mjs`; the
[results page](https://mikolalysenko.github.io/sdf-avbd/results/) shows the same data with every check of every run.

- Benchmark suite: **13 of 14** scenes pass every check in all 3 runs.
- Examples: **34 of 51** scenes pass every check in all 3 runs.
- 18 scenes fail at least one check in at least one run; they are listed below with the verifier's output.

Two runs of a scene are not identical bit for bit, and several scenes are chaotic enough that a check close to its
limit passes in one run and fails in the next. That is why each scene was run more than once.

## Benchmark suite

Step is the median GPU time of one step over the run (median of the runs), limit is the scene's own gate for it.

| Scene | Moving bodies | Step (ms) | Limit (ms) | Checks passed, per run | Status |
|---|---:|---:|---:|---|---|
| `01_crossed_lenses` | 2 | 0.076 | 1.5 | 6/6, 6/6, 6/6 | passes |
| `02_bowl_and_jacks` | 11 | 0.233 | 2 | 6/6, 6/6, 6/6 | passes |
| `03_gyroid_sorter` | 3 | 0.164 | 1.5 | 6/6, 6/6, 6/6 | passes |
| `04_vthread_nut_and_bolt` | 1 | 0.127 | 1.5 | 5/8, 5/8, 5/8 | **fails** |
| `05_mechanical_clock` | 3 | 0.152 | 2 | 7/7, 7/7, 7/7 | passes |
| `06_all_terrain_car` | 9 | 0.180 | 2 | 9/9, 9/9, 9/9 | passes |
| `07_squishy_toy_stack` | 6 | 0.247 | 2.5 | 10/10, 10/10, 10/10 | passes |
| `08_portable_hole_and_wave` | 3 | 0.169 | 1.5 | 6/6, 6/6, 6/6 | passes |
| `09_conservation_oracles` | 4 | 0.059 | 1 | 9/9, 9/9, 9/9 | passes |
| `10_chains_squash_and_scale` | 37 | 0.167 | 2.5 | 8/8, 8/8, 8/8 | passes |
| `11_deformable_zoo_pile` | 64 | 0.290 | 3.5 | 5/5, 5/5, 5/5 | passes |
| `12_thin_plates_and_cards` | 16 | 0.281 | 2.5 | 7/7, 7/7, 7/7 | passes |
| `13_gyroid_blocks_16k` | 16,384 | 1.44 | 18 | 5/5, 5/5, 5/5 | passes |
| `14_gyroid_stack_100k` | 102,401 | 5.41 | 45 | 6/6, 6/6, 6/6 | passes |

## What fails

### `04_vthread_nut_and_bolt` (benchmark): fails

Free 6-DOF hex nut spinning 7.6 turns down a sharp 45-deg V-thread bolt and seating on the head

- **V-thread screw lead tracking (185 mm to 95 mm, P = 16 mm)** (passes 0 of 3 runs)
  - run 1: FAIL, Nut never crossed measurement interval
  - run 2: FAIL, Nut never crossed measurement interval
  - run 3: FAIL, Nut never crossed measurement interval
- **nut seats on bolt head at z = 78 +- 2 mm** (passes 0 of 3 runs)
  - run 1: FAIL, \|0.148025 - 0.078\| <= 0.002
  - run 2: FAIL, \|0.148025 - 0.078\| <= 0.002
  - run 3: FAIL, \|0.148025 - 0.078\| <= 0.002
- **nut comes to rest on seat** (passes 0 of 3 runs)
  - run 1: FAIL, 0.043086 <= 0.005
  - run 2: FAIL, 0.043086 <= 0.005
  - run 3: FAIL, 0.043086 <= 0.005

### `burr_puzzle_three_ways` (example): fails

Three six-piece burr puzzles held together by contact alone: one left alone, one struck by a 3.6 kg ball, one thrown down on a corner

- **untouched burr stays assembled and at rest** (passes 0 of 3 runs)
  - run 1: FAIL, 0.0347645 <= 0.005
  - run 2: FAIL, 0.0325411 <= 0.005
  - run 3: FAIL, 0.021373 <= 0.005
- **no stick leaves its burr (untouched)** (passes 0 of 3 runs)
  - run 1: FAIL, 1 outside
  - run 2: FAIL, 1 outside
  - run 3: FAIL, 1 outside
- **notch overlap (untouched burr)** (passes 0 of 3 runs)
  - run 1: FAIL, 0.00311925 m <= 0.0006 m
  - run 2: FAIL, 0.00258266 m <= 0.0006 m
  - run 3: FAIL, 0.00168514 m <= 0.0006 m

### `complex_sdf_tower` (example): fails

Multi-column stack of 35 fluted polar-repeat drums, hollow CSG lanterns, Gyroid keystones & crown rings

- **central 7-tier column crown stays standing (>= 0.42 m)** (passes 0 of 3 runs)
  - run 1: FAIL, >= 0.42
  - run 2: FAIL, >= 0.42
  - run 3: FAIL, >= 0.42
- **outer 7-tier column 0 crown stays standing (>= 0.42 m)** (passes 0 of 3 runs)
  - run 1: FAIL, >= 0.42
  - run 2: FAIL, >= 0.42
  - run 3: FAIL, >= 0.42

### `gyroid_interlock_array_1296` (example): fails

1296 independent pairs of interlocking gyroid lattices (2592 bodies)

- **all lattices at rest after the impact** (passes 0 of 3 runs)
  - run 1: FAIL, 0.00157246 <= 0.001
  - run 2: FAIL, 0.00157246 <= 0.001
  - run 3: FAIL, 0.00157246 <= 0.001

### `gyroid_interlock_pair` (example): fails

Two complementary gyroid lattices occupy the same bounding box, slide through each other and stop on their interior walls

- **teal stops where the walls meet (x = 9.27 mm)** (passes 0 of 3 runs)
  - run 1: FAIL, \|0.00840704 - 0.00927271\| <= 0.0003
  - run 2: FAIL, \|0.00840704 - 0.00927271\| <= 0.0003
  - run 3: FAIL, \|0.00840704 - 0.00927271\| <= 0.0003
- **amber stops where the walls meet (x = -6.18 mm)** (passes 0 of 3 runs)
  - run 1: FAIL, \|-0.0056801 - -0.0061818\| <= 0.0003
  - run 2: FAIL, \|-0.0056801 - -0.0061818\| <= 0.0003
  - run 3: FAIL, \|-0.0056801 - -0.0061818\| <= 0.0003

### `heavy_tip_torus_chain` (example): fails

A 12-link torus chain released horizontally with a 50x heavier last link; no joints

- **heavy link is still hanging from the chain** (passes 0 of 3 runs)
  - run 1: FAIL, >= 0.1
  - run 2: FAIL, >= 0.1
  - run 3: FAIL, >= 0.1
- **heavy link stays within chain length of the anchor** (passes 0 of 3 runs)
  - run 1: FAIL, 1 outside
  - run 2: FAIL, 1 outside
  - run 3: FAIL, 1 outside

### `linked_rings_chain` (example): fails

Seven interlocked rings hang from a swinging eye: one link is elastic, one has lobes that travel around it

- **ring-on-ring overlap** (passes 0 of 3 runs)
  - run 1: FAIL, 0.0113092 m <= 0.0006 m
  - run 2: FAIL, 0.0113092 m <= 0.0006 m
  - run 3: FAIL, 0.0113092 m <= 0.0006 m

### `lobed_rotors` (example): fails

36 pairs of spinning six-lobed cages collide obliquely in zero gravity

- **total momentum conserved to 1 % of one body (3e-3 kg m/s)** (passes 0 of 3 runs)
  - run 1: FAIL, \|dP\|=2.52e-07, \|dL\|=8.81e-05
  - run 2: FAIL, \|dP\|=2.52e-07, \|dL\|=8.81e-05
  - run 3: FAIL, \|dP\|=2.52e-07, \|dL\|=8.81e-05

### `long_spiked_wheel` (example): fails

A 552 mm drum with ninety tapered spikes rolls across the floor on 4 mm spike tips

- **wheel reaches the far rail** (passes 0 of 3 runs)
  - run 1: FAIL, >= 0.25
  - run 2: FAIL, >= 0.25
  - run 3: FAIL, >= 0.25

### `mesh_pile_16k` (example): fails

16,384 mixed baked meshes settling into a stack in a bin

- **pile at rest at the end: every body under 0.15 m/s** (passes 0 of 3 runs)
  - run 1: FAIL, 0.500351 <= 0.15
  - run 2: FAIL, 0.462090 <= 0.15
  - run 3: FAIL, 0.319973 <= 0.15

### `mesh_pile_4k` (example): fails

4,096 mixed baked meshes settling into a stack in a bin

- **sampled penetration in every frame <= 8 mm** (passes 2 of 3 runs)
  - run 1: pass, 0.00684374 m <= 0.008 m (t=0.367 urchin_000055 in menger_sponge_000055)
  - run 2: FAIL, 0.00825528 m <= 0.008 m (t=0.567 urchin_000055 in menger_sponge_000055)
  - run 3: pass, 0.00740544 m <= 0.008 m (t=0.367 urchin_000055 in menger_sponge_000055)
- **pile at rest at the end: every body under 0.1 m/s** (passes 0 of 3 runs)
  - run 1: FAIL, 0.462156 <= 0.1
  - run 2: FAIL, 0.380663 <= 0.1
  - run 3: FAIL, 0.170467 <= 0.1

### `mesh_rain_4k_stress` (example): fails

4,096 tumbled baked meshes dropped from up to 1.5 m into a bin (impact stress case)

- **sampled penetration in every frame <= 8 mm** (passes 1 of 3 runs)
  - run 1: FAIL, 0.00913698 m <= 0.008 m (t=0.267 urchin_000435 in menger_sponge_000434)
  - run 2: pass, 0.00741901 m <= 0.008 m (t=0.467 urchin_000462 in menger_sponge_000462)
  - run 3: FAIL, 0.00858354 m <= 0.008 m (t=0.400 urchin_000148 in menger_sponge_000148)
- **pile at rest at the end: every body under 0.1 m/s** (passes 0 of 3 runs)
  - run 1: FAIL, 0.167067 <= 0.1
  - run 2: FAIL, 0.169973 <= 0.1
  - run 3: FAIL, 0.187708 <= 0.1

### `mesh_shoot_16k` (example): fails

Stack and shoot: 16,384 baked meshes in a bin, 576 launcher bodies (shoot mode: click or hold to fire)

- **pile at rest at the end: every body under 0.1 m/s** (passes 0 of 3 runs)
  - run 1: FAIL, 0.845336 <= 0.1
  - run 2: FAIL, 0.267525 <= 0.1
  - run 3: FAIL, 0.233776 <= 0.1

### `mesh_shoot_200k` (example): fails

Stack and shoot: 200,704 baked meshes in an 18.4 m bin, 2,208 launcher bodies (shoot mode: click or hold to fire)

- **sampled penetration at the end <= 3 mm** (passes 2 of 3 runs)
  - run 1: pass, 0.00267469 m <= 0.003 m (t=3.000 trefoil_knot0_004808 in s_hook4_004808)
  - run 2: pass, 0.00276522 m <= 0.003 m (t=3.000 gear3_009013 in menger_sponge7_009013)
  - run 3: FAIL, 0.00360563 m <= 0.003 m (t=3.000 urchin2_003607 in floor)
- **pile at rest at the end: every body under 0.1 m/s** (passes 0 of 3 runs)
  - run 1: FAIL, 1.20730 <= 0.1
  - run 2: FAIL, 0.953761 <= 0.1
  - run 3: FAIL, 1.12998 <= 0.1

### `mesh_shoot_4k` (example): fails

Stack and shoot: 4,096 baked meshes in a bin, 256 launcher bodies (shoot mode: click or hold to fire)

- **pile at rest at the end: every body under 0.1 m/s** (passes 0 of 3 runs)
  - run 1: FAIL, 0.390087 <= 0.1
  - run 2: FAIL, 1.18622 <= 0.1
  - run 3: FAIL, 0.214184 <= 0.1

### `pendulum_wave` (example): fails

256 rings swing on oblique hinge shafts; 32 shaft tilts give 32 periods, so the wall shows a travelling phase pattern

- **frictionless hinges lose under 5 % of the 82 mJ swing energy in 6 s** (passes 0 of 3 runs)
  - run 1: FAIL, drop=0.08089 <= 0.0041
  - run 2: FAIL, drop=0.08089 <= 0.0041
  - run 3: FAIL, drop=0.08089 <= 0.0041

### `ring_raceways` (example): fails

16 beads orbit inside free rings at 1 turn/s while each ring recoils around the shared mass centre

- **frictionless sliding contact loses under 2 % of the energy** (passes 0 of 3 runs)
  - run 1: FAIL, drop=0.08444 <= 0.0119
  - run 2: FAIL, drop=0.08444 <= 0.0119
  - run 3: FAIL, drop=0.08444 <= 0.0119

### `rolling_ball` (example): fails

A ball rolling without slipping on a flat floor must keep its speed

- **ball keeps 98 % of its speed over 2 s (exact answer: 100 %)** (passes 0 of 3 runs)
  - run 1: FAIL, >= 0.98
  - run 2: FAIL, >= 0.98
  - run 3: FAIL, >= 0.98
- **ball keeps 98 % of its spin over 2 s** (passes 0 of 3 runs)
  - run 1: FAIL, >= 19.6
  - run 2: FAIL, >= 19.6
  - run 3: FAIL, >= 19.6

## Examples

| Scene | Moving bodies | Step (ms) | Checks passed, per run | Status |
|---|---:|---:|---|---|
| `box_stack_ten_high` | 10 | 0.103 | 4/4, 4/4, 4/4 | passes |
| `burr_puzzle_three_ways` | 19 | 0.761 | 2/5, 2/5, 2/5 | **fails** |
| `chainmail_four_in_one` | 575 | 1.61 | 2/2, 2/2, 2/2 | passes |
| `chainmail_four_in_one_2304` | 2,303 | 1.94 | 2/2, 2/2, 2/2 | passes |
| `complex_sdf_tower` | 35 | 0.656 | 2/4, 2/4, 2/4 | **fails** |
| `domino_run` | 12 | 0.303 | 5/5, 5/5, 5/5 | passes |
| `gyroid_interlock_array_1296` | 2,592 | 0.756 | 6/7, 6/7, 6/7 | **fails** |
| `gyroid_interlock_array_64` | 128 | 0.324 | 7/7, 7/7, 7/7 | passes |
| `gyroid_interlock_pair` | 2 | 0.097 | 5/7, 5/7, 5/7 | **fails** |
| `heavy_tip_torus_chain` | 11 | 0.167 | 2/4, 2/4, 2/4 | **fails** |
| `heavy_top_box_stack` | 10 | 0.103 | 5/5, 5/5, 5/5 | passes |
| `linked_rings_chain` | 6 | 0.284 | 3/4, 3/4, 3/4 | **fails** |
| `lobed_rotors` | 72 | 0.093 | 3/4, 3/4, 3/4 | **fails** |
| `loco_caterpillar` | 2 | 1.10 | 7/7, 7/7, 7/7 | passes |
| `loco_circle` | 4 | 0.541 | 6/6, 6/6, 6/6 | passes |
| `loco_course` | 17 | 0.927 | 15/15, 15/15, 15/15 | passes |
| `loco_crabs` | 5 | 0.872 | 9/9, 9/9, 9/9 | passes |
| `loco_crawlers` | 7 | 0.641 | 12/12, 12/12, 12/12 | passes |
| `loco_crowd` | 71 | 1.40 | 146/146, 146/146, 146/146 | passes |
| `loco_hoppers` | 6 | 0.254 | 12/12, 12/12, 12/12 | passes |
| `loco_millipede` | 2 | 1.19 | 5/5, 5/5, 5/5 | passes |
| `loco_octopus` | 6 | 1.28 | 10/10, 10/10, 10/10 | passes |
| `loco_pen` | 11 | 1.13 | 11/11, 11/11, 11/11 | passes |
| `loco_tidepool` | 11 | 1.13 | 13/13, 13/13, 13/13 | passes |
| `loco_walkers` | 8 | 0.414 | 13/13, 13/13, 13/13 | passes |
| `loco_wave_bars` | 3 | 0.442 | 8/8, 8/8, 8/8 | passes |
| `long_spiked_wheel` | 1 | 0.070 | 5/6, 5/6, 5/6 | **fails** |
| `marble_conveyor` | 256 | 0.818 | 2/2, 2/2, 2/2 | passes |
| `mesh_drop_pair` | 2 | 0.089 | 4/4, 4/4, 4/4 | passes |
| `mesh_pile_16k` | 16,384 | 18.4 | 3/4, 3/4, 3/4 | **fails** |
| `mesh_pile_4k` | 4,096 | 5.10 | 4/5, 3/5, 4/5 | **fails** |
| `mesh_pile_512` | 512 | 1.02 | 5/5, 5/5, 5/5 | passes |
| `mesh_rain_4k_stress` | 4,096 | 5.00 | 3/5, 4/5, 3/5 | **fails** |
| `mesh_shoot_16k` | 16,960 | 5.84 | 3/4, 3/4, 3/4 | **fails** |
| `mesh_shoot_200k` | 202,912 | 94.5 | 3/4, 3/4, 2/4 | **fails** |
| `mesh_shoot_4k` | 4,352 | 1.97 | 3/4, 3/4, 3/4 | **fails** |
| `painted_tunnel` | 3 | 0.089 | 6/6, 6/6, 6/6 | passes |
| `pendulum_wave` | 256 | 0.467 | 3/4, 3/4, 3/4 | **fails** |
| `puffer_press` | 9 | 0.495 | 8/8, 8/8, 8/8 | passes |
| `ring_raceways` | 32 | 0.176 | 5/6, 5/6, 5/6 | **fails** |
| `ring_toss` | 3 | 0.107 | 4/4, 4/4, 4/4 | passes |
| `rings_on_tilted_rod` | 3 | 0.145 | 3/3, 3/3, 3/3 | passes |
| `rolling_ball` | 1 | 0.101 | 3/5, 3/5, 3/5 | **fails** |
| `sprung_lander` | 2 | 2.74 | 10/10, 10/10, 10/10 | passes |
| `squeeze_toy` | 5 | 0.574 | 13/13, 13/13, 13/13 | passes |
| `tentacle_anemones` | 8 | 0.232 | 8/8, 8/8, 8/8 | passes |
| `tentacle_conveyor` | 4 | 0.216 | 6/6, 6/6, 6/6 | passes |
| `tentacle_stir` | 114 | 1.04 | 7/7, 7/7, 7/7 | passes |
| `tentacle_tangle` | 16 | 1.17 | 3/3, 3/3, 3/3 | passes |
| `torus_chainmail_drape` | 280 | 0.300 | 3/3, 3/3, 3/3 | passes |
| `toy_box` | 11 | 1.24 | 10/10, 10/10, 10/10 | passes |

## Making them again

```sh
npm ci
scripts/run_results.sh OUT_DIR 3            # simulate and check every scene, three times (two to three hours here; most of it is the checker)
node scripts/collect_results.mjs OUT_DIR > web/data/results.json
node scripts/results_md.mjs > RESULTS.md
```
