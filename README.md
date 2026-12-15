# Signed Distance Physics

A GPU physics engine in which every body is a signed distance function. Contact between any two bodies is found from
the two functions alone, the step is solved with augmented vertex block descent, and all of it runs in WebGPU
compute shaders: the same ones in a browser and on the command line.

**[Site](https://mikolalysenko.github.io/sdf-avbd/)** ·
**[Live demo](https://mikolalysenko.github.io/sdf-avbd/demo/)** ·
**[How contact works](https://mikolalysenko.github.io/sdf-avbd/method/)** ·
**[Results](https://mikolalysenko.github.io/sdf-avbd/results/)** ·
**[Scenes](https://mikolalysenko.github.io/sdf-avbd/scenes/)**

[![102,400 gyroid-carved bricks struck by a spiked wrecker](https://mikolalysenko.github.io/sdf-avbd/media/14_gyroid_stack_100k_1.jpg)](https://mikolalysenko.github.io/sdf-avbd/scenes/#14_gyroid_stack_100k)

| | | |
|---|---|---|
| [![clock escapement](https://mikolalysenko.github.io/sdf-avbd/media/05_mechanical_clock_thumb.jpg)](https://mikolalysenko.github.io/sdf-avbd/scenes/#05_mechanical_clock) | [![elastic toys](https://mikolalysenko.github.io/sdf-avbd/media/07_squishy_toy_stack_thumb.jpg)](https://mikolalysenko.github.io/sdf-avbd/scenes/#07_squishy_toy_stack) | [![tide pool](https://mikolalysenko.github.io/sdf-avbd/media/loco_tidepool_thumb.jpg)](https://mikolalysenko.github.io/sdf-avbd/scenes/#loco_tidepool) |

## What it is

- **Any shape, one contact routine.** Primitives, unions and cuts of them, free expressions and meshes baked into
  grids are compiled into shader functions. There is no code for a particular pair of shapes: every pair goes
  through the same search, which may only evaluate the two functions and their gradients.
- **Rigid, elastic and self-moving bodies.** A map from material to space gives a body up to four extra
  coordinates. Left free with a material law they make it elastic; driven by a program they make it walk or crawl.
- **Everything on the GPU.** Broad phase, contact search, graph colouring, solve and integration are compute
  passes; nothing is read back while stepping. The largest benchmark scene has 102,401 moving bodies.
- **A fixed benchmark with an independent checker.** `scenarios/` holds 14 scenes whose files are locked by
  checksum, and `verify.py` judges a run from the trajectory file alone.

The method is written out in [`signed-distance-physics.md`](signed-distance-physics.md); the
[method page](https://mikolalysenko.github.io/sdf-avbd/method/) walks one pair of bodies through it. The solver
follows [Augmented Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/avbd/) (Giles, Diaz and
Yuksel, SIGGRAPH 2025).

## Where it stands

Measured on 2026-12-15 on an Apple M6, three runs of every scene, with island sleeping off:

- **Benchmark suite: 13 of 14 scenes pass every check in every run.** `04_vthread_nut_and_bolt` fails 3 of its 8
  checks each time: the nut does not travel down the thread and seat on the bolt head. The suite's rule is that a
  failing check is an engine bug, so that is an open bug. A step of the 16,384-body scene takes 1.44 ms against a
  limit of 18 ms, and a step of the 102,401-body scene 5.41 ms against 45 ms.
- **Examples: 34 of 51 scenes pass every check in every run**, and the same 17 fail in all three. Several of the
  examples are there because they are hard. The piles of baked meshes never come fully to rest (six scenes, three
  of which also exceed a penetration limit in some runs); the conservation tests lose momentum, energy or rolling
  speed (`lobed_rotors`, `ring_raceways`, `pendulum_wave`, `rolling_ball`); two assemblies that should stay
  standing come apart (`burr_puzzle_three_ways`, `complex_sdf_tower`); `heavy_tip_torus_chain` drops its heavy
  link and `linked_rings_chain` lets rings overlap; the two interlocking gyroids stop 0.5 to 0.9 mm short of where
  their walls meet (`gyroid_interlock_pair`) and the array of 1,296 such pairs is not quite at rest at the end
  (`gyroid_interlock_array_1296`); and `long_spiked_wheel` stops short of the far rail.

Full tables, with the verifier's output for everything that fails, are in [`RESULTS.md`](RESULTS.md) and on the
[results page](https://mikolalysenko.github.io/sdf-avbd/results/).

## Run it

```sh
npm ci
npm start                      # the site and the live demo on http://127.0.0.1:8080 (PORT and HOST are honoured)
npm test                       # 146 tests, most of them on the GPU

./sdf-sim scenarios/05_mechanical_clock.json out/clock
uv run --with numpy python3 verify.py check scenarios/05_mechanical_clock.json out/clock
```

The simulator runs headless on Dawn through the [`webgpu`](https://www.npmjs.com/package/webgpu) package; the
demo needs a browser with WebGPU. The checker needs Python with numpy (`uv run --with numpy` supplies it). Made and
measured with Node 26 on macOS.

Recent versions of npm do not run a dependency's install script until it is approved, and print a warning about
`webgpu`'s. The engine works without it here; if the simulator fails to load its native module, run
`npm install-scripts approve webgpu` and install again.

The whole benchmark:

```sh
./run.sh ./sdf-sim out                                         # all 14 scenes
uv run --with numpy python3 verify.py suite scenarios out
```

Every scene, benchmark and examples, with its checks and extra oracles (this is how the results were made):

```sh
scripts/run_results.sh OUT_DIR 3
node scripts/collect_results.mjs OUT_DIR > web/data/results.json
```

## Layout

| Path | What |
|---|---|
| `signed-distance-physics.md` | The specification: the physics, the contact method, the solver, the scene and trajectory formats |
| `scenarios/` | The 14 benchmark scenes (read-only; `verify.py` checks their SHA-256) |
| `verify.py` | The checker: `validate`, `check`, `suite`, `selftest` |
| `examples/` | 51 more scenes with checks of their own, their generators in `examples/tools/`, notes in [`examples/README.md`](examples/README.md) |
| `sdf-sim` | Command-line simulator: `./sdf-sim SCENE.json OUTPUT_STEM` |
| `src/core/` | Scene loading, the shape compiler (expressions to WGSL with gradients), mesh baking, material maps |
| `src/gpu/` | The engine: WGSL kernels and their orchestration, and the renderer the demo uses |
| `src/server.js` | `npm start`: serves `web/` and the modules above |
| `web/` | The site: overview, live demo (`demo/`), method (`method/`), results, scenes, and three 2D teaching pages (`principles/`) |
| `test/` | `npm test` |
| `scripts/` | Results, recordings, site build, benchmarks, browser checks of the demo |

## The site

`npm start` serves the same pages as the public site. The static copy on the `gh-pages` branch is made by

```sh
node scripts/render_media.mjs MEDIA_DIR                 # a clip and three stills of every scene (needs ffmpeg)
node scripts/pipeline_counts.mjs SCENE.json ... > web/data/pipeline.json
node scripts/stage_times.mjs SCENE.json ... > web/data/stages.json
node scripts/build_site.mjs _site --media MEDIA_DIR
```

Recordings are not kept on `main`; without them the pages say so and everything else works. To see them locally,
take them from the published branch, or record your own and point `MEDIA_DIR` at them:

```sh
git worktree add _site origin/gh-pages
MEDIA_DIR=_site/media npm start
```

The clips of the two largest benchmark scenes (13 and 14) were recorded with `--min-seconds 6`, a quarter of real
time. `node scripts/site_check.mjs BASE_URL IMG_DIR` loads every page in headless Chrome and fails on a missing file,
a script error, a picture that does not load or a page wider than the screen; `WIDTH=390` runs it as a phone.

## About this repository

This is an export of a working repository at one revision. The engine was written with AI coding agents against the
specification; the benchmark scenes and the checker are fixed inputs and were not changed to suit it. Working notes
and review documents were left out, so a scene's `notes` field may mention a review or a file that is not here.

No licence has been chosen yet.
