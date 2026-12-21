# Signed Distance Physics

A GPU physics engine in which every body is a signed distance function. Contact between any two bodies is found from
the two functions alone, the step is solved with augmented vertex block descent, and all of it runs in WebGPU
compute shaders shared by the browser and the command line.

**[Site](https://mikolalysenko.github.io/sdf-avbd/)** ·
**[Live demo](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=04_vthread_nut_and_bolt&cutaway=1&play=1)** ·
**[Collision guide](https://mikolalysenko.github.io/sdf-avbd/collisions/)** ·
**[How contact works](https://mikolalysenko.github.io/sdf-avbd/method/)** ·
**[Results](https://mikolalysenko.github.io/sdf-avbd/results/)** ·
**[Scenes](https://mikolalysenko.github.io/sdf-avbd/scenes/)**

[![102,400 gyroid-carved bricks struck by a spiked wrecker](https://mikolalysenko.github.io/sdf-avbd/media/14_gyroid_stack_100k_1.jpg)](https://mikolalysenko.github.io/sdf-avbd/scenes/#14_gyroid_stack_100k)

| | | |
|---|---|---|
| [![clock escapement](https://mikolalysenko.github.io/sdf-avbd/media/05_mechanical_clock_thumb.jpg)](https://mikolalysenko.github.io/sdf-avbd/scenes/#05_mechanical_clock) | [![elastic toys](https://mikolalysenko.github.io/sdf-avbd/media/07_squishy_toy_stack_thumb.jpg)](https://mikolalysenko.github.io/sdf-avbd/scenes/#07_squishy_toy_stack) | [![tide pool](https://mikolalysenko.github.io/sdf-avbd/media/loco_tidepool_thumb.jpg)](https://mikolalysenko.github.io/sdf-avbd/scenes/#loco_tidepool) |

## How two fields produce a force

[Explore the illustrated guide](https://mikolalysenko.github.io/sdf-avbd/collisions/) or
[read the PDF](web/collisions/sdf-contact.pdf). The diagrams replay 3D measurements without requiring WebGPU.

- [Step through a GPU search](https://mikolalysenko.github.io/sdf-avbd/collisions/#search) from a pair of fields to two separate contacts.
- [Change friction at impact](https://mikolalysenko.github.io/sdf-avbd/collisions/?mu=0.3&frame=19#forces) and inspect the force, torque and axial deformation.
- [Step through the GLSL contact solver](https://mikolalysenko.github.io/sdf-avbd/collisions/#solver). See which line releases a contact, keeps friction or limits it, then copy [the eight-line update](web/collisions/contact.glsl).
- [Track the first loaded point](https://mikolalysenko.github.io/sdf-avbd/collisions/?view=material&frame=25#forces) and [see how stiffness reverses slip](https://mikolalysenko.github.io/sdf-avbd/collisions/?mu=0.3&E=6000&frame=25#slip).
- [Follow the material](https://mikolalysenko.github.io/sdf-avbd/collisions/#motion) through a travelling wave and a moving cutout.
- [Inspect the measured costs](https://mikolalysenko.github.io/sdf-avbd/collisions/#results) of the broad and narrow phases for all 14 benchmark scenes.

## What it is

- **Any shape, one contact routine.** Primitives, unions and cuts of them, free expressions and meshes baked into
  grids are compiled into shader functions. Every pair goes
  through the same search, which may only evaluate the two functions and their gradients.
- **Rigid, elastic and self-moving bodies.** A map from material to space gives a body up to four extra
  coordinates. A material law gives the body elasticity. A program can drive the coordinates to make it walk or crawl.
- **Everything on the GPU.** Broad phase, contact search, graph colouring, solve and integration are compute
  passes. Readback is limited to output frames and compact counters. The largest benchmark scene has 102,401 moving bodies.
- **A fixed benchmark with an independent checker.** `scenarios/` holds 14 scenes whose files are locked by
  checksum, and `verify.py` judges a run from the trajectory file alone.

The method is written out in [`signed-distance-physics.md`](signed-distance-physics.md). The
[method page](https://mikolalysenko.github.io/sdf-avbd/method/) walks one pair of bodies through it. The solver
follows [Augmented Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/avbd/) (Giles, Diaz and
Yuksel, SIGGRAPH 2025).

## Release 1.1.0

[Watch the V-thread cutaway](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=04_vthread_nut_and_bolt&play=1&cutaway=1&recording=1)
or [run it on your GPU](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=04_vthread_nut_and_bolt&play=1&cutaway=1).
The nut descends from 200 mm to the 78 mm seat, turns 7.70 times and stops. In the previous public
build it was still at 143.27 mm when the run ended. The [motion plot](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#nut-motion)
shows its height and rotation at each output frame.

**All 14 official scenarios and all 56 examples passed** in the December 17 run on an Apple M6 with
sleeping disabled. The checkers reported 627 measured passes. The two 10 Hz gyroid recordings skip the
automatic velocity comparison. All 15 median GPU step limits passed, including 7.4837 ms against a 45 ms
limit for the 102,401-body impact.

Five [new examples](examples/README.md) cover opposing threads, torque reversal, free rotation,
the transition from sliding to rolling and tipping blocks. In the creature pen the hexapod starts
80 mm farther from the center so it has room to land. The checks retain their original limits.

In a separate paired profile, the solver and cache stage took 5.8% longer. Graph construction,
solving and velocity recovery together took 12.2% longer. In the 200k mesh launcher the median
step rose from 100.865 ms to 255.335 ms. See the [full tables](RESULTS.md),
[paired profiles](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#profile) and
[reproduction notes](BENCHMARKS.md).

## Run the app

[Download the app with its 87 recordings](https://github.com/mikolalysenko/sdf-avbd/releases/download/v1.1.0/sdf-avbd-1.1.0-site.zip).
Unzip it and run `node serve.mjs` in that folder. Open [the local app](http://127.0.0.1:8080/).
The recordings work without WebGPU. A WebGPU browser lets you run the solver, move the camera and
grab objects during play. The first compilation can take a while. The
[release](https://github.com/mikolalysenko/sdf-avbd/releases/tag/v1.1.0) also includes
three thread trajectories, the measurement report and SHA-256 checksums.

## Run from source

Use Node.js, a WebGPU adapter supported by Dawn, and Python with NumPy for the checker.
The measurements used Node 26.13.0, Python 3.12 and `webgpu` 0.6.2.

```sh
npm ci
npm start
```

In another terminal you can simulate one scene, verify it and run the tests.

```sh
./sdf-sim scenarios/04_vthread_nut_and_bolt.json out/nut
uv run --with numpy python3 verify.py check scenarios/04_vthread_nut_and_bolt.json out/nut
npm test
```

Both servers use `127.0.0.1:8080` by default and honor `HOST` and `PORT`. Use localhost or HTTPS
for WebGPU. The web app and CLI compile the same shaders from `src/gpu`.

## Layout

| Path | What |
|---|---|
| `signed-distance-physics.md` | Specification of the physics, contact method, solver, scenes and trajectories |
| `scenarios/` | The 14 benchmark scenes (read-only, `verify.py` checks their SHA-256) |
| `verify.py` | Checker for `validate`, `check`, `suite`, `selftest` |
| `examples/` | 56 more scenes with checks of their own, their generators in `examples/tools/`, notes in [`examples/README.md`](examples/README.md) |
| `sdf-sim` | Command-line simulator `./sdf-sim SCENE.json OUTPUT_STEM` |
| `src/core/` | Scene loading, the shape compiler (expressions to WGSL with gradients), mesh baking, material maps |
| `src/gpu/` | WGSL kernels and their orchestration, and the renderer the demo uses |
| `src/server.js` | `npm start` serves `web/` and the modules above |
| `web/` | Site overview, live demo (`demo/`), method (`method/`), results, scenes, and three 2D teaching pages (`principles/`) |
| `test/` | `npm test` |
| `scripts/` | Results, recordings, site build, benchmarks, browser checks of the demo |

## The site

`npm start` serves the same pages as the public site. The static copy on the `gh-pages` branch is made by

```sh
sh scripts/render_views.sh MEDIA_DIR                   # 87 clips and their stills (needs ffmpeg)
node scripts/pipeline_counts.mjs SCENE.json ... > web/data/pipeline.json
node scripts/stage_times.mjs SCENE.json ... > web/data/stages.json
node scripts/build_site.mjs _site --media MEDIA_DIR
```

To see recordings locally, use the published branch or point MEDIA_DIR at the directory you rendered.

```sh
git worktree add _site origin/gh-pages
MEDIA_DIR=_site/media npm start
```

Run `node scripts/site_check.mjs BASE_URL IMG_DIR` against a build with recordings. It checks
the app, clips, scene links, measurements and page widths in headless Chrome. Use `WIDTH=390`
to check a phone layout. `WEBGPU_STARTUP_SECONDS` gives the initial shader compilation more time
on a cold browser profile.

## About this repository

The engine was written with AI coding agents against the specification.
The benchmark scenes and the checker are fixed inputs. Working notes
and review documents were left out, so a scene's `notes` field may mention a review or a file that is not here.

No licence has been chosen yet.
