# Reproducing the measurements

See the [results](https://mikolalysenko.github.io/sdf-avbd/results/) for scene checks, step times
and raw data. The [benchmark page](https://mikolalysenko.github.io/sdf-avbd/benchmarks/) compares
the earlier public build with the updated engine.

## Collision detection

[See the interactive profile](https://mikolalysenko.github.io/sdf-avbd/collisions/#results) for broad-phase and
narrow-phase GPU times on 11,760 nominal steps from the December 20 run of `b0a4b7f`. The 102,401-body
scene took 4.021 ms at the median for detection, including 3.587 ms for the narrow phase.
This run splits compute passes for timing. The December 17 measurements below give the official whole-step
results. [Reproduce the figures](scripts/collisions/README.md) or [read the paper](web/collisions/sdf-contact.pdf).

## Measurement scope

The December 17, 2026 report covers one complete run from 17:19 to 19:46 UTC on an Apple M6.
The build identifier `44eaa95` in the data names the development checkout used to collect the run.
The public release includes the same 42 engine modules and 70 inputs. It also includes later changes
to playback, the site server, tests and documentation. The earlier public build is `ee31855`.

| Suite | Scenes passed | Checks passed | Automatic skips |
|---|---:|---:|---:|
| Official | 14 of 14 | 96 | 2 |
| Examples including baked meshes | 56 of 56 | 531 | 0 |

The two largest trajectories have a 10 Hz output rate. The checker marks their velocity consistency
rows skipped. The website excludes both rows from the count of measured checks. The
[settling plots](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#settling) also report motion
between output frames.

## Run the official suite

Use a clean checkout with Node.js, a WebGPU adapter supported by Dawn and Python with NumPy.
The measurements used Python 3.12 and Node 26.13.0 on macOS. Island sleeping is off by default.
Choose an empty directory on a volume with room for the trajectories.

```sh
npm ci
npm test
export UV_PYTHON=3.12
./run.sh ./sdf-sim out
uv run --with numpy python3 verify.py suite scenarios out
```

The verifier checks the SHA-256 of each official input. For an individual scene, pass its input path
and output stem to `verify.py check`. The [example guide](examples/README.md) covers supplemental
measurements. Baked-grid examples use `scripts/mesh_check.mjs`.

## Run all 70 scenes

Keep other GPU work idle for timing runs. Each repetition runs the solver serially and then verifies
the outputs. The script retains the binary files, headers, checker logs and supplemental measurements.
Use a fresh output directory. To check repeatability, increase the run count to 3 and compare the SHA-256
of each binary trajectory. Headers also include timings, which can change between runs.

```sh
scripts/run_results.sh OUT_DIR 1
node scripts/collect_results.mjs OUT_DIR > OUT_DIR/results.json
node scripts/example_report.mjs OUT_DIR/run1 > OUT_DIR/examples.json
uv run --with numpy python3 verify.py suite scenarios OUT_DIR/run1 > OUT_DIR/suite.txt
node scripts/benchmark_report.mjs "$(cat OUT_DIR/run1/revision)" OUT_DIR/run1 OUT_DIR/suite.txt OUT_DIR/run1 > OUT_DIR/latest.json
python3 -B scripts/archive_threads.py OUT_DIR/run1 OUT_DIR/thread-runs.zip --results OUT_DIR/results.json
```

Collect from the same clean commit. Once the checks have passed, copy the report to
`web/data/results.json` and run `node scripts/results_md.mjs > RESULTS.md`.
When publishing a new comparison, regenerate the paired profiles and trajectory plots from those
same builds before updating the page. The tests compare each report with its inputs and the main table.

## Read the timing columns

The 15 limits apply to the median active step on the GPU, with island sleeping off.
The p95 column shows the 95th percentile of the step distribution.
Startup, compilation, rendering and writing trajectories take additional time.

| Scene | Measured median step | Limit |
|---|---:|---:|
| V-thread nut and bolt | 0.1327 ms | 1.5 ms |
| Torque reversal | 0.1304 ms | 1.5 ms |
| 16k gyroid blocks | 1.5799 ms | 18 ms |
| 100k impact | 7.4837 ms | 45 ms |

The 200k mesh launcher has no step budget. Its median rose from 100.865 to 255.335 ms.
It passes its motion checks. View the [mesh speeds](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#mesh-speed)
to see how the pieces come to rest.

The [paired profiler](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#profile) measures two runs per
revision in baseline, candidate, candidate, baseline order. Across the 14 scenarios, solving and cache
writeback took 5.8% longer. Including graph construction and velocity recovery, the three stages together
took 12.2% longer. The profiler adds instrumentation. Use the regular CLI for the step budgets.

To repeat the profile, start in the candidate checkout and set `BASELINE` to the earlier checkout.
Both need their own installed dependencies.

```sh
SDF_BASE="$BASELINE" node scripts/bench_solver.mjs scenarios/*.json > OUT_DIR/profile.jsonl
node scripts/solver_report.mjs "$(git -C "$BASELINE" rev-parse --short HEAD)" "$(git rev-parse --short HEAD)" OUT_DIR/profile.jsonl > OUT_DIR/solver.json
```

## Check the threads

For the official nut, the thread lead is measured between heights 185 and 95 mm.
The verifier measured 0.001 mm of error against 1.5 mm allowed. At 120 samples per second
the nut stayed within 0.05 mm of the seat from 3.29 seconds onward. The turn count and stored
spin settled at 3.34 seconds. At the last frame it had turned 7.70 times and reached 78.00 mm
with zero spin.

Set `SCRATCH` to an existing directory on a volume with room for the outputs.
Both checkouts receive the same generated inputs.

```sh
node scripts/thread_offsets.mjs "$BASELINE" "$SCRATCH" > "$SCRATCH/thread-offsets.json"
node scripts/thread_neighbors.mjs "$BASELINE" "$PWD" "$SCRATCH" > "$SCRATCH/thread-neighbors.json"
node scripts/thread_loads.mjs "$BASELINE" "$PWD" "$SCRATCH" > "$SCRATCH/thread-loads.json"
```

The release candidate passed five translations through 100 km, both thread motions with ten surrounding
populations each, and 64 loaded stops. The loaded sweep covers both hands, 16 initial orientations
and eight release times at two positions. The [recorded curves](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#thread-neighbors)
use the measured output positions and velocities.
