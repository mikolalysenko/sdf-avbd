# Reproducing the contact measurements

Run these commands at the repository root after `npm ci`. Use an empty scratch
directory for `OUT`. Keep the checkout clean so the scripts can record its revision.

## GPU pass timings and counts

```sh
node scripts/collisions/profile.mjs > "$OUT/profile.json"
node --test test/collisionReport.test.js
```

The JSON in [web/collisions](../../web/collisions/) records one full run with
native Dawn WebGPU, device timestamps and sleeping disabled. The tests check
the published data. Review any new recording before replacing it.

[passes.mjs](passes.mjs) separates dispatches in the engine's existing step
encoder. Broad phase runs from `clear_broadphase` through `query_spatial_hash`.
Narrow phase includes the dispatch sizing kernels, classification, carried
polish, swept guard, search, seed polish and emission through
`prepare_contact_indirect`. The predictor builds the swept boxes before both
intervals. Graph construction, any subsequent surface refresh in AVBD, solving,
integration and output lie outside them. Extra pass boundaries have overhead.
Use the uninstrumented CLI for whole-step latency.

The profiler copies the compact counter header after each timed interval of
narrow phase. It maps timestamps and those counters in batches of up to 128 GPU
ticks. It sums substep nanoseconds per nominal step before taking each
percentile at sorted index `floor(p * steps)`. Combined timing pairs the two
intervals on each step before sorting. Adding two medians would give a
different statistic.

- `candidates` counts broad-phase pairs. Some are rejected or skipped with
  a separation certificate. `carried` and `search` count the two work queues.
- `swept` is a subset of `search`. A guard test need not detect an impact.
- `seeds` counts entries sent to search polish, including old witnesses
  resubmitted in a full search. `rows` counts emitted contacts from both
  paths, including speculative rows with no load.
- Counts accumulate over time. Two sightings of the same pair count twice.
  A queue overflow or replay invalidates this diagnostic run.
## Figures from the 3D solver

```sh
node scripts/collisions/record.mjs > "$OUT/trace.json"
```

Both recordings in the guide were made on the public
[engine at b0a4b7f](https://github.com/mikolalysenko/sdf-avbd/tree/b0a4b7f).
The scripts live alongside the resulting data in the newer documentation commit.
The timings cover the whole suite. The force recorder runs separately with
timestamps off. Its diagnostic bindings require the general contact layout,
a small scene and a single local origin per body.

- [cradle.json](../../web/collisions/cradle.json) is a two-body measurement.
  The first step has a new pair. The overlay records the start and end of
  each GPU polish operation in seed order. The square grids in the figure
  are separate evaluations of the compiled fields on the predicted central
  slice. Each entry is `[dBase, dBall, lowerBound]` in metres, in rows from
  bottom to top. They illustrate the bound, not an octree trace.
- [glancing.json](../../web/collisions/glancing.json) is an elastic impact.
  The ball has Young’s modulus 3 kPa in `drops` and 6 kPa in `stiff`. The
  four runs in each set use the value in the key for both friction coefficients.
  The two tutorial inputs are separate from the official scenarios.
- The wave and hole tracks come from the same full run of
  [scene 08](../../scenarios/08_portable_hole_and_wave.json). For the hole,
  the plot uses only the centre and number of rows.
  [crossing.mjs](crossing.mjs) saves the first search fraction flagged by the
  guard for a pellet and the shield in the first output interval of
  [scene 12](../../scenarios/12_thin_plates_and_cards.json).
  The time fraction selects a search pose. It is not an exact impact time.

[record.mjs](record.mjs) uses a GPU copy of the contact geometry made just
after emission. A read-only graphics diagnostic builds display vectors after
the solve on the last tick of each output frame. It maps one staging buffer
only after the entire run. The trace includes initial states and uses SI units.
Small last-digit differences are possible across adapters and dispatch orders.

| Field | Meaning |
|---|---|
| `x,y,z`, `vx,vy,vz` | Ball centre and velocity |
| `angle`, `spin` | Angle of the local z axis projected onto x-z, and world angular velocity about y |
| `s`, `rate` | First modal coordinate and its rate |
| `gap` | Signed value at emission, before solving |
| `p`, `rest`, `other` | Shared world point after any refresh, selected material anchor, opposite body index |
| `n`, `N` | Unit normal toward the selected body and compressive multiplier magnitude |
| `ft`, `T`, `mu` | Tangential reaction on that body, its magnitude and friction coefficient |
| `torque`, `load` | y component of the point-force moment about the final centre, and its projection onto the centred first mode using separate normal and sticking anchors |
| `slip` | Length of relative material velocity at the two normal anchors projected onto the tangent plane at the end of the step |
| `partsX`, `slipX` | Signed x contributions from translation, rotation and deformation after tangential projection, and the x component of the projected relative velocity, in m/s |

The underlying signed dual for compression is nonpositive. With the A-side
convention, `F = -lambda_n n - lambda_1 t1 - lambda_2 (n × t1)`. The plot
reverses this for B. The force has units of newtons. These are the stored
AVBD point multipliers, including any base pressure. They exclude separate
rolling moments, position cleanup and velocity recovery. They are neither
integrated impulses nor measured force histories between output frames.
The torque and modal load illustrate the virtual work of that point force.
The material speed is a diagnostic. The friction update itself uses stick
displacements, with stiffness and multipliers carried between steps.

At frame 25 with μ = 0.3, the two ball centres differ in speed along x by
less than 0.001 m/s. For the 6 kPa ball the contributions are +0.378,
−0.194 and −0.210 m/s, so the material at the contact moves left. Its
frictional reaction is +0.546 N along x. The 3 kPa ball has +0.247 m/s of
slip along x and a tangential reaction of −1.893 N. See the
[comparison](https://mikolalysenko.github.io/sdf-avbd/collisions/?mu=0.3&E=6000&frame=25&outline=modulus#slip).

## Impact and scene illustrations

After running the official suite in the chosen directory, generate the
displacement map and the multi-frame views with NumPy and ffmpeg installed.

```sh
python3 scripts/collisions/displacements.py "$OUT/14_gyroid_stack_100k" > "$OUT/displacements.json"
node scripts/collisions/frames.mjs "$OUT/views"
```

The map uses the checker's rigid centres at every recorded time and the
original brick indices. The threshold is the same 50 mm as the displacement
check. Each front-view square counts bricks along a line of sight through the
original array. A bar counts them in one depth layer. The wrecker is excluded
from both views and counted separately in the data. The checker tests the
full dynamic population only at 1.5 s for this gate.

The scene strips use the shared WebGPU renderer. The first, intermediate and
last frames are cropped consistently within each scene. Copy the JPEG files
from `views` to `web/collisions/frames` when updating the report.

## Display and print

The guide renders the saved data and its labels with browser SVG. Force plots
use the stored multipliers. The **Material points** view projects the initial
loaded anchor and the current normal anchor on the recorded axial section.
The right view follows the centre horizontally. It draws the same material grid
after the recorded diagonal stretch and rotation. Normal anchors can change
while the original marker stays attached to the same piece of material.

To regenerate the 12-page PDF from the checked-in measurements and JPEGs, run

```sh
uv run --with reportlab==5.1.3 --with matplotlib==3.11.2 python scripts/collisions/paper.py "$OUT/sdf-contact.pdf"
```

The export embeds the DejaVu fonts distributed with Matplotlib. Check the text
and all twelve pages before updating [the published PDF](../../web/collisions/sdf-contact.pdf).
The worked examples describe this recording. Review their numbers after a new
measurement.

Start the site with `npm start`. In another terminal, check the layouts, both
teaching inputs, all parameter combinations, downloads and the fallback using

```sh
node scripts/collisions/check.mjs http://127.0.0.1:8080/ --live
```

The guide and live viewer share [contact.glsl](../../web/collisions/contact.glsl).
Its three worked cases use small, illustrative loads. This check compiles
the displayed code with WebGL 2, tests the outputs against those examples
and five boundary or history cases, and verifies the copy and download controls.
The simulation itself uses the full WebGPU solver.

Set `CHROME` to your browser executable if Chrome is outside its default macOS
location. Omit `--live` to run the recorded figures on a machine without WebGPU.
The same command accepts a static site root, including a subdirectory.
