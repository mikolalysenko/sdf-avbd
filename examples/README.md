# Example scenes

Fifty-six scenes in the same `sdp-scenario-2` format as `scenarios/`. They are not part of the benchmark suite and
are not checksum-locked. The live demo lists every `*.json` file here.

Each file carries a `source` (where the scene came from), `notes` (what it shows and the oracle behind it) and
`checks` that `verify.py check` evaluates. Several scenes also have an oracle that the verifier cannot express
(ring topology, burr play, rolling without slip, pendulum periods); those are in `scripts/example_oracles.py`.
Scenes with meshes baked into grids (`mesh_*`) are checked by `scripts/mesh_check.mjs`, because `verify.py` is
fixed and has no grid shapes.

```sh
scripts/run_examples.sh OUT_DIR        # every scene here: simulate, verify, extra oracles
./sdf-sim examples/gyroid_interlock_pair.json OUT/gyroid_interlock_pair
uv run --with numpy python3 verify.py check examples/gyroid_interlock_pair.json OUT/gyroid_interlock_pair
```

All 56 examples passed in the December 17 run, with 531 measured checks. See the
[summary](../RESULTS.md) or the [individual checks](https://mikolalysenko.github.io/sdf-avbd/results/).
The ported scenes test physical behavior such as conservation of energy, interlocking and settling.
The creatures and tentacles use regression limits from earlier runs.
The dated development notes below describe earlier measurements and their limitations.

A `source` that names `sdf-contact` or `sdf-reimplementation-challenge` refers to earlier projects the scene was
ported from; they are not part of this repository.

Check the 21 generated examples without overwriting any files by running
`python3 -B examples/tools/check_generators.py`. The toy box starts with the weight
7 mm off center along each horizontal axis. Watch it compress the toy, slide off and
let the eyes and ears retract. The hoop heights in `tentacle_stir` use the same
calculation across Python versions so regeneration preserves the initial positions.

## Free rotation

Open [free_tops](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=free_tops&play=1) to compare three torque-free
boxes. The green box turns about its long axis, the orange box about its middle axis and the blue
box about its shortest axis. All three start slightly off-axis with the same spin speed. Watch
the orange box tumble around 1.9 seconds. The long and short axes stay close to their starting
directions while the middle axis reverses.

The example checks each rotation against an independent Euler-top integration and checks each
box's energy and momentum separately. Run the same four seconds offscreen with

```sh
./sdf-sim examples/free_tops.json OUT/free_tops
uv run --with numpy python3 verify.py check examples/free_tops.json OUT/free_tops
```

## V-threads

[Watch the cutaway](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=04_vthread_nut_and_bolt&cutaway=1&recording=1&play=1)
to follow the nut from 200 mm down to the 78 mm seat. Inspect its [recorded motion](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#nut-motion)
or [download all three trajectories](https://github.com/mikolalysenko/sdf-avbd/releases/tag/v1.1.0).

Open [opposed_threads](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=opposed_threads&play=1).
The nuts start at the same height, with no joints, motors or prescribed motion. Choose **Top-Down** to
follow their white stripes, or **Front-Side Profile** to see when they land. Use **Controls → Spin**
to show or hide the stripes. The option changes only the renderer. Use `&spin=1` or `&spin=0` on a
scene link to override `demo.show_spin` when the page opens.

[Replay the single nut](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=04_vthread_nut_and_bolt&play=1&spin=1) with the same
marks or [watch it in section](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=04_vthread_nut_and_bolt&play=1&spin=1&cutaway=1).
Open **Controls → Camera Preset → Cutaway** to see inside any scene, including the
[three nuts](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=opposed_threads&play=1&cutaway=1) and the
[16k bin](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=13_gyroid_blocks_16k&play=1&cutaway=1).
The section passes through the camera target and faces the viewer. Orbit to rotate the cut.
Hatching marks the exposed material. You can grab it through the hidden side.

[Show contacts in the cutaway](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=04_vthread_nut_and_bolt&play=1&cutaway=1&contacts=1)
to see which parts of the thread carry the load. A yellow cross marks each contact
and the cyan line shows its normal. Contacts on the far side can project over the center
of the bolt. Pause and drag the background to rotate the section.

```sh
node scripts/render_audit.js scenarios/04_vthread_nut_and_bolt.json OUT/nut --spin --cutaway --times 0,1.75,3.5
```

| From left to right | Pitch | Friction | What to watch for |
|---|---:|---:|---|
| Right-hand thread | 16 mm | 0.012 | The nut turns clockwise viewed from above and stops on the head. |
| Left-hand thread | 20 mm | 0.012 | It turns the other way and seats first. |
| High-friction control | 16 mm | 0.1 | It takes up the clearance and stays near the top. |

The [single-bolt benchmark](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=04_vthread_nut_and_bolt&play=1) uses the first
assembly. [Inspect all 13 checks](https://mikolalysenko.github.io/sdf-avbd/benchmarks/?case=opposed_threads#checks)
or check both thread directions, alignment, seating, spin, static friction and overlap together locally.

```sh
./sdf-sim examples/opposed_threads.json OUT/opposed_threads
uv run --with numpy python3 verify.py check examples/opposed_threads.json OUT/opposed_threads
```

In the December 17 measurements the [three-nut run](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#thread-frames)
passed all 13 checks. The red nut completed 7.70 clockwise turns and the yellow nut completed
6.16 counterclockwise turns, viewed from above. Their lead errors were 0.001 mm and 0.038 mm.
The high-friction nut ended at 198.79 mm. Use [**Replay**](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#nut-motion) below the three frames to
follow the marks from above at quarter speed. Move the slider with the arrow keys
to step through all 421 samples. In the downloaded motion data positive turns are
clockwise and negative turns are counterclockwise.

To reproduce the website frames and the motion data from a clean checkout, run

```sh
node scripts/render_audit.js examples/opposed_threads.json OUT/threads --size 540x330 --times 0,2.6,3.5
uv run --with numpy python3 verify.py check examples/opposed_threads.json OUT/opposed_threads > OUT/opposed_threads.verify.txt
node scripts/thread_report.mjs "$(git rev-parse --short HEAD)" examples/opposed_threads.json OUT/opposed_threads > OUT/opposed.json
```

### Position and clearance checks

Run `node --test test/gpuGuidedContact.test.js` to exercise the nut with small
initial offsets, a tilt and translations of the whole assembly up to 100 km.
[Compare five world heights](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#offsets) in the benchmark report.
Choose **Run at this height** to launch the live scene, or
[watch at 100 km](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=04_vthread_nut_and_bolt&play=1&spin=1&offset=100000).
The optional `offset` value is a vertical translation in meters. Reset keeps it.
Choosing another scene loads that scene at its original position.
[Compare 20 runs with bystanders](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#thread-neighbors)
to see both thread motions with up to 1,100 distant bodies. These bodies sit on separate
plates well clear of the bolts. As the number of active bodies changes the GPU has to distribute
the work differently. All 20 runs passed with the updated shader code.

The tests measure height and energy relative to the bolt. They check the screw
lead during descent and require the nut to stay on the seat for the final eight
frames. The CLI writes `float64` records for the distant assembly so a reader
can recover sub-millimetre motion from the trajectory.

### Reversing the torque on a V-thread

Open [reversing_thread](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=reversing_thread&play=1). The nut starts at
88 mm on a right-hand thread with 16 mm pitch. Watch the white stripe from above. The arrow in the
meter shows the direction of the applied torque about the world Z axis. The nut can still be spinning
the other way.

| Time | Applied torque | Motion |
|---|---:|---|
| 0–1 s | 0 N·m | Gravity brings the nut down to the head. |
| 1–1.5 s | −0.20 N·m | Clockwise torque holds it on the seat. |
| 1.5–2.5 s | +0.20 N·m | Counterclockwise torque backs it off the head. |
| 2.5–4.75 s | −0.20 N·m | It coasts up, reverses and tightens again. |
| 4.75–6 s | 0 N·m | The nut stays seated. |

To show the same meter in another scene, set `demo.z_torque_meter` to the body name.
It sums the active Z components of the body's explicit torque pulses. Set `demo.show_spin`
to `true` to paint a stripe on each dynamic body. Neither display changes the simulated loads.

```sh
./sdf-sim examples/reversing_thread.json OUT/reversing_thread
uv run --with numpy python3 verify.py check examples/reversing_thread.json OUT/reversing_thread
```

[Compare spin under load](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#thread-loads) across
16 starting angles, both thread directions and two offsets. The comparison measures absolute
axial spin at 120 Hz from 1–1.5 s, from 4.45 s to release, and from release through 6 s.
It also checks that each nut rises to at least 118 mm before returning to the seat.
All 64 nuts stayed below 0.05 rad/s in both loaded intervals. To repeat the comparison, point `BASE` and `NEW` at two clean checkouts
with dependencies installed and `OUT` at a scratch directory.

```sh
node scripts/thread_loads.mjs "$BASE" "$NEW" "$OUT" > "$OUT/thread-loads.json"
```

### Heavy-tip chain

[Run the live chain](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=heavy_tip_torus_chain&play=1) or inspect
[all 361 recorded frames](https://mikolalysenko.github.io/sdf-avbd/benchmarks/#chain). Select **Lowest tip**
to jump to the closest approach to the 100 mm limit. Each line segment joins the centres of
two adjacent rings in a side view. The position download includes depth.

```sh
scene=examples/heavy_tip_torus_chain.json
stem="$OUT/heavy_tip_torus_chain"
./sdf-sim "$scene" "$stem"
uv run --with numpy python3 verify.py check "$scene" "$stem" > "$stem.verify.txt"
uv run --with numpy python3 scripts/example_oracles.py "$scene" "$stem" > "$stem.oracle.txt"
node scripts/chain_report.mjs "$(git rev-parse --short HEAD)" "$scene" "$stem" > "$OUT/chain.json"
```

### Rolling and interrupted contact

In [From sliding to rolling](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=slip_to_roll&play=1), each ball
starts at 0.7 m/s. Watch the stripes to see the orange ball reverse its spin and the green
one trade excess spin for forward speed. Choose **Follow Motion** for a close-up.
The four spheres have radius 50 mm. Friction stops changing the forward speed when it
matches the rim speed. For a solid sphere, conservation of angular momentum about the
contact gives a final speed of `(5v₀ + 2rω₀) / 7`. See the [15 recorded checks](https://mikolalysenko.github.io/sdf-avbd/benchmarks/?case=slip_to_roll#checks)
for the final speeds, spins and positions, energy, overlap and velocity consistency.

| Ball | Initial spin (rad/s) | Final speed (m/s) | Final spin (rad/s) |
|---|---:|---:|---:|
| Orange | −14 | 0.3 | 6 |
| Blue | 0 | 0.5 | 10 |
| Yellow | 14 | 0.7 | 14 |
| Green | 28 | 0.9 | 18 |

The [rolling ball](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=rolling_ball&play=1) starts in pure rolling
contact and should keep its speed and spin. The pellets in the
[thin-plate scene](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=12_thin_plates_and_cards&play=1) also collide with
each other. The sliding test checks position,
speed and spin at 60, 120 and 600 Hz for both 8 and 80 balls.

```sh
./sdf-sim examples/slip_to_roll.json OUT/slip
uv run --with numpy python3 verify.py check examples/slip_to_roll.json OUT/slip
node --test --test-concurrency=1 test/gpuSliding.test.js test/gpuSupport.test.js
```

### Fixed and moving supports

In the [portable hole and wave](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=08_portable_hole_and_wave&play=1),
one ball drops to a shelf, the tripod stays on the slab and another ball rides the wave.
The wave should carry its rider
120 mm over the final two seconds.

`node --test test/gpuBoundary.test.js` also checks a rising platform, a ball lifting off
and stationary contacts in both body orders.

## Tipping off a ledge

Open [Tipping point](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=gyroid_ledges&play=1) and slow playback
to watch 32 pairs of gyroid blocks. From left to right, the upper blocks start 0, 15, 48
and 64 mm off center. In each column four pairs start touching and four overlap by 1 mm.
The left two columns stay balanced. The 16 overhanging blocks on the right tip off their
bases and turn from gold to blue as they land.

The colors track the height of each block's origin. The optional `demo.height_colors`
setting gives the blue and gold heights in meters. The camera starts at the azimuth and
elevation in `demo.overview_degrees`. Both settings affect only the renderer.

```sh
./sdf-sim examples/gyroid_ledges.json OUT/ledges
uv run --with numpy python3 verify.py check examples/gyroid_ledges.json OUT/ledges
```

## Creature pen

[Run the seven creatures](https://mikolalysenko.github.io/sdf-avbd/demo/?scene=loco_pen&play=1)
and lift the six-legged walker by its back. In v1.1.0 the hexapod starts 80 mm farther from the center.
This gives it room to land when the hopper and sidewinder pass through its starting area.
The 12-second run passed all 11 checks with the original limits. Each creature reached 20 mm/s
and stayed in the pen. Peak sampled overlap was 0.073 mm against a 3 mm limit.

## Bodies with shape coordinates (added 2026-12-02)

These scenes use generalized coordinates that move parts of the SDF instead of deforming material. A coordinate
with an empty `linear` mode (`"terms": []`) carries no mass; a `transform.coord_offset` slides a CSG feature along
it; a `coord_coupling` joint ties it to another coordinate, one-sided if `"unilateral": true`. Contact on the
feature pushes back on the coordinate, so squeezing a body can make it reach out and move something else.

| Scene | What happens |
|---|---|
| `squeeze_toy` | Two jaws pinch a rubber toy. One-sided couplings push its eyes and ears out on stalks as it squashes: the eyes knock marbles off pedestals, the ears swing hinged bells. When the jaws open, springs pull them back in. |
| `sprung_lander` | A hull on four separately sprung legs lands on pads of unequal height and stays level, each leg at its own length. A rigid twin with the same outline tips over. |
| `puffer_press` | A press squashes a ball and 16 spikes slide out of it and topple a ring of pegs. |
| `toy_box` | Sandbox for the demo's grab tool: the three toys above plus loose balls, bricks and a ring on a table. Here the squeeze toy pops when squashed from above or pinched from the sides. |

All four pass their checks in 3 of 3 runs on an Apple M6 (worst overlap in any run: 0.46 mm, in `toy_box`).
Regenerate them with `python3 examples/tools/make_parametric_toys.py examples`; the helpers in that file
(`stalk_feature`, `squeeze_toy_body`, `lander_body`, `puffer_body`) are meant to be reused.

When writing such a body:

- A coordinate without mass needs a spring or a damper, otherwise nothing holds it between contacts.
- Keep each coordinate in [0, 1] and put the travel in the `coord_offset` vector.
- A coupling must not ask a feature to go past its own stop. Put the stop of the driving coordinate inside the
  range where the coupling stays below the stop of the driven one (see the comment in `squeeze_toy_body`).
- A feature driven fast by a coupling is first seen by the collision search at its start-of-step position, so its
  first hit on another body can overlap for one step.
- The solver changes for these bodies (stops and one-sided couplings solved together with contact, contact points
  that follow a sliding feature) are compiled in only for scenes where a dynamic body's shape depends on one of
  its own free coordinates or a free coordinate has no mass. Every other scene gets the same shaders as before.
- In scenes with more than 256 dynamic bodies the engine does not move a carried contact point sideways for any
  pair, so a sliding rounded feature (a lander foot) can still sink there by lag^2 / 2r. None of these scenes is
  that large.
- Not tried: touch input in the demo (the browser check uses mouse events), and more than four coordinates
  per body (the format's limit).

## Bodies that move themselves (added 2026-12-07)

Walkers, crawlers and hoppers: each creature is **one** dynamic body whose signed distance field is deformed by up to
four material modes (`modes` of type `linear`), and every mode's coordinate is `driven` by a sine program. Nothing
pushes a creature's pose. It moves because the material that touches the ground moves backward and friction holds
that material, so the body goes the other way. The engine has no gait code; these scenes use only what the scene
format already had.

| Scene | What happens | Measured |
|---|---|---|
| `loco_wave_bars` | The mechanism alone, with an oracle. A flat bar carries the wave `u_x = a cos(kx - wt)`, `u_z = b sin(kx - wt)`; it rests on the wave's troughs, where the material moves backward at `a w`. One bar travels forward, one with the wave reversed travels backward, one without friction stays put. | 50.0 mm/s forward and 49.8 mm/s backward (`a w` = 50.3); 11 mm of drift in 5 s without friction |
| `loco_walkers` | Four lanes: a hexapod on alternating tripods, a quadruped at a trot, the same quadruped running (twice the cadence), and one that bounds (front pair, then hind pair). | hexapod 72 mm/s, trotter 66 to 71, runner 174 to 177, bounder 76 to 89 with its centre rising 10 to 15 mm (six starts) |
| `loco_crawlers` | A worm and a caterpillar on travelling waves, a millipede whose 24 leg pairs stroke in a wave, and a snake that sidewinds (its wave strides sideways) in a circle, because the stride tapers from head to tail. | worm 54 mm/s, caterpillar 35, millipede 36; the snake laps a circle of 0.22 m radius every 20 s, at 69 mm/s (111 mm/s when it goes straight) |
| `loco_millipede` | Close-up: the millipede walks over a strip of low round bumps. | 30 mm/s over the bumps, tilt below 2 degrees |
| `loco_caterpillar` | Close-up: one caterpillar with a long slow hump, one with short quick ripples. | 40 and 65 mm/s |
| `loco_hoppers` | Blobs that squash, stretch and lean; the lean leads the stretch by a quarter cycle, so each hop goes forward. Each has a lane of its own. | 113 to 130 mm/s, the centre rising 20 to 24 mm at each hop; headings wander between the dividers (twelve starts) |
| `loco_circle` | Steering: one more pattern lengthens the stride on one side, so a hexapod walks round a post and a trotter round a ball. | one lap in 17 s (hexapod) and 23 s (trotter); both still lapping after 60 s |
| `loco_pen` | Every creature in one round pen with loose toys: the scene to play in. | all seven keep moving for the 12 s; 1.05 ms per step |
| `loco_course` | Rough ground and obstacles: a hexapod and a caterpillar cross a patch of low domes (5 mm high, 50 mm across), a trotter and a worm go over a smooth hill (25 mm high), a millipede walks through loose pebbles. | hexapod 70 mm/s over the domes, caterpillar 39 to 41; trotter 63 to 65 and worm 48 over the hill; millipede 36 through the pebbles, as fast as on bare floor (six repeats) |
| `loco_crowd` | 71 creatures in one pen: 45 hexapods circling on three rings, 23 crawlers fanning out to the fence, three hoppers in a corral. | 1.9 ms per step. In a 3 minute run, sampled twice a second, every hexapod stayed within 40 mm of its ring and no hopper tilted by more than 11 degrees; the crawlers meet along the fence, and one worm lay on its side from 171 s on |

Checked on 2026-12-07: every scene carries its own checks (distance travelled or angle turned, staying upright,
overlap, deformation staying invertible) and all ten pass them through `./sdf-sim` and `verify.py check`, at a
median step of 0.39 to 1.25 ms with sleeping off and 1.9 ms for the 71 creatures of `loco_crowd` (the step timer's
grain is 0.066 ms). Each was also run from ten copies with every body's start moved by up to a micrometre, and every
copy passes every check of the scene's present layout (of `loco_wave_bars`, `loco_crawlers`, `loco_caterpillar`,
`loco_circle` and `loco_pen` the first five copies were run twice, the first time without the overlap check for
`loco_crawlers` and `loco_pen`). Larger changes of the starts were not tried. Three layouts did not survive such
copies and were changed, not their limits: hoppers sharing a pen, the worm in the pebbles and a trotter's lane
beside the hill (see "What we learned the hard way"). The hoppers show how little five copies prove: the same five
copies of their first layout passed once and, run again, had a hopper knocked onto its side in two. Deepest overlap
is 1.17 mm (`loco_crowd` at its end, where the limit is 3 mm; 0.77 mm in the other scenes); the smallest `det F` is
0.66 (`loco_circle`).

Regenerate them with `python3 examples/tools/make_locomotion.py examples`; the builders in that file
(`foot_gait`, `wave_modes`, `segmented_shape`, `hexapod_body`, `quadruped_body`, `worm_body`, `caterpillar_body`,
`millipede_body`, `sidewinder_body`, `hopper_body`, and for the ground `fenced_floor`, `ring_fence`, `rough_patch`,
`hill`) are meant to be reused.

In the live demo press on a creature and drag: it can be picked up (its legs keep going in the air), put down
somewhere else, dragged along the floor through the toys and the other creatures, or pressed onto the floor. A drag
up the picture lifts, a level drag slides. The handle holds one point and the body hangs from it, so pick a
creature up by the top of its back if it is to hang level. `scripts/demo_loco_check.mjs` does these in headless
Chrome on `loco_pen`: it holds the trotter by the tip of its tail, lifts the hexapod and puts it back down, drags
the millipede across the pen and presses the worm down. The ground reaches 1.2 m beyond each fence, so a creature that is tossed over it lands
and can be fetched back.

The demo's control panel covers the left of the picture and its camera looks from the -y side, so whatever starts at
the -x, -y corner of a pen starts underneath the panel. In `loco_walkers`, `loco_millipede` and `loco_course` the
creatures therefore start at +x and head for -x (`about_face` in the generator turns a finished scene by half a
turn), with the slow ones in the near lanes, and stay in view for the scene's duration. `loco_hoppers` is not turned:
its hoppers cross their pen in 8 s and would end underneath the panel; as it is, the hopper of the near lane starts
there and is in full view after two seconds. In `loco_crowd` the crawlers on the left of the pen start underneath it. Drag
empty space to turn the view.

How a gait is written:

- **Feet in groups** (`foot_gait`): one pattern per direction that is +1 around the feet of one group and -1 around
  the other (a smooth bump per foot). Driving the fore-aft pattern with `-a sin(wt)` and the up-down pattern with
  `-b cos(wt)` makes each foot go round an ellipse, backward while it is down. Two groups in antiphase need two
  coordinates; a third pattern with unequal weights left and right steers.
- **Travelling wave** (`wave_modes`): `cos(kx - wt) = cos(kx) cos(wt) + sin(kx) sin(wt)`, so two patterns per
  direction and four coordinates give a wave of strides and a wave of lifts in quadrature. The body travels the way
  the wave travels, at about `a w`. With the stride sideways it is a sidewinder.
- **Hop** (`hopper_body`): a volume-preserving stretch (`exp_diag`) at the hop frequency plus a shear that leans the
  body; the lean has to lead the stretch by a quarter cycle (in phase it hops backward, the other way round it falls
  over).

What we learned the hard way:

- Mode patterns must stay bounded and mild: magnitude at most 1 on the body, and amplitude times pattern gradient
  below about 0.25 (the contact search assumes the deformed field's slope stays within 35 % of the rest field's).
- A window on a wave (legs move, trunk does not; one end strides further than the other) is written as a product of
  plane waves, which is again a sum of plane waves. A far-away bump sphere as a window made the verifier's map
  inverse fail.
- Feet stay loaded only while `b w^2` is well below g. The runner's trot at 5 Hz keeps its heading with a 5 mm lift
  (0.5 g) and wanders by 30 degrees with 8 mm.
- A long round body rolls over; give it a flat belly (`wide` in `segmented_shape`).
- A field made of repeated cells must be continuous at the first and last cell (reflect the neighbour index there).
- Only the hexapod keeps a line. Steered by `s` it walks a circle of radius 0.100 m / `s` at 72 mm/s (measured at
  `s` = 0.2, 0.1 and 0.06: 0.498, 1.004 and 1.663 m) and stays on it; that is what the rings of `loco_crowd` are
  made of. The trotter's radius follows no such rule (0.34, 0.73 and 1.13 m at `s` = 0.3, 0.15 and 0.08), and
  steered to a ring of 0.85 m it was 0.67 to 1.13 m from the centre after 30 s.
- Creatures that meet fall over, and nothing gets them up again. A crowd with every kind on every ring had a third
  of its 63 creatures on their sides after a minute; a ring of 14 trotters lost 9. So `loco_crowd` is laid out so
  that nobody meets anybody during its 12 s, and the walkers and hoppers never: hexapods on rings at one cadence per
  ring, crawlers leaving along tangents with the faster kinds in front, hoppers behind a fence.
- Hoppers that share a pen meet, because their headings wander, and a hopper that is run into can end on its side:
  in one open pen that happened in two of five starts within 8 s, and in the crowd's shared corral one leaned over by
  30 degrees in one start of six. So each hopper has a lane of its own in `loco_hoppers` and a third of the corral
  in `loco_crowd`; over twelve starts of `loco_hoppers` none then tilted by more than 11 degrees.
- Obstacles have to suit the creature. A worm sent through loose pebbles rode up on them: over eight runs it tilted
  by 4 to 29 degrees and left its line by up to 0.19 m, differently each time; the millipede walks through the same
  pebbles without noticing. A trotter going over a hill leaves its line by up to 0.2 m to either side, so the
  course gives it 0.4 m of room: with lanes 0.26 m apart it walked into the worm and fell in one of six starts.

The walking and crawling demos of sdf-contact, and what stands for each here:

| sdf-contact demo | Here |
|---|---|
| Crawlers: worm, inchworm, snake | `loco_crawlers`: worm, caterpillar, millipede and a sidewinding snake. No inchworm (see below). |
| Crawlers: obstacle course | `loco_course` (caterpillar over domes, worm over a hill, millipede through pebbles) and `loco_millipede` (bars). |
| Many crawlers (40, 100) | `loco_crowd`: 23 crawlers among 71 creatures. |
| Walkers: hexapods and quadrupeds | `loco_walkers`: hexapod, trotter, runner, bounder. |
| Walkers: rough ground and obstacles | `loco_course` (hexapod over domes, trotter over a hill). |
| Many walkers (30, 80) | `loco_crowd`: 45 hexapods. No quadrupeds in it: a trotter steered to a ring wanders a quarter of a metre off it within 30 s, and one that is run into falls over. |
| Steer a walker over a hill you move | Not rebuilt. `loco_circle` steers by a fixed amount; the scene format drives a coordinate by a program of time only, and the demo has no control that could change it while it runs. |
| Creature walk and spasm: buttons and keys | Not rebuilt, for the same reason. |
| Travelling waves (200, 600 bodies) | `loco_wave_bars` shows the mechanism on three bars, with an oracle; no crowd of them. |

Differences in how they work:

- that snake used direction-dependent friction and the inchworm switched its friction on and off; here friction is
  one coefficient per body, so the snake lifts what it moves forward (a sidewinder) and there is no inchworm;
- those walkers had a per-point force cap and exact foot poles in the solver; here feet are bumps on the field and
  go through the same contact as everything else;
- those scenes could not be dragged.

Limits:

- The demo runs on past a scene's `duration`. In 60 s runs every body stays finite and inside its fence in all
  ten scenes; the snake of `loco_crawlers` and the two walkers of `loco_circle` keep lapping. In the lane scenes
  the creatures reach the far fence after 10 to 20 s and push against it or turn along it; the caterpillar and
  the trotter can fall over there. In `loco_pen` after a minute the hexapod, the worm and the millipede are still
  on the move, the hopper stands at the fence, and the trotter, the caterpillar and the snake lie on their sides.
  In `loco_course` all five stand upright at the far fence after a minute. In `loco_crowd` the crawlers reach the
  fence after 14 to 25 s and then travel along it, where they meet: after 3 minutes one worm of the 23 lay on its
  side, a millipede had leaned over by 30 degrees, and the others were moving at 33 to 54 mm/s. The hexapods keep
  circling.
  Nothing rights a creature that lies on its side: pick it up by its back and put it down, or press Reset.
- Dragged sideways by its back, a millipede rolls onto its side. A hexapod picked up by the near side of its trunk
  hangs tilted by 65 degrees and, put down like that, stayed propped on its legs at 47 degrees in 7 of 10 tries;
  let go from 0.3 m it stayed on its side in 2 of 10. The handle does not hold a body's orientation.
- Put down by lowering the pointer and letting go, a creature often ends on its side: in one run each of
  `loco_crowd`, `loco_course` and `loco_hoppers`, 3 of the 12 creatures that were picked up, held and put down did
  (a hexapod propped at 49 degrees, a caterpillar and a hopper on their sides).
- Touch input was not tried.
- A sidewinder that runs straight into a fence rolls up it and over; that is why the snakes here circle.
- The caterpillar climbs onto a ball instead of pushing it, and falls off.
- The bounding gait's speed depends on where it starts (70 to 120 mm/s), and hoppers' headings wander.
- `verify.py check` takes about 25 minutes on `loco_pen`, 10 on `loco_crawlers` and 11 on `loco_crowd`: the overlap
  check samples the expression shapes on every checked frame, det F costs 0.12 s per body and frame, and a check of
  a deformed body's centre-of-mass speed integrates over the body on every frame. With one speed check per creature
  `loco_crowd` took more than an hour, so its checks read poses only and sample det F every 7th frame.

## Crab, octopus and fields of tentacles (added 2026-12-09)

Two more creatures of the kind above, and bodies that are whole fields of tentacles. The engine was not changed
for any of it. A creature is one dynamic body with driven material modes, as before. A bed of tentacles is one
**static** body with driven material modes: the signed distance field of a single tentacle, repeated on a grid by
rounding the coordinates. A sea anemone is one static body whose shape expression depends on **time**.

| Scene | What happens | Measured |
|---|---|---|
| `loco_octopus` | Three octopuses. Every arm lies on the ground and carries its own travelling wave, running along the arm; where the wave touches down the arm's material moves backward, as under the worm. One octopus crawls the way it looks on short quick waves, one on long slow ones, and one whose arms all stride sideways turns on the spot. The mantle swells and sinks slowly. | 50 mm/s and 54 mm/s; the third turns 19 degrees a second while its centre stays within 7 mm; tilt below 1 degree; 1.31 ms per step |
| `loco_crabs` | Three crabs walk sideways on eight legs, four down at a time, raising their claws in turn; the two that walk straight also snap them. One circles a post, facing it all the way round. | 78 mm/s, 110 mm/s at the quicker cadence, and one lap in 20 s; tilt below 1 degree; 0.85 ms per step |
| `loco_tidepool` | The scene to play in. An octopus circles a sea anemone that closes over a pearl every 4 s; two crabs circle them both the other way, each pushing a light ball ahead of it; pebbles, shells and a block lie about. | in 14 s the octopus goes 85 to 87 degrees round the anemone and each crab 85 to 89 degrees the other way, pushing its ball 0.94 to 0.96 m; after 60 s all three are still on their circles and the pearl is on the anemone; 1.1 to 1.3 ms per step |
| `tentacle_conveyor` | A carpet of 275 short tentacles, one body. Each tip goes round a circle of 5 mm radius, a quarter of a cycle after the row before it, so the tips that are up are the ones moving forward: a plate, a ring and a block are passed along. A ball is not: it rolls back and forth. | plate 36 to 60 mm/s, ring 41 to 53, block 28 to 51 (the tips move at up to 78 mm/s); 0.39 ms per step |
| `tentacle_anemones` | Three anemones with 12, 10 and 8 tentacles curl shut over the ball on their disc and open again, every 5, 4 and 3 s. Two more balls rest between open tentacles and are lifted and let down again; drag a ball over an open anemone and let go. | every seated ball is still on its anemone after 12 s; 0.39 ms per step |
| `tentacle_tangle` | Sixteen loose tentacles, each a dynamic body with a sidewinding wave, dropped in four layers into a bowl: deforming bodies squirming over each other. | all stay in the bowl; 1.77 ms per step |
| `tentacle_stir` | Nine tall tentacles, one body, whirl in a dish of 110 marbles: each tip goes round a circle, each column an eighth of a cycle after the last. The dish lets the marbles roll back to be batted again, and four hoops that lie round four of the tentacles are swung round. | each hoop turns 1.4 to 2 turns in 11 s; 1.9 ms per step |

Checked on 2026-12-09, before and after a solver change for elastic load paths: each scene passes every one of its own checks under `verify.py check` from its own start, and every
check on poses from sixteen more starts in which each body is moved by up to 1 µm, eight on each side of that
change (the limits were put at about two thirds of the worst of the first eight). The overlap check is slow, so it
was run on the scene as it is and on four of the moved copies of each: at most 2.0 mm in `loco_octopus`, 1.2 mm in
the tide pool, 1.1 mm in the tangle, 0.7 mm on the conveyor, 0.6 mm at the crabs (whose limit is 1.5 mm), 0.3 mm at
the anemones and 0.17 mm in the stir scene; the limit elsewhere is 3 mm. Those checks look at every 6th to 60th
output frame. Looking at every frame of the scene as it is, the deepest overlap is 2.9 mm under the octopus that
turns on the spot and 2.7 mm under the tide pool's octopus (both against the ground, for a frame or two at a
time), 1.1 mm in the tangle, 0.9 mm under a crab, 0.6 mm on the conveyor and 0.3 mm at the anemones and in the stir scene
(that one measured before its box was widened, see below). `npm test` passes, 47 of 47.

Checked again on 2026-12-13, on the engine as it is in this repository. Each scene passes
every one of its own checks from its own start, and every check on poses from eight new starts (each body moved
by up to 1 µm) passes, 336 of 336. The overlap check, on the scene as it is and on two of the moved copies of
each, reads at most 2.3 mm in `loco_octopus`, 1.5 mm in the tangle, 1.2 mm in the tide pool, 0.8 mm on the
conveyor, 0.4 mm at the crabs, 0.3 mm at the anemones and 0.3 mm in the stir scene. Looking at every frame, the
deepest overlap is 2.7 mm under the octopus that turns on the spot and 2.9 mm under the tide pool's octopus,
each over 2.5 mm in 3 frames of the run. `npm test` passes, 146 of 146.

Regenerate the two creature scenes with `python3 examples/tools/make_locomotion.py examples` (builders
`octopus_body`, `octopus_shape`, `arm_wave_modes`, `puff_mode`, `crab_body`, `crab_shape`, and `foot_gait` with its
new `stride` and `turn`) and the other five with `python3 examples/tools/make_tentacles.py examples` (builders
`bed_shape`, `sway_modes`, `bed_body`, `anemone_shape`, `tentacle_body`, `dish`).

`scripts/demo_tentacle_check.mjs` loads all seven in headless Chrome, runs each for three simulated seconds and
checks for errors and that every body stays finite; in the tide pool it then picks the octopus up by its mantle,
holds it in the air, puts it down and checks that it sits upright and crawls on, and carries the pearl off the open
anemone. The tentacles nudge the pearl up to 20 mm off the anemone's axis, to a place that differs from start to
start and where a tentacle may hide its centre from the camera, so the script presses where the demo's own picker
says the pearl shows. On 2026-12-09 seven runs in a row passed all 37 checks, and one more run passed all 37 on 2026-12-13. (Before the press was aimed that way,
two runs of three failed to pick the pearl up: the pointer was on the tentacle in front of it.)

How they are written:

- **One wave, two coordinates.** A wave's stride and its lift are a quarter cycle apart, so the two patterns
  `cos(th) [e cos(phi) + z (b/a) sin(phi)]` and `sin(th) [e sin(phi) - z (b/a) cos(phi)]` (`phi` the phase along the
  arm, `th = wt`, `e` the stride direction) carry both. `wave_modes` above spends four coordinates on the same wave.
- **Eight arms on those two coordinates** (`arm_wave_modes`). Each arm has its own plane wave along its own axis,
  cut out by a smooth bump around the arm, and all eight are terms of the same two patterns. Neighbouring arms are
  three eighths of a cycle apart, so some arms are always down.
- **Which way an octopus goes is a choice of stride directions.** The arms do not fight each other when their
  strides are the velocities of one rigid motion of the body: the same vector for every arm is a crawl in that
  direction, at any angle to the way it looks and without turning (51 to 54 mm/s forward, backward, to either side
  and diagonally);
  the arm's own sideways direction for every arm is a turn on the spot; a mix of the two is a circle. Its radius is
  0.1495 m divided by the mixing factor (0.374, 0.325 and 0.290 m at 0.40, 0.46 and 0.517, the path within 1.3 mm
  of a circle over 28 s); 0.155 m, the radius at which the arms' windows sit, would be the plain estimate.
- **The octopus's shape** is one arm on the bisector of a 45 degree wedge, seen through three mirrors (`|x|`, `|y|`,
  and swapping the larger and the smaller of the two), plus a head, a mantle and eyes.
- **The crab** uses `foot_gait` with the stride turned sideways. To turn, one more pattern makes every foot stroke
  around the body's centre (`turn`): the circle's radius is about 0.147 m divided by that factor. Lengthening the
  strides on one side, which is how the hexapod above steers, turned the crab a twelfth as much as it should have:
  its feet are further apart sideways than fore and aft and hold each other back. The claws rise and fall on a
  third coordinate and snap on a fourth, so a crab that turns has no coordinate left to snap with.
- **A bed of tentacles that sways in a wave** (`sway_modes`). The pattern has to vanish at the roots, grow toward
  the tips and travel across the bed: a profile along the tentacle times a wave across the bed. A product of two
  sines is a sum of two plane waves, `sin(qz) cos(kx) = [sin(kx + qz) - sin(kx - qz)] / 2`, which the format has,
  so the whole bed needs two coordinates. With the second direction upward the tips go round upright ellipses and
  carry what lies on them; with it sideways they whirl. Driven modes work on a static body as they are (a static
  slab carrying the wave of `loco_wave_bars` moved a plate at 48.5 mm/s, the wave's `a w` being 50.3).
- **The anemone's curl is in the shape, not in a mode** (`anemone_shape`). Each tentacle is an arc of a circle
  whose curvature is a function of the shape variable `t`, from nearly straight to more than half a turn. The
  distance to an arc is exact at any curvature (the angle about the arc's centre, clamped to the arc), so the curl
  can be as large as wanted, where a material mode has to stay mild. The tentacles of one anemone are one tentacle
  seen in n sectors, and five arcs of the same curvature, each shorter and thicker than the last, blend into one
  that tapers. The engine takes the surface's speed from the expression's time derivative, as it does for the
  parametric toys.

What we learned the hard way:

- **Cargo shorter than the wave is not carried.** On a carpet whose wave was eight rows long the plate (five rows
  long) rode up and down like a boat and moved at 2.8 mm/s. The wave has to be shorter than the cargo, which then
  rests only on the rows that are up; with four rows to a wave the same plate moves at 36 to 60 mm/s. The cargo
  also turns and meets the rails and the other cargo, which is why its speed varies from start to start.
- A carpet with a longer wave under larger cargo left 8.6 mm of overlap between the cargo and the tips; the carpet
  as it is leaves 0.35 mm.
- **A crab climbs what it cannot push.** With a pebble of density 400 in the way of each of the tide pool's crabs,
  both ended up standing on their pebbles, tilted by 12 and 25 degrees. A ball of 25 mm radius and density 200 is
  pushed along for a metre instead, so the pool has light balls in the crabs' way and the pebbles elsewhere.
- **Nothing steers a creature back onto its circle.** The tide pool's first layout had pebbles and a shell where
  the octopus's arms sweep. Eight starts passed its 16 s checks; then the unperturbed start failed them, and in a
  60 s run the shell turned the octopus inward after 18 s, into the anemone's stalk, from where it walked off into
  a crab's lane and left the crab on its back on top of the fence. The pool is now laid out with nothing in
  anybody's path but the crabs' own balls: the octopus's arms sweep 0.105 to 0.535 m from the anemone's axis, the crabs' claws and
  backs 0.595 to 0.77 m, and the loose things lie at 0.88 m, to be dragged in. A 60 s run is the test that showed
  it; 16 s did not.
- A crab whose gait starts a quarter cycle later has one group of feet down at the start, 5 mm below where the
  others stand: it began 4 mm inside the floor until `crab_body` raised its start by that much.
- A hoop laid level on the dish started 7 mm inside it under its outer edge.
- **The picture before the first step is clipped to the rest shape's box.** The engine's first box for a body is
  the declared one and takes no account of where the driven coordinates start (`_initInitialAabbs`); from the
  first step on the box follows the deformation. The stirring tentacles start leaning 60 mm out of theirs, and
  four of the nine were drawn as sliced spikes until Play was pressed. `bed_shape(..., sway=A)` declares a box
  wide enough; the scene was checked again with it (eight more starts). Only the picture was wrong: every
  step begins with the predictor, which rewrites each body's box before the broad phase reads it. The other scenes start within a few millimetres of their boxes.
- Loose tentacles laid side by side with their headings spread by 0.3 rad started with their ends 12.7 mm inside
  each other; the heap of `tentacle_tangle` spreads them by 0.1 rad.
- On a flat floor whatever a stirring tentacle can reach is pushed aside once and then lies still. The floor of
  `tentacle_stir` rises toward its rim (`dish`), so the marbles keep coming back.

Limits:

- A coordinate follows one sine of time. All eight arms of an octopus therefore do the same thing a fixed part of a
  cycle apart; a single arm cannot reach, curl round something or hold it, and no gait can change while the scene
  runs. That needs more than a sine per coordinate (a change of the scene format), or a shape that depends on time,
  which is how the anemones curl.
- Without friction an octopus should stay where it is. It creeps at 4.7 mm/s, a tenth of its crawl, and a bar with
  the same kind of windowed wave at 2.1 mm/s; the bars of `loco_wave_bars`, whose wave covers the whole body, do
  not. Not looked into.
- Under an octopus whose arms stride sideways the overlap with the floor reaches 2.9 mm for a frame at a time
  (11 of 721 frames are over 2 mm), three times what the crabs leave (0.9 mm). The limit the scenes check is 3 mm,
  on every 12th frame, where the worst seen is 2.0 mm: the margin is thin.
- An octopus or a crab that is run into by another does not right itself, like every creature here.
- The demo runs on past a scene's `duration`. In 60 s runs every body stays finite. The tide pool's octopus stays
  0.31 to 0.33 m from the anemone and its crabs 0.70 to 0.75 m (six runs: three starts before one crab's start
  was raised by 5 mm, the scene as it is twice, and once more on 2026-12-13); longer than a minute was not tried, and nothing brings back a creature that is dragged off its circle. The octopuses of `loco_octopus` reach
  the far fence and stand there upright, the one that turns stays within 4 mm of its spot; the two crabs that
  walk straight reach the fence and push along it at 16 mm/s, upright, and the third keeps lapping its post. The
  conveyor's cargo ends against the end stop. Every ball of `tentacle_anemones` is where it was. The sixteen
  tentacles are all in their bowl and still squirming (1 to 10 mm/s). The hoops of `tentacle_stir` are still
  round their tentacles and the marbles still stirred (6 to 8 mm/s on average over the last 10 s, three runs).
- `min_detF` is not checked in `tentacle_tangle` (its wave is a shear, det F is exactly 1) nor in the scenes whose
  only deforming body is static (the verifier's det F check finds nothing to measure there).
- The demo's camera frames a scene's moving bodies and its control panel covers the left of the picture, so the left
  edge of the round scenes is underneath it. The tide pool is laid out so that neither crab goes there during the
  16 s; afterwards they do.
