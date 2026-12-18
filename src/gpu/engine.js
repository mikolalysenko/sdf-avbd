// GpuSdfEngine: the GPU-resident SDF contact + AVBD step, shared by ./sdf-sim (Node + Dawn) and the browser demo.
// Every step runs on the GPU. The CPU uploads per-step uniforms, reads poses only at output frames and polls a
// 96-byte counter block every ~12 steps to grow capacities.

import { matTVec, matVec, needsSplitOrigin, quatToMat } from '../core/math.js';
import { packBodyStatics } from './body_static.js';
import { RIGID_STRIDE, rigidNormal, rigidPoint } from './rigid_row.js';
import { dispatch2DDims, laneWidth } from './device.js';
import { packDeformArchetypes, singleLinearMode } from './wgsl_deform.js';
import { buildPredictorWgsl } from './wgsl_predictor.js';
import {
  buildBroadphaseWgsl, COUNTER_BROAD_PAIRS, COUNTER_POLISH_PAIRS, COUNTER_BNB_PAIRS, COUNTER_CONTACTS, COUNTER_OVERFLOW,
  COUNTER_GIANT_BODIES, COUNTER_BNB_SEEDS, COUNTER_SWEPT_PAIRS, COUNTER_BNB_ACT, INDIRECT_BNB_SEEDS_SLOT,
  INDIRECT_BNB_EMIT_SLOT, INDIRECT_SWEPT_SLOT, INDIRECT_MANIFOLD_SLOT, MAX_SWEPT_QUEUE, MAX_GIANTS_INITIAL, PAIR_WS_HEADER_U32,
  FAULT_STEP, FAULT_COUNTERS, OV_PAIRS, OV_CONTACTS, OV_SWEPT, OV_BNB_ACT, OV_BNB_SEEDS, OV_GIANTS,
} from './wgsl_broadphase.js';
import {
  buildNarrowphasePass12Wgsl, buildNarrowphaseSweptWgsl, buildNarrowphaseBnbSearchWgsl, buildNarrowphaseBnbPolishWgsl,
  buildNarrowphaseBnbEmitWgsl,
} from './wgsl_narrowphase.js';
import { buildReplayWgsl } from './wgsl_replay.js';
import { adjacencyBase, buildColoringWgsl } from './wgsl_coloring.js';
import { buildAvbdWgsl, buildWritebackCacheWgsl } from './wgsl_avbd.js';
import { buildIslandWgsl, buildIslandEnergyWgsl, islandWordsPerBody } from './wgsl_island.js';
import { buildArticulatedTrees, buildJointsTreeWgsl, buildTreeSolveWgsl, JTYPE_MAP, TREE_NODE_SCRATCH_U32, treeStorage } from './wgsl_joints_tree.js';
import { AXIS_WORDS, axisBlocksWgsl } from './wgsl_axis_tree.js';
import { GRID_BINDING } from '../core/shapes.js';

const WG_BODY = 64;
const COUNTER_BYTES = 4 * PAIR_WS_HEADER_U32;
const BIND = {
  U: { type: 'uniform', hasDynamicOffset: true },
  r: { type: 'read-only-storage' },
  s: { type: 'storage' },
};
const take = (a, n) => Array.from({ length: n }, (_, i) => a[i]);
const positionResidual = (p) => [0, 1, 2].map(k => p[k] - Math.fround(p[k]));

// Most dynamic bodies the single-workgroup solve takes. With subgroup lanes the per-colour dispatches, several
// invocations per body, win above ~128 bodies (chainmail 575: 4.2 -> 2.8 ms, 2304: 9.2 -> 2.9 ms GPU; level at 64);
// at one lane per body the fused loop still wins at 575 bodies (4.75 vs 5.0 ms) and loses at 2304 (9.1 vs 5.1 ms).
const FUSE_MAX_DYNAMIC = 128;
const FUSE_MAX_DYNAMIC_ONE_LANE = 1024;
// An indirect dispatch costs ~9 us of CPU and ~5 us of GPU in Dawn (it validates the arguments with a dispatch of its
// own); a direct one ~1.3 us, plus ~1.8 us per 1000 workgroups that find nothing to do. Kernels whose items are bounded
// by a capacity of at most DIRECT_MAX_ITEMS dispatch directly for the whole capacity (the kernels check the live count);
// the B&B search, one workgroup per pair, loops over the queue from BNB_DIRECT_GRID workgroups.
const DIRECT_MAX_ITEMS = 65536;
const BNB_DIRECT_GRID = 256;
const BNB_WIDE_MAX_PAIRS = 64; // queued B&B pairs up to which the 256-lane search runs
// Bound the idle work on small colour buckets. Large buckets stride
// over this grid. Small buckets can spend more lanes on each body.
const ML_GRID = 96;
// Low eight bits of the pass uniform are the colour. Keep the high
// bits constant in each hot rigid sweep, so the compiler can omit
// unused geometry, projection and dual-update paths. The overflow
// kernel and the workgroup-memory fallback read the same bits at run time.
const ML_PHASES = {
  200: { entry: 'primal_full', flags: 16384 },
  232: { entry: 'primal_refine', flags: 32768 | 8192 | 4096 },
  168: { entry: 'primal_refine_final', flags: 8192 | 4096 },
  264: { entry: 'primal_project', flags: 32768 | 8192 | 2048 },
  136: { entry: 'primal_project_final', flags: 8192 | 2048 },
};

function hasFineDetail(b) {
  const [x, y, z] = b.bboxHalf;
  return b.minFeature < Math.min(x, y, z);
}

function hasFreeStretch(b) {
  if (b.deformArchId < 0 || b.m !== 1 || b.drivenMask || b.freeParamMask || b.coordSprings[0].d) return false;
  const mode = b.map.modes[0];
  return mode.type === 'exp_diag' && mode.g.some(x => x !== 0);
}

// Gravity alone can move a small feature clear of its old contact
// patch between two searches. Above 5% of a feature, resolve the
// gravity kick within a stencil radius (about 0.8% of a feature)
// so contacts on adjacent ridges can unload independently. Rotation
// and incoming speeds have separate bounds in integrationTicks.
// Below 2% the gravity kick fits inside the normal clearance band.
// Return zero there. The integrator still takes at least one step.
function gravityTicks(scn) {
  if (!scn.rigidBatch) return 0;
  let size = Infinity;
  for (const b of scn.dynamicInScenarioOrder) {
    if (hasFineDetail(b)) size = Math.min(size, b.minFeature);
  }
  const g = Math.hypot(...scn.gravity);
  const fall = g * scn.dt * scn.dt / Math.max(size, 1e-15);
  if (fall < 0.02) return 0;
  if (fall <= 0.05) return 1;
  return Math.min(16, Math.ceil(12 * Math.sqrt(fall)));
}

// Choose the integration resolution once from the initial conditions.
// The swept search handles individual fast crossings. When much of a
// rigid batch moves together, secondary collisions can reverse several
// paths after the search. Limit RMS travel to 1.25 bounding diameters.
// A surface with detail finer than half the narrowest extent can also
// cross a second wall inside that envelope. Include its rotational
// sweep and resolve the motion in units of feature thickness instead.
function integrationTicks(scn) {
  if (!scn.rigidBatch) {
    if (scn.numBodies < 2 || !scn.deformArchetypes.length) return 1;
    // A closing point of an undamped mode can rebound and start
    // rolling within a long step. Resolve its incoming motion within
    // half the narrowest extent. A stretch can move opposite faces
    // at once. Limit the gravity kick to 0.5% of a feature so the
    // next search still resolves both contacts within its stencil.
    let rate = 0;
    const g = Math.hypot(...scn.gravity);
    for (const b of scn.dynamicInScenarioOrder) {
      if (!hasFreeStretch(b)) continue;
      const h = Math.max(1e-15, Math.min(b.minFeature, ...b.bboxHalf));
      const speed = Math.hypot(...b.vel0) + b.boundingRadius * Math.hypot(...b.omega0);
      const thickness = Math.max(1e-15, Math.min(b.minFeature, 2 * h));
      rate = Math.max(rate, 2 * speed / h, Math.sqrt(200 * g / thickness));
    }
    return Math.min(16, Math.max(1, Math.ceil(scn.dt * rate)));
  }
  let sum = 0;
  let peak = 0;
  let minLevel = Infinity, maxLevel = -Infinity, thinSize = Infinity, thinRadius = 0;
  const lo = Array(6).fill(Infinity);
  const hi = Array(6).fill(-Infinity);
  for (const b of scn.dynamicInScenarioOrder) {
    const r = b.boundingRadius;
    // A broad thin layer can land on a stack that has already stopped
    // since the last swept query. Its radius says little about how
    // soon a second surface can be crossed. Bound the gravity-driven
    // approach over the occupied height, capped at one layer diameter
    // so separated levels cannot set an arbitrarily high rate.
    const [x, y, z] = b.bboxHalf;
    const h = Math.min(x, y, z);
    if (h < 0.08 * (x + y + z - h - Math.max(x, y, z))) {
      const [gx, gy, gz] = scn.gravity;
      const level = gx * b.pos0[0] + gy * b.pos0[1] + gz * b.pos0[2];
      minLevel = Math.min(minLevel, level);
      maxLevel = Math.max(maxLevel, level);
      thinSize = Math.min(thinSize, 2 * h);
      thinRadius = Math.max(thinRadius, r);
    }
    const detailed = hasFineDetail(b);
    const linear = Math.hypot(...b.vel0);
    const angular = detailed ? r * Math.hypot(...b.omega0) : 0;
    // A lone fast body can cross a recess while the rest of the batch
    // barely moves. Limit its translational and rotational travel even
    // when adding more distant bodies drives the RMS speed to zero.
    if (detailed) {
      const span = Math.max(2 * b.minFeature, 1e-15);
      peak = Math.max(peak, (linear * linear + angular * angular) / (span * span));
      // Two independent incoming motions can close a gap much faster
      // than either sweep alone. Track their ranges in features per
      // second. Stationary targets are covered by the individual bound
      // above and do not add a second incoming motion.
      if (linear + angular > 0) {
        for (let j = 0; j < 6; ++j) {
          const speed = j < 3 ? b.vel0[j] : r * b.omega0[j - 3];
          const rate = speed / b.minFeature;
          lo[j] = Math.min(lo[j], rate);
          hi[j] = Math.max(hi[j], rate);
        }
      }
    }
    const distance = detailed ? 1.5 * b.minFeature : 2.5 * r;
    sum += ((linear + angular) / Math.max(distance, 1e-15)) ** 2;
  }
  // Resolve the spread in centre motion to one feature per tick.
  // Include differential spin at half radius in addition to the
  // existing full-radius peak and RMS tests.
  const spread = j => Math.hypot(hi[j] - lo[j], hi[j + 1] - lo[j + 1], hi[j + 2] - lo[j + 2]);
  const relative = hi[0] >= lo[0] ? spread(0) + 0.5 * spread(3) : 0;
  if (maxLevel > minLevel) {
    const head = Math.min(maxLevel - minLevel, 2 * Math.hypot(...scn.gravity) * thinRadius);
    peak = Math.max(peak, 2 * head / Math.max(1e-30, thinSize * thinSize));
  }
  const rate = Math.max(relative, Math.sqrt(Math.max(peak, sum / scn.numDynamic)));
  return Math.min(16, Math.max(1, Math.ceil(scn.dt * rate)));
}

// A supported column may reverse several contacts after the swept
// query for its first impact. Estimate the speed from the incoming
// normal and rotational motion and the gravitational head. Resolve
// a typical impact to one sixth of the RMS radius and a gravity
// displacement from rest to 2% of the smallest support length.
function supportTicks(scn) {
  const g = Math.hypot(...scn.gravity);
  const down = scn.gravity.map(x => x / g);
  const project = x => x[0] * down[0] + x[1] * down[1] + x[2] * down[2];
  const bodies = scn.dynamicInScenarioOrder;
  const n = bodies.length;
  const origin = bodies[0].pos0;
  const centers = [];
  let axial = true;
  let radius = Infinity, size2 = 0, speed2 = 0;
  let minMass = Infinity;
  let mean = [0, 0, 0];
  for (const b of bodies) {
    const rot = quatToMat(b.quat0);
    const arm = matVec(rot, b.comRef);
    const x = b.pos0.map((a, j) => (a - origin[j]) + arm[j]);
    centers.push(x);
    const r = b.boundingRadius;
    const spin = r * Math.hypot(...b.omega0);
    const [u, v, w] = b.omega0;
    const normal = project(b.vel0);
    const speed = normal + project([v * arm[2] - w * arm[1], w * arm[0] - u * arm[2], u * arm[1] - v * arm[0]]);
    const local = matTVec(rot, down);
    const tilted = Math.max(...local.map(Math.abs)) < 1 - 1e-6;
    if (tilted || spin > 0 ||
        Math.hypot(...b.vel0.map((a, j) => a - down[j] * normal)) > 1e-6 * Math.abs(normal)) axial = false;
    // A tilted support can lose a whole face while its centre has
    // travelled a small fraction of a radius. Resolve free fall in
    // the local normal direction of each bounding slab as well.
    if (tilted) {
      for (let j = 0; j < 3; j++) {
        if (local[j]) radius = Math.min(radius, b.bboxHalf[j] / Math.abs(local[j]));
      }
    }
    radius = Math.min(radius, r);
    minMass = Math.min(minMass, b.mass);
    size2 += r * r;
    speed2 += speed * speed + spin * spin;
    mean = mean.map((a, j) => a + x[j] / n);
  }
  // Estimate the height of a column of supports. An empty interval
  // between occupied levels contributes at most one RMS diameter.
  // The speed term and swept search still include falling bodies.
  const levels = centers.map(project).sort((a, b) => a - b);
  const diameter = 2 * Math.sqrt(size2 / n);
  let head = 0;
  for (let i = 1; i < n; i++) head += Math.min(levels[i] - levels[i - 1], diameter);
  const bulk = Math.sqrt((speed2 + 2 * n * g * head) / Math.max(size2, 1e-30));
  let rate = Math.max(6 * bulk, Math.sqrt(g / (0.02 * Math.max(radius, 1e-15))));
  if (axial) {
    // Straight landings are already resolved by the swept and
    // pressure solves. A staggered load can still exert a tipping
    // moment. Estimate how far the upper levels lean sideways
    // from the covariance of height and transverse position.
    let moment = [0, 0, 0];
    let variance = 0, width = size2;
    for (const center of centers) {
      const x = center.map((a, j) => a - mean[j]);
      const z = project(x);
      variance += z * z;
      for (let j = 0; j < 3; ++j) {
        const lateral = x[j] - down[j] * z;
        moment[j] += z * lateral;
        width += lateral * lateral;
      }
    }
    const lean = Math.hypot(...moment) / Math.sqrt(Math.max(width * variance, 1e-60));
    rate *= Math.min(1, 6 * lean) * Math.min(1, g * scn.dt / Math.max(Math.sqrt(speed2 / n), 1e-15));
  }
  // A heavy body near the lowest level can swing from lighter
  // neighbours even when the initial head is zero. Resolve the
  // tangential displacement from friction under excess weight
  // (mu g h² (M/m - 1)) to 5% of a feature. Higher loads already
  // have the fall estimate and axial pressure projection.
  for (let i = 0; i < n; i++) {
    const b = bodies[i];
    if (levels[n - 1] - project(centers[i]) > b.boundingRadius) continue;
    const excess = b.mass / minMass - 1;
    rate = Math.max(rate, Math.sqrt(20 * b.mu * g * excess / Math.max(b.minFeature, 1e-15)));
  }
  return Math.max(1, Math.min(32, Math.ceil(scn.dt * rate)));
}

// Dual, polish and post sweep counts of a scene (fixed per scene).
function solverSchedule(scn, rigidBearings, multiLaneRigid, contactsOnly) {
  const hasJointsOrCouplings = scn.joints.length > 0 || scn.coordCouplings.length > 0;
  const hasDeform = scn.deformArchetypes.length > 0;
  const gravZero = Math.hypot(scn.gravity[0], scn.gravity[1], scn.gravity[2]) < 1e-4;
  const zeroG = !hasJointsOrCouplings && gravZero;
  if (zeroG && contactsOnly && scn.numDynamic <= FUSE_MAX_DYNAMIC) {
    // No internal degrees of freedom to equilibrate. Keep fixed-dual
    // sweeps for coupled impacts, then project residual overlap once.
    return { numDualIters: 4, numPolishIters: 6, numPostIters: 1 };
  }
  // Prescribed modes have no material equations left to solve. Use a
  // consistent contact budget independent of the number of other bodies.
  // Keep the primal and dual updates together on moving supports, then
  // remove residual overlap in the two position-only passes.
  if (hasDeform && contactsOnly && !gravZero && scn.dynamicInScenarioOrder.some(b => b.drivenMask) &&
      scn.dynamicInScenarioOrder.every(b => b.drivenMask === (1 << b.m) - 1)) {
    return { numDualIters: 4, numPolishIters: 0, numPostIters: 2 };
  }
  const articulatedZeroG = hasJointsOrCouplings && gravZero && scn.numDynamic <= 256;
  const bigDeformPile = hasDeform && !hasJointsOrCouplings && scn.numDynamic > 48;
  const n = scn.numDynamic;
  const hasJC = hasJointsOrCouplings;
  const numDualIters = zeroG ? 12 : multiLaneRigid ? 4 : articulatedZeroG ? 16 : n <= 2 ? (hasJC ? 12 : 10) : bigDeformPile ? 7
    : hasDeform ? (n <= 16 ? 7 : 6) : n <= 256 || (contactsOnly && scn.forces.length) ? 12 : n <= 20000 ? 7 : 6;
  const numPolishIters = zeroG ? 20 : multiLaneRigid ? 0 : articulatedZeroG ? 22 : n <= 2 ? (hasJC ? 22 : 28) : bigDeformPile ? 1
    : (!hasDeform && n <= 256) ? 3 : (n > 8000 || (hasDeform && n > 24 && n <= 48)) ? 0 : 1;
  // The rigid impact solve closes deep fixed rows directly after its
  // coupled projection. Keep both post sweeps for the zero-g schedule.
  // Separately pinned bodies need more passes to close the gap along
  // their remaining degrees of freedom.
  const numPostIters = multiLaneRigid ? (zeroG ? 2 : 1)
    : rigidBearings >= 2 ? 8 : !hasDeform && !hasJC && n > 2 && n <= 256 ? 6 : bigDeformPile ? 2
    : (hasDeform && hasJC && n > 24) ? 1 : 2;
  return { numDualIters, numPolishIters, numPostIters };
}

export class GpuSdfEngine {
  /**
   * @param {GPUDevice} device
   * @param {import('../core/scenario.js').ScenarioData} scenario
   * @param {{deviceName?: string, hasTimestampQuery?: boolean, enableSleeping?: boolean, enableGrab?: boolean,
   *   initialMaxPairs?: number, initialMaxContacts?: number, batchOutputFrames?: boolean}} options
   * @param {GPUComputePipelineDescriptor[] | null} pipelineDescriptors Used internally by the asynchronous factory.
   */
  constructor(device, scenario, options = {}, pipelineDescriptors = null) {
    this._pipelineDescriptors = pipelineDescriptors;
    const scn = scenario;
    this.device = device;
    this.scenario = scn;
    this.options = options;
    this.deviceName = options.deviceName ?? 'WebGPU Device';
    this.hasTimestampQuery = Boolean(options.hasTimestampQuery);
    this.enableSleeping = Boolean(options.enableSleeping ?? false); // must stay off by default
    // Interactive grab handle (demo): a spring-damper from a body-local anchor to a world target, applied in the
    // predictor. Off by default, and then no grab WGSL is emitted.
    this.enableGrab = Boolean(options.enableGrab ?? false);
    this.gravityTicks = gravityTicks(scn);
    this.substeps = Math.max(integrationTicks(scn), this.gravityTicks);
    this._tick = 0;
    this._tickTimesMs = [];
    this.lastActivePairs = 0;
    this.lastActiveContacts = 0;
    this.overflowReplays = 0;
    this._counterRing = null;
    this._ringBusy = [false, false, false];
    this._lastPoll = null;
    this._lastPollStep = 0;
    this._pendingGrow = null;
    this._runEpoch = 0; // A reset invalidates any unfinished submissions, counter polls and timings.
    this._destroyed = false;
    // Capacities that grow with demand (see _capacityWants): swept-guard queue, giant-body list, B&B activation and
    // seed records. The world's extent is unbounded: the broadphase hashes integer cells, and bodies too big for its
    // coarsest level go to the giant list. One u32 per swept entry, a pair enters at most once: as many as the default
    // pair capacity (a collapsing 16k mesh pile queued half its pairs, 115k; a quarter-size queue dropped them).
    const n0 = scn.numBodies;
    this.maxSwept = Math.max(MAX_SWEPT_QUEUE, Math.max(4096, n0 * (n0 > 8000 ? 14 : 24)));
    this.maxGiants = MAX_GIANTS_INITIAL;
    this._bnbActWant = 0;
    this._bnbSeedWant = 0;
    this.capacityLimited = null; // the structures that could not grow past the device's buffer limits

    this.treeInfo = buildArticulatedTrees(scn);
    this.treeWgBytes = Math.min(options.treeWgBytes ?? Infinity, device.limits.maxComputeWorkgroupStorageSize);
    this.treeStorage = treeStorage(this.treeInfo, this.treeWgBytes);
    // subgroup invocations the general solver gives one body (wgsl_avbd.js primal_body_fn). Free-parameter scenes keep
    // their idle unilateral couplings in row order with one invocation per body.
    this.lanes = options.lanes ?? laneWidth(device);
    this.splitOrigins = scn.bodies.some(needsSplitOrigin);
    this.multiLaneRigid = scn.rigidBatch;
    this.solverLanes = this.multiLaneRigid || scn.hasFreeParam ? 1 : this.lanes;
    // One free exponential stretch has a complete scalar solve in the
    // predictor. Pick it per body, including in mixed material scenes.
    this.freeStretch = scn.deformArchetypes.length > 0 && scn.bodies.some(hasFreeStretch);
    // With no internal rows, only a contact can change these poses.
    this.predictsFree = !scn.coordCouplings.length &&
      scn.bodies.every(b => b.motionCode !== 0 || b.drivenMask === (1 << b.m) - 1 || hasFreeStretch(b));
    this.contactsOnly = !scn.joints.length && this.predictsFree;
    this.freeSliding = !this.multiLaneRigid && scn.bodies.some(b => b.motion === 'static') &&
      scn.bodies.some(b => b.mu === 0 && b.motion !== 'kinematic');
    this.dampedElastic = scn.bodies.some(b =>
      b.deformArchId >= 0 && b.lameG > 0 && b.coordSprings.some(s => s?.d > 0));
    // A moving implicit surface or a prescribed map on a support can
    // change contact geometry even when both rigid transforms are fixed.
    this.drivenBoundary = !scn.joints.length && !scn.coordCouplings.length &&
      scn.bodies.every(b => b.motion !== 'dynamic' || (!b.m && !b.parametric)) &&
      scn.bodies.some(b => b.motion !== 'dynamic' && (b.parametric || b.drivenMask || b.program || b.motion === 'kinematic'));
    // The workgroup limit determines how we dispatch this solver.
    // Keep its contact law across the fused and separate passes.
    this.smallRigid = !this.multiLaneRigid && !this.drivenBoundary &&
      Math.hypot(...scn.gravity) >= 1e-4 &&
      !scn.joints.length && !scn.coordCouplings.length && scn.bodies.every(b => !b.m && !b.parametric);
    // Both rigid solvers can retain the pre-projection pose in the
    // unused mode coordinates. Recover velocity and charge work in
    // one traversal after projection.
    this.rigidRecovery = this.multiLaneRigid || this.smallRigid;
    if (this.smallRigid && scn.numBodies <= 64 && scn.numDynamic > 1 &&
        scn.bodies.some(b => b.motion === 'static')) {
      this.substeps = supportTicks(scn);
    }
    // A passive rigid stack may share the scene with independent
    // mechanisms. Eligibility of each component is decided from its
    // current GPU rows. Reserve room for the tree and support scratch.
    this.mixedSupport = !this.smallRigid && !this.dampedElastic && !scn.hasFreeParam &&
      scn.numBodies <= 64 && Math.hypot(...scn.gravity) >= 1e-4 &&
      this.treeStorage.bytes + 6144 <= device.limits.maxComputeWorkgroupStorageSize &&
      scn.bodies.every(b => !b.parametric && !b.program && !b.drivenMask && b.motion !== 'kinematic') &&
      scn.bodies.some(b => b.motion === 'dynamic' && !b.m &&
        !scn.joints.some(j => j.aGpuIdx === b.gpuIndex || j.bGpuIdx === b.gpuIndex));
    this.P = {}; // compute pipelines by entry point

    this._initBuffers();
    this._initCollisionBuffers(options.initialMaxPairs ?? 0, options.initialMaxContacts ?? 0);
    this._buildPredictor();
    this._buildCollisionPipelines();
    this._initSolverBuffers();
    this._buildSolverPipelines();
    this._pipelineDescriptors = null;
  }

  /** Compile independent entry points concurrently before handing the engine to its caller. */
  static async create(device, scenario, options = {}) {
    const descriptors = [];
    const engine = new GpuSdfEngine(device, scenario, options, descriptors);
    try {
      await Promise.all(descriptors.map(async (descriptor) => {
        engine.P[descriptor.compute.entryPoint] = await device.createComputePipelineAsync(descriptor);
      }));
      return engine;
    } catch (error) {
      engine.destroy();
      throw error;
    }
  }

  // ---- GPU object helpers -------------------------------------------------------------------------------------------

  _buf(label, size, usage, data) {
    const b = this.device.createBuffer({ label, size, usage });
    if (data) this.device.queue.writeBuffer(b, 0, ArrayBuffer.isView(data) ? data : new Uint8Array(data));
    return b;
  }

  /** Storage buffer of `data` (bytes or an initial ArrayBuffer / typed array), padded to 16 B and at least 64 B. */
  _storage(label, data) {
    const bytes = typeof data === 'number' ? data : data.byteLength;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const init = typeof data === 'number' || !bytes ? null : data;
    return this._buf(label, Math.max(64, Math.ceil(bytes / 16) * 16), usage, init);
  }

  /** Bind group layout from a binding-type string: U dynamic uniform, r read-only storage, s storage. */
  _layout(label, spec, grid = false) {
    const visibility = GPUShaderStage.COMPUTE;
    const entries = [...spec].map((c, binding) => ({ binding, visibility, buffer: { ...BIND[c] } }));
    if (grid && this.bufSdfGrids) entries.push({ binding: GRID_BINDING, visibility, buffer: BIND.r });
    return this.device.createBindGroupLayout({ label, entries });
  }

  _group(label, layout, bufs, grid = false) {
    const size = (b) => (b === this.bufSimParams ? 96 : b === this.bufPassParams ? 16 : undefined);
    const res = (buffer) => (size(buffer) ? { buffer, size: size(buffer) } : { buffer });
    const entries = bufs.map((b, binding) => ({ binding, resource: res(b) }));
    if (grid && this.bufSdfGrids) entries.push({ binding: GRID_BINDING, resource: { buffer: this.bufSdfGrids } });
    return this.device.createBindGroup({ label, layout, entries });
  }

  _module(label, code) {
    return this.device.createShaderModule({ label, code });
  }

  _pipes(module, layouts, entryPoints) {
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: layouts });
    for (const ep of entryPoints) {
      if (!ep) continue;
      const descriptor = { label: ep, layout, compute: { module, entryPoint: ep } };
      if (this._pipelineDescriptors) this._pipelineDescriptors.push(descriptor);
      else this.P[ep] = this.device.createComputePipeline(descriptor);
    }
  }

  // ---- Bodies, scene tables and the predictor -----------------------------------------------------------------------

  _initBuffers() {
    const dev = this.device;
    const scn = this.scenario;
    const N = Math.max(1, scn.numBodies);
    const poses = new Float32Array(N * 16); // home.xyz, delta.xyz, invMass, quat wxyz, shape coordinates s
    const vels = new Float32Array(N * 12); // v, gravity warm-start weight, w, sdot
    const stat = new ArrayBuffer(N * 192); // BodyStatic, 48 words
    const sF = new Float32Array(stat);
    const sU = new Uint32Array(stat);

    // Dynamic bodies pinned to the world by a ball / hinge / weld joint, and bodies driven by a joint motor, with the
    // unpinned bodies jointed to them (a 2WD car's chassis and free front axle).
    const dyn = (i) => i >= 0 && scn.bodies[i].motion === 'dynamic';
    const pinned = new Set();
    const motor = new Set();
    const treeTag = new Uint8Array(N);
    for (const { aGpuIdx: a, bGpuIdx: b, hasMotor, type, inTree } of scn.joints) {
      if (this.treeStorage.ballChains && inTree) {
        if (dyn(a)) treeTag[a]++;
        if (dyn(b)) treeTag[b]++;
      } else if (this.treeStorage.axisTrees && inTree) {
        if (dyn(a)) treeTag[a] = 1;
        if (dyn(b)) treeTag[b] = 1;
      }
      if (hasMotor) {
        if (dyn(a)) motor.add(a);
        if (dyn(b)) motor.add(b);
      }
      if (type === 'ball' || type === 'hinge' || type === 'weld') {
        if (!dyn(a) && dyn(b)) pinned.add(b);
        if (!dyn(b) && dyn(a)) pinned.add(a);
      }
    }
    const rigidBearings = [...pinned].filter((i) => scn.bodies[i].m === 0).length;
    // A single world hinge leaves one unconstrained coordinate. In this
    // topology AVBD can eliminate the five bilateral rows exactly, including
    // in the contact projection. Springs still act on the free coordinate.
    // Unjointed neighbours use their full six-coordinate primal blocks.
    this.worldHinges = rigidBearings > 0 && scn.joints.length === rigidBearings && !scn.coordCouplings.length &&
      scn.joints.every(j => j.type === 'hinge' && Math.min(j.aGpuIdx, j.bGpuIdx) < 0 && !j.hasMotor && !j.hasLimits) &&
      scn.bodies.every(b => !b.m && !b.parametric);
    this.mixedHinges = this.worldHinges && rigidBearings < scn.numDynamic;
    if (this.worldHinges) this.solverLanes = this.lanes >= 8 ? 8 : 1;
    this.schedule = this.worldHinges
      ? { numDualIters: 3, numPolishIters: 0, numPostIters: 1 }
      : solverSchedule(scn, rigidBearings, this.multiLaneRigid, this.contactsOnly);
    // A full manifold can support a bending moment across several
    // distinct ridges. Allow the normal loads on those ridges to
    // equilibrate. With two or more integration ticks, four sweeps
    // per tick already give each impact at least eight iterations
    // per step and refresh the geometry between them. With a fine
    // gravity step keep the deepest witnesses for the next projection.
    this.spreadContacts = this.gravityTicks <= 1 && this.multiLaneRigid && scn.numDynamic <= 32768 &&
      Math.hypot(...scn.gravity) >= 1e-4 && scn.dynamicInScenarioOrder.some(hasFineDetail);
    // With overlap recovery in dynamic_gap the slow pressure patches
    // converge in fewer sweeps. A fine gravity step instead needs the
    // extra sweep to establish support before projection.
    if (this.spreadContacts && this.substeps === 1) {
      this.schedule.numDualIters = this.gravityTicks ? 6 : 7;
    }
    // A single linear relation between a body's two modes can be
    // eliminated locally with the coordinate stops. There is no graph
    // edge to colour or multiplier to iterate for such a relation.
    const linked = new Set();
    this.localLinks = scn.deformArchetypes.some(a => a.materialMap.m === 2) &&
      scn.deformArchetypes.every(a => a.materialMap.m <= 2) && !scn.hasFreeParam && scn.coordCouplings.length > 0 &&
      scn.coordCouplings.every(({ terms }) => {
        const id = terms[0]?.bodyGpuIdx;
        const body = scn.bodies[id];
        if (!body || body.deformArchId < 0 || linked.has(id) ||
            !terms.every(t => t.bodyGpuIdx === id && t.coord >= 0 && t.coord < body.m)) return false;
        linked.add(id);
        return true;
      });
    // Warm angular multipliers carry the support moment across steps.
    // Keep the full elastic schedule if any material needs undamped
    // dynamics or there are massless shape coordinates to resolve.
    const dampedModes = this.dampedElastic && !scn.hasFreeParam && scn.bodies.every(b =>
      b.deformArchId < 0 || b.coordSprings.every((s, k) => s?.d > 0 || (b.drivenMask & (1 << k))));
    if (dampedModes && this.localLinks) {
      this.schedule = { numDualIters: 3, numPolishIters: 0, numPostIters: 1 };
    } else if (dampedModes) {
      // A large pile without the local diagonal solve below must
      // equilibrate its elastic modes and contact pressures together.
      const pile = scn.numDynamic > FUSE_MAX_DYNAMIC && !scn.joints.length && !scn.coordCouplings.length;
      this.schedule = { numDualIters: pile ? 8 : 4, numPolishIters: 0, numPostIters: 2 };
    }
    // In a damped diagonal stretch the material frame and its velocity
    // are explicit. Transport the old contacts from the start pose and
    // solve the scalar stop exactly inside each primal block. Keep the
    // longer solve for coupled modes, driven surfaces and joint rows.
    this.diagonalContacts = dampedModes && !scn.joints.length && !scn.coordCouplings.length &&
      !scn.forces.length && Math.hypot(...scn.gravity) > 0 && scn.bodies.every(b =>
        !b.parametric && !b.program && !b.drivenMask && (b.motion === 'static' ||
          (b.motion === 'dynamic' && b.m === 1 && b.lameG > 0 && scn.deformArchetypes[b.deformArchId].B === 3)));
    // All bodies share a common schedule. Allocate a third
    // pressure and rolling update if a free fall step spans a substantial
    // fraction of even the smallest body.
    const fall = Math.hypot(...scn.gravity) * scn.dt * scn.dt;
    this.coarseStretch = this.diagonalContacts && scn.dynamicInScenarioOrder.some(b => fall >= 0.02 * b.boundingRadius);
    if (this.diagonalContacts) {
      this.schedule = { numDualIters: this.coarseStretch ? 3 : 2, numPolishIters: 0, numPostIters: 1 };
    }
    // The path projection eliminates every hard joint, including in a
    // mixed scene. Preserve the longer free-flight and algebraic solves
    // when there are other bodies that need them.
    if (this.treeStorage.ballChains && !scn.coordCouplings.length && scn.joints.every(j => j.inTree) &&
        (this.treeInfo.totalTreeNodes === scn.numDynamic || (!scn.hasFreeParam && Math.hypot(...scn.gravity) > 0))) {
      // A chain projection cannot equilibrate a stack of unjointed
      // bodies. Outside the small pressure solve let those contacts
      // transmit their load with the full rigid iteration budget.
      const freeContacts = !this.mixedSupport && this.treeInfo.totalTreeNodes < scn.numDynamic;
      this.schedule.numDualIters = freeContacts ? Math.max(12, this.schedule.numDualIters) : 4;
      this.schedule.numPolishIters = 0;
    }
    const axial = this.treeStorage.axisTrees && !scn.coordCouplings.length && scn.joints.every(j => j.inTree);
    // Only a pure tree can gather every body at once. Keep the contact
    // refresh schedule when free rigid bodies share the coloured solve.
    this.axisOnly = axial && this.treeInfo.totalTreeNodes === scn.numDynamic;
    if (this.axisOnly || (axial && !scn.deformArchetypes.length && !scn.hasFreeParam) ||
        (this.drivenBoundary && scn.numDynamic <= FUSE_MAX_DYNAMIC && Math.hypot(...scn.gravity) > 0)) {
      // The tree projection eliminates hard axial rows. Prescribed
      // boundary motion is already known. Refresh the live surface
      // between the two contact solves in either case.
      this.schedule = { numDualIters: 2, numPolishIters: 0, numPostIters: 1, refreshAt: 0 };
    } else if (this.smallRigid) {
      // With no joint or internal rows, the contact Hessian can follow
      // the friction projection directly. Refresh after the second sweep.
      this.schedule = { numDualIters: 3, numPolishIters: 0, numPostIters: 1 };
    }
    for (let grew = true; grew; ) {
      grew = false;
      for (const { aGpuIdx: a, bGpuIdx: b } of scn.joints) {
        if (!dyn(a) || !dyn(b) || pinned.has(a) || pinned.has(b) || motor.has(a) === motor.has(b)) continue;
        motor.add(motor.has(a) ? b : a);
        grew = true;
      }
    }

    // island_apply and the energy cap are both identities if every
    // dynamic body is a hard anchor. Rigid recovery still needs its
    // velocity update. Passive trees can have a free translation.
    this.needsIslands = this.rigidRecovery;
    this.freePairs = scn.numDynamic >= 2 && !scn.joints.length && !scn.coordCouplings.length &&
      !scn.deformArchetypes.length && !scn.forces.length &&
      scn.bodies.every(b => !b.m && !b.parametric) && Math.hypot(...scn.gravity) === 0;
    this._progList = []; // bodies with a program, kinematic motion or driven coordinates
    scn.bodies.forEach((b, gi) => {
      // Retain the residual of the initial f64 -> f32 conversion. For
      // prescribed motion the program is also relative to this fixed home.
      const delta = this.splitOrigins ? positionResidual(b.pos0) : [0, 0, 0];
      poses.set([...take(b.pos0, 3), 0, ...delta, b.invMass, ...take(b.quat0, 4), ...take(b.s0, 4)], gi * 16);
      if (b.motion !== 'dynamic') {
        const st0 = scn.prescribedBodyState(b, 0.0);
        vels.set([...take(st0.v, 3), 0, ...take(st0.w, 3), 0, ...take(st0.sdot, 4)], gi * 12);
      } else {
        vels.set([...take(b.vel0, 3), 1.0, ...take(b.omega0, 3), 0, ...take(b.sdot0, 4)], gi * 12);
      }
      let prog = 0;
      if (b.program || b.kinematic || b.drivenMask !== 0) {
        prog = this._progList.length + 1;
        this._progList.push(packBodyProgram(b, this.splitOrigins ? delta : b.pos0));
      }
      const flags =
        (b.parametric ? 1 : 0) | (pinned.has(gi) ? 2 : 0) | (motor.has(gi) ? 4 : 0) |
        ((b.freeParamMask & 0xf) << 3) | // info.w bits 19..22: free coordinates the shape field depends on
        ((b.masslessFreeMask & 0xf) << 7) | // info.w bits 23..26: free coordinates with zero modal mass
        (treeTag[gi] << 11) | // info.w bits 27..28: ball path degree or axis-tree membership
        ((this.freeStretch && hasFreeStretch(b)) << 13); // info.w bit 29: undamped scalar stretch
      // Match intrinsic_anchor, including the tree exception for a
      // motor or world pin. Classify only the invariant body fields.
      const fixed = b.m || prog || b.parametric || (!treeTag[gi] && (pinned.has(gi) || motor.has(gi)));
      if (dyn(gi) && !fixed) this.needsIslands = true;
      const meta =
        (b.modeGroupId & 0xff) | ((b.m & 0xff) << 8) | ((b.motionCode & 0xff) << 16) | ((b.drivenMask & 0xff) << 24);
      const progFlags = (prog & 0xffff) | ((flags & 0xffff) << 16);
      sU.set([b.shapeId >>> 0, meta >>> 0, (b.deformArchId + 1) >>> 0, progFlags >>> 0], gi * 48);
      const spring = (key) => [0, 1, 2, 3].map((k) => b.coordSprings[k]?.[key] ?? 0.0);
      sF.set([
        ...take(b.comRef, 3), b.mass, ...take(b.eigInertia, 3), b.mu, ...take(b.qPrincipal, 4),
        ...take(b.bboxCenter, 3), b.boundingRadius, ...take(b.bboxHalf, 3), b.minFeature,
        b.lameG, b.lameLam, b.vol, b.lipschitz, ...take(b.smin, 4), ...take(b.smax, 4),
        ...spring('k'), ...spring('d'), ...spring('rest'),
      ], gi * 48 + 4);
    });
    this._initialPosesCpu = poses;
    this._initialVelsCpu = vels;

    this.bufPosesCurr = this._storage('poses_curr', poses);
    this.bufPosesPrev = this._storage('poses_prev', poses);
    this.bufPosesPred = this._storage('poses_pred', poses);
    this.bufVelsCurr = this._storage('vels_curr', vels);
    this.bufVelsPred = this._storage('vels_pred', vels);
    if (this.multiLaneRigid) this.bufBodyStep = this._buf('body_step', N * 64, GPUBufferUsage.STORAGE);
    const packed = packBodyStatics(stat);
    this.bodyLayout = packed.layout;
    this.bufBodyStatic = this._storage('body_static', packed.data);
    // The hash reads two vec4s per body. A split world
    // also keeps the origin and two local endpoints after that array.
    this.bufWorldAabbs = this._storage('world_aabbs', N * (this.splitOrigins ? 80 : 32));

    // SimParams: a ring of 256-byte slots with dynamic offsets, so batched steps never overwrite a slot in flight
    this.uniformStride = Math.max(256, dev.limits.minUniformBufferOffsetAlignment ?? 256);
    this.maxBatchedSteps = 16;
    this.numUniformSlots = 256;
    this._uniformRingCursor = 0;
    const uniform = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.bufSimParams = this._buf('sim_params', this.uniformStride * this.numUniformSlots, uniform);
    this._uniformScratch = new ArrayBuffer(this.uniformStride * this.maxBatchedSteps);

    // double-buffered output-frame readback, so the GPU never waits for a frame to be written out
    const mapRead = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
    // Stage a complete counter interval, even when every step is an output.
    // A failed step and any later frames in the slot are replaced together.
    this.framesPerRead = this.options.batchOutputFrames
      ? Math.min(scn.nFrames, Math.max(Math.ceil(8 / scn.stepsPerFrame), Math.floor(12 / scn.stepsPerFrame))) : 1;
    this.bufReadPosesRing = [0, 1].map((i) => this._buf(`read_poses_${i}`, N * 64 * this.framesPerRead, mapRead));
    this.bufReadVelsRing = [0, 1].map((i) => this._buf(`read_vels_${i}`, N * 48 * this.framesPerRead, mapRead));

    if (this.hasTimestampQuery) {
      this.maxTimestampSteps = 2048;
      this.querySet = dev.createQuerySet({ type: 'timestamp', count: this.maxTimestampSteps * 2 });
      const resolve = GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC;
      this.bufQueryResolve = this._buf('query_resolve', this.maxTimestampSteps * 16, resolve);
      this.bufQueryRead = this._buf('query_read', this.maxTimestampSteps * 16, mapRead);
      this._recordedTimestampSteps = 0;
    }
  }

  _buildPredictor() {
    const scn = this.scenario;
    this.shapeWgsl = scn.shapeRegistry.emitWgsl();
    this.mapWgsl = scn.mapRegistry.emitWgsl();
    // sampled SDF grids (shapes.js GridShape): one read-only atlas bound at GRID_BINDING wherever shapes are evaluated
    const atlas = scn.shapeRegistry.gridAtlas;
    if (atlas && !this.bufSdfGrids) {
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
      this.bufSdfGrids = this._buf('sdf_grids', Math.max(16, atlas.byteLength), usage, atlas);
    }

    // scene_tables: programs (10 vec4 each), force offsets and records (4), deformable archetypes, joints (10),
    // coordinate couplings (4 per row, or 1 per body for local links),
    // articulated tree headers and nodes, and the grab handle (3 plus an optional target residual), in that order
    const linearMode = singleLinearMode(scn.deformArchetypes);
    const deform = packDeformArchetypes(scn.deformArchetypes, linearMode);
    // widest deformable basis and mode count: the shaders' kinematics helpers are written out to these
    let minModes = 4, maxModes = 0;
    for (const b of scn.bodies) {
      if (b.deformArchId < 0) continue;
      minModes = Math.min(minModes, b.m);
      maxModes = Math.max(maxModes, b.m);
    }
    this.deformMax = {
      deformMaxB: scn.deformArchetypes.reduce((n, a) => Math.max(n, a.B), 0),
      deformMaxM: maxModes, deformMinM: minModes, linearMode,
      freeStretch: this.freeStretch,
    };
    // One common map on all elastic bodies lets the compiler inline
    // its derivatives in the primal block. Rigid bodies still take
    // their own block, and contact endpoints can be of either kind.
    this.singleDampedMap = this.dampedElastic && !scn.hasFreeParam &&
      scn.mapRegistry.maps.length === 2 && (linearMode >= 0 || this.deformMax.deformMaxB === 3) &&
      scn.bodies.every(b => b.deformArchId < 0 ||
        (!b.drivenMask && b.coordSprings.every(s => Math.fround(s.d) > 0)));
    const forceIndexSize = scn.forces.length > 1 ? Math.ceil((scn.numBodies + 1) / 4) : 0;
    const sizes = [
      this._progList.length * 10, forceIndexSize, scn.forces.length * 4, deform.length / 4, scn.joints.length * 10,
      this.localLinks ? scn.numBodies : scn.coordCouplings.length * 4,
      this.treeInfo.headerU32.length / 4, this.treeInfo.nodeU32.length / 4,
    ];
    const off = sizes.reduce((o, s) => [...o, o[o.length - 1] + s], [0]);
    const [, forceIndexOff, forceOff, deformOff, jointOff, couplingOff, treeHdrOff, treeNodeOff, grabOff] = off;
    Object.assign(this, {
      deformOffsetVec4: deformOff, jointOffsetVec4: jointOff, couplingOffsetVec4: couplingOff,
      treeHeaderOffsetVec4: treeHdrOff, treeNodeOffsetVec4: treeNodeOff, grabOffsetVec4: grabOff,
    });
    this.hasDualJointUpdates = !this.worldHinges && (
      (!this.localLinks && scn.coordCouplings.length > 0) ||
      scn.joints.some((j) => !j.inTree || j.hasLimits || j.hasMotor || j.type === 'cable'));

    this.grabVec4s = this.enableGrab ? (this.splitOrigins ? 4 : 3) : 0;
    const tab = new ArrayBuffer(Math.max(4, grabOff + this.grabVec4s) * 16);
    const F = new Float32Array(tab);
    const U = new Uint32Array(tab);
    this._progList.forEach((p, i) => F.set(p, i * 40));
    // Group force records by GPU body index. Stable scatter preserves the original f32 accumulation order.
    let forceCursor;
    if (forceIndexSize) {
      const offsets = new Uint32Array(tab, forceIndexOff * 16, scn.numBodies + 1);
      for (const f of scn.forces) offsets[f.bodyGpuIdx + 1]++;
      for (let i = 1; i < offsets.length; i++) offsets[i] += offsets[i - 1];
      forceCursor = offsets.slice(0, scn.numBodies);
    }
    scn.forces.forEach((f, i) => {
      const row = forceCursor ? forceCursor[f.bodyGpuIdx]++ : i;
      const o = (forceOff + row * 4) * 4;
      U.set([f.bodyGpuIdx >>> 0, f.hasPoint ? 1 : 0], o);
      F.set([...take(f.point, 3), f.t0, ...take(f.force, 3), f.t1, ...take(f.torque, 3)], o + 4);
    });
    F.set(deform, deformOff * 4);
    scn.joints.forEach((j, i) => {
      const o = (jointOff + i * 10) * 4;
      const jFlags = (j.hasLimits ? 1 : 0) | (j.hasSpring ? 2 : 0) | (j.hasMotor ? 4 : 0) | (j.inTree ? 8 : 0);
      new Int32Array(tab, o * 4, 4).set([j.aGpuIdx, j.bGpuIdx, JTYPE_MAP[j.type] ?? 0, jFlags]);
      F.set([
        ...take(j.pa, 3), j.length, ...take(j.pb, 3), j.limitLo, ...take(j.axisA, 3), j.limitHi,
        ...take(j.axisB, 3), j.springStiffness, ...take(j.perpA1, 3), j.springDamping,
        ...take(j.perpA2, 3), j.springRest, ...take(j.qRel0, 4),
        ...take(j.refA, 3), j.motorTargetRate, ...take(j.refB, 3), j.motorMaxEffort,
      ], o + 4);
    });
    scn.coordCouplings.forEach((cc, i) => {
      if (this.localLinks) {
        const weights = [0, 0];
        for (const t of cc.terms) weights[t.coord] += t.weight;
        F.set([...weights, cc.bias, cc.unilateral ? 1 : 0], (couplingOff + cc.terms[0].bodyGpuIdx) * 4);
        return;
      }
      const o = (couplingOff + i * 4) * 4;
      const n = Math.min(4, cc.terms.length);
      U.set([n, cc.unilateral ? 1 : 0], o);
      F[o + 2] = cc.bias;
      cc.terms.slice(0, n).forEach((t, k) => {
        U[o + 4 + k] = t.bodyGpuIdx >>> 0;
        U[o + 8 + k] = t.coord >>> 0;
        F[o + 12 + k] = t.weight;
      });
    });
    U.set(this.treeInfo.headerU32, treeHdrOff * 4);
    U.set(this.treeInfo.nodeU32, treeNodeOff * 4);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.bufSceneTables = this._buf('scene_tables', Math.max(64, tab.byteLength), usage, tab);

    const code = buildPredictorWgsl({
      bodyLayout: this.bodyLayout,
      shapeWgsl: this.shapeWgsl, mapWgsl: this.mapWgsl, forceOffsetVec4: forceOff, deformOffsetVec4: deformOff, ...this.deformMax,
      forceIndexVec4: forceIndexSize ? forceIndexOff : null,
      worldHinges: this.worldHinges, jointOffsetVec4: jointOff,
      enableGrab: this.enableGrab, grabOffsetVec4: grabOff, hasFreeParam: scn.hasFreeParam,
      hasDeform: scn.deformArchetypes.length > 0, multiLaneRigid: this.multiLaneRigid,
      splitOrigins: this.splitOrigins,
      smallRigid: this.smallRigid, diagonalContacts: this.diagonalContacts, coarseStretch: this.coarseStretch,
    });
    const bgl = this._layout('predictor_bgl', 'Usssssrrs' + (this.multiLaneRigid ? 's' : ''), true);
    this._pipes(this._module('predictor_module', code), [bgl], [
      'predict_step', 'recover_velocities', 'snapshot_poses', 'clamp_post_velocities',
    ]);
    this.bgPredictor = this._group('predictor_bg', bgl, [
      this.bufSimParams, this.bufPosesCurr, this.bufPosesPrev, this.bufPosesPred, this.bufVelsCurr, this.bufVelsPred,
      this.bufBodyStatic, this.bufSceneTables, this.bufWorldAabbs, ...(this.multiLaneRigid ? [this.bufBodyStep] : []),
    ], true);
    this._initInitialAabbs(); // boxes for rendering before the first step
  }

  _initInitialAabbs() {
    const scn = this.scenario;
    const aabb = new Float32Array(Math.max(1, scn.numBodies) * (this.splitOrigins ? 20 : 8));
    scn.bodies.forEach((b, gi) => {
      const [qw, qx, qy, qz] = b.quat0;
      const R = [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
      ];
      const bc = b.bboxCenter;
      const bh = b.bboxHalf;
      const pad = Math.max(0.01 * b.minFeature, 1e-4);
      for (let k = 0; k < 3; k++) {
        const r = R[k];
        const c = b.pos0[k] + r[0] * bc[0] + r[1] * bc[1] + r[2] * bc[2];
        const h = Math.abs(r[0]) * bh[0] + Math.abs(r[1]) * bh[1] + Math.abs(r[2]) * bh[2] + pad;
        aabb[gi * 8 + k] = c - h;
        aabb[gi * 8 + 4 + k] = c + h;
        // Match store_sweep before the first predictor and on reset.
        // The renderer uses these tight endpoints in its camera frame.
        if (this.splitOrigins) {
          const base = 8 * scn.numBodies + 12 * gi + k;
          const home = Math.fround(b.pos0[k]);
          aabb[base] = home;
          aabb[base + 4] = (c - home) - h;
          aabb[base + 8] = (c - home) + h;
        }
      }
    });
    this.device.queue.writeBuffer(this.bufWorldAabbs, 0, aabb);
  }

  // ---- Collision buffers and pipelines ----------------------------------------------------------------------------

  _initCollisionBuffers(overrideMaxPairs = 0, overrideMaxContacts = 0) {
    const dev = this.device;
    const scn = this.scenario;
    const N = Math.max(1, scn.numBodies);
    const maxBind = dev.limits.maxStorageBufferBindingSize ?? 134217728;

    // fine hash cell from the non-outlier dynamic bounding radii (outliers above 3x the median use coarser levels)
    const radii = scn.bodies.filter((b) => b.motion === 'dynamic').map((b) => b.boundingRadius).sort((a, b) => a - b);
    const medR = radii.length > 0 ? radii[Math.floor(radii.length * 0.5)] : 0.05;
    const small = radii.filter((r) => r <= 3.0 * medR);
    this.fineCellSize = Math.max(1.15 * 2.0 * (small.length > 0 ? small[small.length - 1] : medR), 1e-4);
    // bucket count (power of 2): buckets are chained, so any size is correct; this keeps chains short
    this.hashSize = Math.min(1 << 22, nextPow2(Math.max(1024, N * 4)));
    this.hashMask = this.hashSize - 1;

    // K_MAX = 8 witnesses per cached pair, so porous and multi-feature SDFs never starve
    this.kMax = 8;
    // Large rigid scenes address the previous step's contiguous witness rows
    // through the cache header. Only headers need hash-table overprovisioning.
    this.cacheStrideVec4 = this.multiLaneRigid ? 4 : 4 + 5 * this.kMax;
    const bufCap = Math.min(maxBind, dev.limits.maxBufferSize ?? maxBind, 2147483648);
    const headerBudget = this.multiLaneRigid ? bufCap / 4 : bufCap;
    const maxCacheSlotsByLimit = Math.floor(headerBudget / (this.cacheStrideVec4 * 16));
    const setsByLimit = Math.max(128, prevPow2(Math.floor(maxCacheSlotsByLimit / 8)));
    this.numCacheSets = Math.min(131072, nextPow2(Math.max(128, Math.ceil(N * 2.2))), setsByLimit);
    this.numCacheSlots = this.numCacheSets * 8;

    // Reserve one swept slot per pair and the minimum B&B record arena.
    const pairWords = bufCap / 4 - PAIR_WS_HEADER_U32 - this.numCacheSlots;
    this.maxPairsByLimit = Math.floor(Math.min(pairWords / 10, (pairWords - this.maxSwept) / 9,
      (bufCap / 16 - 28 * 2048 - 4 * 1024) / 2));
    const pairsDefault = Math.max(4096, N * (N > 8000 ? 14 : 24));
    this.maxPairs = Math.min(this.maxPairsByLimit, overrideMaxPairs > 0 ? overrideMaxPairs : pairsDefault);
    const cacheBytes = this.numCacheSlots * this.cacheStrideVec4 * 16;
    const maxCached = this.multiLaneRigid ? Math.floor((bufCap - cacheBytes) / 144) : 0;
    const hotBytes = this.multiLaneRigid ? RIGID_STRIDE * 16 : 80;
    // The uncached suffix has a separate 64-byte binding.
    this.maxContactsByLimit = Math.min(Math.floor(bufCap / hotBytes), maxCached + Math.floor(bufCap / 64));
    const contactsDefault = Math.max(16384, N * (N > 8000 ? 20 : 40));
    const contactsWant = overrideMaxContacts > 0 ? overrideMaxContacts : contactsDefault;
    this.maxContacts = Math.min(this.maxContactsByLimit, contactsWant);

    // B&B seed and activation records share bnb_scratch behind the per-pair scratch
    this.bnbSeedOffsetVec4 = 2 * this.maxPairs;
    const totalAvailVec4 = Math.max(4096, Math.floor(bufCap / 16) - this.bnbSeedOffsetVec4);
    if (!scn.bodies.some((b) => b.m > 0)) {
      const seedsPerPair = N > 8000 ? 5 : 8;
      // size-based defaults, raised to what a step was seen to need (_bnbActWant/_bnbSeedWant) within the buffer limit
      const actDefault = Math.min(this.maxPairs, 1048576, Math.max(2048, Math.floor((totalAvailVec4 * 0.55) / 28)));
      const seedWant = Math.min(this._bnbSeedWant, Math.floor((totalAvailVec4 * 0.45) / 4));
      const actRoom = Math.max(2048, Math.floor((totalAvailVec4 - 4 * Math.max(1024, seedWant)) / 28));
      this.maxBnbAct = Math.min(actRoom, Math.max(actDefault, Math.min(this._bnbActWant, this.maxPairs)));
      const remForSeeds = Math.max(1024, Math.floor((totalAvailVec4 - 28 * this.maxBnbAct) / 4));
      this.maxBnbSeeds = Math.min(remForSeeds, Math.max(Math.min(4000000, this.maxPairs * seedsPerPair), seedWant));
    } else {
      this.maxBnbAct = 0;
      const seedRoom = Math.max(1024, Math.floor(totalAvailVec4 / 4));
      this.maxBnbSeeds = Math.min(seedRoom, Math.max(Math.min(8000000, this.maxPairs * 10), this._bnbSeedWant));
    }
    this.bnbCtxOffsetVec4 = this.bnbSeedOffsetVec4 + 4 * this.maxBnbSeeds;

    this.polishOffsetU32 = PAIR_WS_HEADER_U32 + 2 * this.maxPairs;
    this.bnbOffsetU32 = this.polishOffsetU32 + 3 * this.maxPairs;
    this.stampOffsetU32 = this.bnbOffsetU32 + 4 * this.maxPairs;
    this.sweptOffsetU32 = this.stampOffsetU32 + this.numCacheSlots;

    // no_collide pairs: open-addressed hash table [mask, count, (lo, hi) slots...]
    const excl = Array.from(scn.noCollidePairs).map((k) => k.split(':').map(Number));
    let noCollide = new Uint32Array([0, 0, 0xffffffff, 0xffffffff]);
    if (excl.length > 0) {
      const mask = nextPow2(Math.max(16, excl.length * 4)) - 1;
      noCollide = new Uint32Array((2 + mask) * 2).fill(0xffffffff);
      noCollide.set([mask, excl.length]);
      for (const [lo, hi] of excl) {
        let slot = (((Math.imul(lo, 2654435761) >>> 0) ^ (Math.imul(hi, 2246822519) >>> 0)) >>> 0) & mask;
        while (noCollide[(1 + slot) * 2] !== 0xffffffff) slot = (slot + 1) & mask;
        noCollide.set([lo, hi], (1 + slot) * 2);
      }
    }

    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const SC = S | GPUBufferUsage.COPY_SRC;
    this.bufNoCollide = this._buf('no_collide_table', Math.max(64, noCollide.byteLength), S, noCollide);
    this.bufHashHead = this._buf('hash_head', this.hashSize * 4, S);
    this.bufBodyGrid = this._buf('body_grid', (N * 2 + this.maxGiants) * 16, S);
    this.bufPairWs = this._buf('pair_ws', Math.max(64, (this.sweptOffsetU32 + this.maxSwept) * 4), SC);
    // zeroed cache entries never match a pair (header 0,0) and their stamp 0 is always stale: no upload needed
    // A short cache on a small adapter only costs warm starts. An uncached
    // pair goes through full search again, retaining all current contacts.
    // Rigid witnesses stay where the narrowphase creates them. Alternate
    // the two 64-byte geometry banks, then update the one 16-byte dual
    // bank after all old witnesses have been consumed. Only an uncached
    // suffix needs separate cold storage.
    this.cacheRows = Math.min(this.maxContacts, maxCached);
    this.bufPairCache = this._buf('pair_cache', cacheBytes + this.cacheRows * 144, SC);
    this.bufContactsHot = this._buf('contacts_hot', Math.max(80, this.maxContacts * hotBytes), SC);
    this.bufContactsCold = this._buf('contacts_cold', Math.max(64, (this.maxContacts - this.cacheRows) * 64), SC);
    this.bufBnbScratch = this._buf('bnb_scratch', Math.max(64, (this.bnbCtxOffsetVec4 + 28 * this.maxBnbAct) * 16), S);
    // 40 indirect slots: 0..3 narrowphase/contacts, 4..35 colour buckets, 36..39 seeds/emit/swept/manifolds
    this.bufIndirect = this._buf('indirect_args', 40 * 16, GPUBufferUsage.INDIRECT | S);
  }

  _buildCollisionPipelines() {
    const scn = this.scenario;
    const broad = this._layout('broadphase_bgl', 'Urrrssss');
    // A modest deformable pile benefits from a full group of lanes
    // per pair. In large rigid batches, adjacent lanes read adjacent
    // material witnesses. Use two so short manifolds fill the group.
    const spread = this.dampedElastic && scn.numDynamic >= this.lanes && scn.numDynamic <= 256;
    const paired = this.multiLaneRigid && scn.numDynamic > 1024;
    const polishCap = Math.min(this.kMax, this.lanes, paired ? 2 : this.lanes);
    const polishLanes = prevPow2(Math.min(polishCap, this.options?.polishLanes ?? polishCap));
    // Rigid batches match up to eight old loads in selection order. One
    // lane owns the whole mask, even on a short final search queue.
    const emitLanes = this.multiLaneRigid ? 1 : prevPow2(Math.min(16, this.lanes, this.options?.emitLanes ?? this.lanes));
    this.polishWidth = spread || paired ? polishLanes : 1;
    this.emitWidth = spread ? Math.min(this.kMax, emitLanes) : 1;
    const broadCode = buildBroadphaseWgsl({
      splitOrigins: this.splitOrigins,
      bodyLayout: this.bodyLayout,
      polishWidth: this.polishWidth, emitWidth: this.emitWidth,
      maxSwept: this.maxSwept, maxGiants: this.maxGiants, subgroups: this.lanes > 1,
      groupPairs: this.multiLaneRigid && this.scenario.numDynamic > 1024,
    });
    const broadMod = this._module('broadphase_module', broadCode);
    this._pipes(broadMod, [broad], [
      'clear_broadphase', 'insert_spatial_hash', 'query_spatial_hash', 'prepare_narrow_pass1_indirect',
      'prepare_narrow_pass23_indirect', 'prepare_narrow_bnb_seeds_indirect', 'prepare_contact_indirect',
    ]);

    // Narrow contacts can be the only way a joint transmits a moment.
    // Keep the full search and polish tolerances for mechanisms even
    // when the population also includes a large collection of free bodies.
    // An applied load can move a witness through a crease in an
    // otherwise resting assembly. Keep the full refinement budget
    // under load, independent of the number of inactive neighbours.
    const largeScene = scn.numDynamic > 256 && !scn.joints.length && !scn.forces.length;
    const cfg = {
      splitOrigins: this.splitOrigins, bodyLayout: this.bodyLayout,
      kMax: this.kMax, cacheStrideVec4: this.cacheStrideVec4, cacheRows: this.cacheRows, polishOffsetU32: this.polishOffsetU32,
      laneWidth: this.lanes, polishLanes, emitLanes, polishWidth: this.polishWidth, emitWidth: this.emitWidth,
      bnbOffsetU32: this.bnbOffsetU32, stampOffsetU32: this.stampOffsetU32, sweptOffsetU32: this.sweptOffsetU32,
      maxSwept: this.maxSwept, numCacheSets: this.numCacheSets, bnbSeedOffsetVec4: this.bnbSeedOffsetVec4,
      bnbCtxOffsetVec4: this.bnbCtxOffsetVec4, maxBnbAct: this.maxBnbAct, bbCap: largeScene ? 224 : 512,
      hasModes: scn.bodies.some((b) => b.m > 0), largeScene, multiLaneRigid: this.multiLaneRigid,
      hasDiagonalScale: scn.bodies.some(b => b.map.expIdx.length > 0),
      worldHinges: this.worldHinges, mixedHinges: this.mixedHinges,
      dampedElastic: this.dampedElastic, spreadContacts: this.spreadContacts,
      undampedElastic: scn.bodies.some(b => b.deformArchId >= 0 && b.lameG > 0 && !b.drivenMask &&
        b.coordSprings.every(s => !s.d)),
      diagonalContacts: this.diagonalContacts, freeSliding: this.freeSliding,
      drivenBoundary: this.drivenBoundary, smallRigid: this.smallRigid,
      hasParametricShapes: scn.shapeRegistry.shapes.some((shape) => shape.parametric),
      hasFreeParam: Boolean(scn.hasFreeParam), bnbGrid: this.maxPairs <= this._directMax() ? (this.options?.bnbGrid ?? BNB_DIRECT_GRID) : 0,
    };
    this.bnbGrid = cfg.bnbGrid;
    const sw = this.shapeWgsl;
    const mw = this.mapWgsl;
    const narrow = this._layout('narrowphase_bgl', 'Urrrrssss', true);
    const bnbSp = this._layout('narrow_bnb_sp_bgl', 'Urrrrsss', true);
    const emit = this._layout('narrow_bnb_emit_bgl', 'Urrrssssr');
    const mod = (name, code) => this._module(`narrow_${name}_module`, code);
    this._pipes(mod('pass12', buildNarrowphasePass12Wgsl(sw, mw, cfg)), [narrow], [
      'narrow_cull_and_classify', 'narrow_polish_carried',
    ]);
    this._pipes(mod('swept', buildNarrowphaseSweptWgsl(sw, mw, cfg)), [bnbSp], ['narrow_swept_guard']);
    // Small scenes add a 256-lane B&B search for steps with few queued pairs (same cell order as the 32 / 64-lane
    // search, so the same seeds); steps with more pairs keep the narrow search, which runs more pairs at once.
    const lim = this.device.limits;
    const wide = !this.multiLaneRigid && scn.numDynamic <= 256 && (this.options?.bnbWide ?? true) &&
      lim.maxComputeInvocationsPerWorkgroup >= 256 && lim.maxComputeWorkgroupSizeX >= 256;
    const split = wide ? { max: this.options?.bnbWideMax ?? BNB_WIDE_MAX_PAIRS } : undefined;
    // the narrow search takes the queue only above split.max pairs: a scene whose bodies cannot form that many pairs
    // never needs its dispatch
    this.bnbNarrowIdle = Boolean(split) && (scn.numBodies * (scn.numBodies - 1)) / 2 <= split.max;
    if (!cfg.hasModes || !this.bnbNarrowIdle) {
      this._pipes(mod('bnb_search', buildNarrowphaseBnbSearchWgsl(sw, mw, { ...cfg, bnbSplit: split })), [bnbSp], [
        !cfg.hasModes && 'narrow_bnb_setup', !this.bnbNarrowIdle && 'narrow_bnb_search',
      ]);
    }
    if (wide) {
      this._pipes(mod('bnb_search_wide', buildNarrowphaseBnbSearchWgsl(sw, mw, { ...cfg, wgBnb: 256, bnbSplit: { ...split, wide: true } })),
        [bnbSp], ['narrow_bnb_search_wide']);
    }
    this._pipes(mod('bnb_polish', buildNarrowphaseBnbPolishWgsl(sw, mw, cfg)), [bnbSp], ['narrow_bnb_polish']);
    this._pipes(mod('bnb_emit', buildNarrowphaseBnbEmitWgsl(mw, cfg)), [emit], ['narrow_bnb_emit']);

    const pose = [this.bufSimParams, this.bufPosesPred, this.bufPosesPrev, this.bufBodyStatic];
    this.bgBroad = this._group('broadphase_bg', broad, [
      this.bufSimParams, this.bufBodyStatic, this.bufWorldAabbs, this.bufNoCollide, this.bufHashHead, this.bufBodyGrid,
      this.bufPairWs, this.bufIndirect,
    ]);
    this.bgNarrow = this._group('narrowphase_bg', narrow, [
      ...pose, this.bufWorldAabbs, this.bufPairWs, this.bufPairCache, this.bufContactsHot, this.bufContactsCold,
    ], true);
    this.bgBnbSp = this._group('narrow_bnb_sp_bg', bnbSp, [
      ...pose, this.bufWorldAabbs, this.bufPairWs, this.bufPairCache, this.bufBnbScratch,
    ], true);
    this.bgBnbEmit = this._group('narrow_bnb_emit_bg', emit, [
      ...pose, this.bufPairWs, this.bufPairCache, this.bufContactsHot, this.bufContactsCold, this.bufBnbScratch,
    ]);
  }

  _clearPairCache() {
    const enc = this.device.createCommandEncoder({ label: 'clear_pair_cache' });
    enc.clearBuffer(this.bufPairCache);
    enc.clearBuffer(this.bufPairWs, 0, COUNTER_BYTES);
    enc.clearBuffer(this.bufPairWs, this.stampOffsetU32 * 4, this.numCacheSlots * 4);
    this.device.queue.submit([enc.finish()]);
  }

  // ---- Solver buffers and pipelines -------------------------------------------------------------------------------

  _initSolverBuffers() {
    const scn = this.scenario;
    const N = Math.max(1, scn.numBodies);
    const nj = Math.max(1, scn.joints.length);
    const ncc = Math.max(1, scn.coordCouplings.length);
    this.bodyStride = Math.ceil(Math.max(64, N) / 512) * 512;
    this.activeColors = scn.numDynamic <= 32 ? 8 : 18;
    // A dynamic body takes the lowest colour its neighbours (at most numDynamic - 1) leave free, so colours >=
    // numDynamic stay empty, and with numDynamic <= activeColors - 1 the overflow bucket does too: sweeps then dispatch
    // only the colours that can hold bodies (bit-identical to dispatching all of them).
    const fewBodies = !this.multiLaneRigid && scn.numDynamic <= this.activeColors - 1;
    this.solveColors = fewBodies ? Math.max(1, scn.numDynamic) : this.activeColors;
    this.numScanBlocks = this.bodyStride / 512;
    this.csrBaseU32 = adjacencyBase(this.bodyStride);
    this.maxAdjItems = 2 * this.maxContacts + 2 * nj + 4 * ncc + 256;
    this.colorListOffsetU32 = this.maxAdjItems;
    this.jointDualOffsetU32 = this.colorListOffsetU32 + this.bodyStride;
    this.couplingDualOffsetU32 = this.jointDualOffsetU32 + nj * 16;
    this.treeScratchOffsetU32 = this.couplingDualOffsetU32 + ncc * 2;
    const treeScratch = this.treeStorage.axisTrees ? N * AXIS_WORDS :
      Math.max(1, this.treeInfo.totalTreeNodes) * TREE_NODE_SCRATCH_U32;
    this.totalSolverWsU32 = this.csrBaseU32 + this.treeScratchOffsetU32 + treeScratch;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.cycStateU32 = this.totalSolverWsU32; // two words past the workspace: the fused solver's cycle-stop state
    this.bufSolverWs = this._buf('solver_ws', Math.max(256, (this.totalSolverWsU32 + 2) * 4), usage);

    this.fuseDual = this.multiLaneRigid && (this.options.mlFuseDual ?? true);
    this.refine = this.fuseDual && this.schedule.numDualIters > 1 && (this.options.mlRefine ?? true);
    this.finalDual = this.refine && !this.schedule.numPolishIters;
    // Allow comparisons with the workgroup reduction without changing
    // the subgroups used to find and polish the contact witnesses.
    this.rigidSubgroups = this.multiLaneRigid && this.lanes >= 8 && (this.options.mlSubgroups ?? true);
    this.rigidPhases = this.finalDual && this.rigidSubgroups ? ML_PHASES : null;
    // Keep the wider colour buckets on the full grid. Later colours
    // usually contain few bodies. Allow one extra grid-wide colour for
    // each doubling past 16k, then loop over the rest before overflow.
    const last = this.activeColors - 1;
    this.gridColors = this.rigidSubgroups
      ? Math.min(last, Math.max(8, Math.ceil(Math.log2(scn.numDynamic / 64)))) : last;
    // constant pass-parameter slots (no per-step writes): 0..31 colour c, 32..63 post sweep (256 | c), 64..95 rigid
    // post-stabilization (2048 | c), 96 dual update, 97 dual update with curved refresh, 98 joint dual init,
    // 99 single-workgroup solve (base, refresh and post flags), 104..135 multi-lane rigid colour c with the previous
    // iteration's dual update fused in (4096 | c), 136..167 post sweeps on the compact list or with the last dual,
    // 168..199 a refinement sweep and 200..231 a full sweep collecting the refinement flags.
    // 232..263 and 264..295 defer rigid pose writes in intermediate refinement and post sweeps.
    const passBuf = new ArrayBuffer((this.multiLaneRigid ? 296 : 232) * this.uniformStride);
    const slot = (s, ...v) => new Uint32Array(passBuf, s * this.uniformStride, 4).set(v);
    for (let c = 0; c < 32; c++) {
      slot(c, c);
      slot(32 + c, 256 | c);
      slot(64 + c, 2048 | c);
      slot(104 + c, 4096 | c);
      slot(136 + c, (this.finalDual ? ML_PHASES[136].flags : 4096 | 2048) | c);
      slot(168 + c, ML_PHASES[168].flags | c);
      slot(200 + c, ML_PHASES[200].flags | c);
      if (this.multiLaneRigid) {
        slot(232 + c, ML_PHASES[232].flags | c);
        slot(264 + c, ML_PHASES[264].flags | c);
      }
    }
    slot(97, 512);
    slot(98, 1024);
    slot(99, 0, 512, 256);
    // Mixed bearings can reuse the 4096 colour slots for a second
    // round. The compact rigid solver never includes a joint.
    slot(100, 4096);
    slot(101, 4096 | 512);
    const uniform = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.bufPassParams = this._buf('solver_pass_params', passBuf.byteLength, uniform, passBuf);
  }

  _clearSolverDuals() {
    const len = Math.max(1, this.scenario.joints.length) * 16 + Math.max(1, this.scenario.coordCouplings.length) * 2;
    const off = (this.csrBaseU32 + this.jointDualOffsetU32) * 4;
    this.device.queue.writeBuffer(this.bufSolverWs, off, new Uint32Array(len));
  }

  _buildSolverPipelines() {
    const scn = this.scenario;
    const ml = this.multiLaneRigid;
    const hasJC = scn.joints.length > 0 || scn.coordCouplings.length > 0;
    // An unordered pair needs a dynamic endpoint, at most eight contact
    // rows and at most 16 seeds. Skip both fault guards when every queue
    // is large enough for the complete graph.
    const d = scn.numDynamic;
    const pairs = d * (scn.numBodies - d) + d * (d - 1) / 2;
    this.canOverflow = pairs > this.maxPairs || pairs * this.kMax > this.maxContacts ||
      pairs > this.maxSwept || scn.numBodies > this.maxGiants ||
      (this.maxBnbAct > 0 && pairs > this.maxBnbAct) || pairs * 16 > this.maxBnbSeeds;
    if (this.canOverflow) {
      const persistent = scn.numBodies + this.treeScratchOffsetU32 - this.jointDualOffsetU32;
      this.bufSavedVels ??= this._storage('saved_vels', this.bufVelsCurr.size);
      this.bufSavedWs ??= this._storage('saved_ws', persistent * 4);
      const layout = this._layout('replay', 'Urrsssss');
      this.bgReplay = this._group('replay', layout, [
        this.bufSimParams, this.bufPairWs, this.bufPosesPrev, this.bufPosesCurr, this.bufVelsCurr,
        this.bufSolverWs, this.bufSavedVels, this.bufSavedWs,
      ]);
      this._pipes(this._module('replay', buildReplayWgsl(this)), [layout], ['save_failed_step', 'restore_failed_step']);
    }
    const bglPass = this._layout('pass_params_bgl', 'U');
    this.bgPassParams = this._group('pass_params_bg', bglPass, [this.bufPassParams]);

    // CSR adjacency, prefix scan, persistent graph colouring, colour bucket compaction
    const elasticContacts = scn.bodies.some((b) => b.motion === 'dynamic' && b.lameG > 0 &&
      (((1 << b.m) - 1) & ~(b.drivenMask | b.masslessFreeMask)) !== 0);
    const seedLayers = ml && d > 32768 && Math.hypot(...scn.gravity) >= 1e-4;
    const color = this._layout('coloring_bgl', elasticContacts ? 'Ursrrsrs' : seedLayers ? 'Urrrrsr' : 'Urrrrs');
    const indirectOut = this._layout('indirect_out_bgl', 's');
    // One scan block fits in a workgroup. On small graphs use the
    // same workgroup for both scatters and all the colouring rounds.
    // Larger graphs keep parallel scatters. The initial cutoffs were
    // measured over 2 to 453 bodies and up to 4000 rows.
    //  - adjacency_small and energy_small were never slower than the dispatches they replace;
    //  - colour_small (every round over ceil(bodies / 256) bodies per thread) was faster up to 325 bodies, equal at
    //    389 and slower at 453;
    //  - island_small (every contact row hooked from the one workgroup) was faster or equal on every scene of up to
    //    128 bodies (up to 540 rows) and two to three times slower than its dispatches from 1200 rows in piles and
    //    drapes of 260 bodies and more. The limit is on bodies, not on the polled row count: that count is only as
    //    fresh as the host's last yield to the event loop, and a loop that never yields would never switch.
    this.smallBook = this.bodyStride === 512 && (this.options?.smallBook ?? true);
    this.smallColour = this.smallBook && scn.numBodies <= 384;
    this.smallIsland = this.smallBook && scn.numBodies <= 128;
    this.fusedGraph = this.smallIsland && !ml;
    // A passive rigid body with only fixed neighbours has one colour
    // and one island. Its index can be anywhere in the body table.
    // Frictionless walls can leave translations free along their plane.
    this.singleRigid = this.fusedGraph && this.smallRigid && scn.numDynamic === 1 && !this.freeSliding &&
      scn.bodies.every(b => !b.program && !b.kinematic) ? scn.dynamicInScenarioOrder[0].gpuIndex : null;
    // The single-workgroup kernels are built in modules of their own, so every kernel that keeps its own dispatch has
    // the text, and with it the compiled code, of a scene without them.
    // Both graph paths clear the header before counting contact rows.
    // Use the same support classification and solve on either path.
    this.supportFlags = this.smallRigid && scn.numBodies <= 64;
    const modalRows = scn.bodies.some(b => b.m > 0);
    const colourCfg = {
      supportFlags: this.supportFlags,
      bodyLayout: this.bodyLayout,
      jointOffsetVec4: this.jointOffsetVec4, couplingOffsetVec4: this.couplingOffsetVec4, bodyStride: this.bodyStride,
      csrBaseU32: this.csrBaseU32, maxAdjItems: this.maxAdjItems, colorListOffsetU32: this.colorListOffsetU32,
      activeColors: this.activeColors, multiLaneRigid: ml, hasModes: modalRows,
      lanes: this.solverLanes, elasticContacts, ballChains: this.treeStorage.ballChains, smallRigid: this.smallRigid,
      // Keep short modal lists in neighbour order. Even small roundoff
      // in pressure sums can change the next impact on a moving surface.
      // A key holds nine ID bits. Reserve the high two for the row kind
      // on graphs that also carry joints or coordinate couplings.
      hasJointRows: hasJC,
      orderedContacts: hasJC ? modalRows && scn.numBodies <= 128 :
        scn.numBodies <= 512 && (modalRows ||
          ((this.smallRigid || (!ml && this.contactsOnly && scn.forces.length > 0)) && scn.numBodies > 2)),
      seedLayers,
      mixedHinges: this.mixedHinges, groupColors: this.rigidSubgroups && scn.numDynamic > 1024,
    };
    if (!this.fusedGraph) {
      const colorMod = this._module('coloring_module', buildColoringWgsl(colourCfg));
      const colorPasses = ['scatter_adjacency_contacts', hasJC && 'scatter_adjacency_joints', 'scatter_color_buckets',
        ml && 'compact_refinements'];
      if (!this.smallBook) colorPasses.push('clear_adjacency', 'count_adjacency_contacts', hasJC && 'count_adjacency_joints',
        'prefix_scan_blocks', 'prefix_scan_top', 'prefix_scan_add');
      if (!this.smallColour) {
        colorPasses.push('color_round_eval', !ml && 'color_round_commit', 'count_color_buckets');
        this._pipes(colorMod, [color, bglPass, indirectOut], ['prepare_color_offsets_and_indirect']);
      }
      this._pipes(colorMod, [color, bglPass], colorPasses);
    }
    if (this.smallBook) {
      const subgroupScan = this.fusedGraph && this.solverLanes > 1 && scn.numBodies <= this.solverLanes;
      const smallMod = this._module('coloring_small_module', buildColoringWgsl({
        ...colourCfg, smallBook: true, fusedGraph: this.fusedGraph, subgroupScan, bodyCount: scn.numBodies,
        singleRigid: this.singleRigid,
      }));
      this._pipes(smallMod, [color, bglPass], this.fusedGraph
        ? ['adjacency_and_colour'] : ['adjacency_small', this.smallColour && 'colour_small']);
    }

    // Coloured primal AVBD, curved SDF refresh and dual update. Small scenes on the general path run the whole
    // dual/polish loop and the post loop as two single-workgroup dispatches, with the same functions, order and uniform
    // reads as the per-colour dispatches and the articulated-tree solve (chainmail 8.3 -> 3.8 ms per step).
    const sch = this.schedule;
    const nTrees = this.treeInfo.numTrees;
    const treeCfg = {
      bodyLayout: this.bodyLayout,
      treeHeaderOffsetVec4: this.treeHeaderOffsetVec4, treeNodeOffsetVec4: this.treeNodeOffsetVec4,
      jointDualAbsU32: this.csrBaseU32 + this.jointDualOffsetU32, treeScratchAbsU32: this.csrBaseU32 + this.treeScratchOffsetU32,
      maxTreeNodes: this.treeInfo.maxTreeNodes, ballChains: this.treeStorage.ballChains,
      axisTrees: this.treeStorage.axisTrees, maxDepth: this.treeInfo.maxDepth,
      wgStorageBytes: this.treeWgBytes,
    };
    const cycLoop = Math.max(sch.numPolishIters >= 3 ? sch.numPolishIters : 0, nTrees === 0 && sch.numPostIters >= 3 ? sch.numPostIters : 0);
    const sweepBytes = this.treeStorage.bytes + (this.mixedSupport ? 6144 : 1024);
    const cycK = Math.min(this.options?.cycK ?? 8, Math.max(2, cycLoop >> 1) * (cycLoop >= 3 ? 1 : 0),
      Math.floor((this.device.limits.maxComputeWorkgroupStorageSize - Math.max(8192, sweepBytes)) /
        (48 * Math.max(1, scn.numBodies))));
    // Even a few deforming bodies can have dozens of incident rows each.
    // Size the elastic workgroup by the lanes needed for the reductions.
    // Tree projections use their own 64-lane scratch layout.
    const limits = this.device.limits;
    const wideSolve = !nTrees && this.dampedElastic && this.solverLanes > 1 && scn.numDynamic * this.solverLanes > 64 &&
      Math.min(limits.maxComputeInvocationsPerWorkgroup, limits.maxComputeWorkgroupSizeX) >= 256;
    this.fuseSmall = !ml
      && scn.numDynamic <= (this.options?.fuseMax ?? (this.solverLanes > 1 ? FUSE_MAX_DYNAMIC : FUSE_MAX_DYNAMIC_ONE_LANE))
      ? {
          width: wideSolve ? 256 : 64,
          singleRigid: this.singleRigid,
          numDual: sch.numDualIters, numPolish: sch.numPolishIters, numPost: sch.numPostIters,
          contactsOnly: this.contactsOnly,
          solveColors: this.solveColors, refreshAt: sch.refreshAt ?? 1, jointDual: Boolean(this.hasDualJointUpdates),
          jointThreads: Math.max(scn.joints.length, scn.coordCouplings.length), trees: nTrees,
          // exact early stop of repeated polish / post sweeps: only for a loop of 3 or more sweeps (the post loop only
          // without trees, whose solve moves poses after the sweep). It keeps the poses after the last cycK sweeps
          // (48 bytes of workgroup storage per body each) and so finds repeats of period up to cycK: as many as fit,
          // at most 8 and at most half the longest loop (a longer period is found too late to save much).
          cycleStop: cycK >= 2 && (this.options?.cycleStop ?? true), cycK,
          nb: Math.max(1, scn.numBodies), cycStateU32: this.cycStateU32, cycHold: this.options?.cycHold ?? 16, cycProbe: this.options?.cycProbe ?? 32,
        }
      : null;
    // The small post pass already visits the whole graph and has all
    // contact fields bound. Only the warm cache needs another binding.
    const bindings = 9 + Number(Boolean(this.bufSdfGrids));
    this.fusedWriteback = Boolean(this.fuseSmall && limits.maxStorageBuffersPerShaderStage >= bindings &&
      (this.options.fuseWriteback ?? true));
    // The small rigid solve has no joint or deformation tables. Reuse
    // that binding for the incoming velocity at a fixed support.
    this.fixedMotion = this.smallRigid && scn.bodies.some(b => b.motion === 'static');
    this.planarSupport = Boolean(this.fixedMotion && this.fuseSmall && scn.numBodies <= 64);
    const avbd = this._layout('avbd_bgl', 'Ussrrrsss' + (this.fusedWriteback ? 's' : ''), true);
    const solveMap = this.singleDampedMap ? scn.mapRegistry.emitWgsl({ selectPhi: true }) : this.mapWgsl;
    // The primal and both dual passes use the same dynamic gap.
    // Omit the extra gravity calculation when we already refresh
    // the patch repeatedly within a step.
    const shortTicks = this.gravityTicks > 1;
    const phases = this.rigidPhases ? Object.values(this.rigidPhases) : [{ entry: 'primal_body_sweep' }];
    this._pipes(this._module('avbd_module', buildAvbdWgsl(this.shapeWgsl, solveMap, {
      shortTicks, bodyLayout: this.bodyLayout,
      deformOffsetVec4: this.deformOffsetVec4, jointOffsetVec4: this.jointOffsetVec4, ...this.deformMax,
      couplingOffsetVec4: this.couplingOffsetVec4, localLinks: this.localLinks,
      bodyStride: this.bodyStride, csrBaseU32: this.csrBaseU32,
      maxAdjItems: this.maxAdjItems, colorListOffsetU32: this.colorListOffsetU32,
      jointDualOffsetU32: this.jointDualOffsetU32, couplingDualOffsetU32: this.couplingDualOffsetU32,
      splitOrigins: this.splitOrigins,
      activeColors: this.activeColors, mlGrid: ML_GRID, phases, hasDeform: scn.deformArchetypes.length > 0, hasJoints: hasJC,
      multiLaneRigid: ml, worldHinges: this.worldHinges, ballChains: this.treeStorage.ballChains, dampedElastic: this.dampedElastic,
      mixedHinges: this.mixedHinges,
      diagonalContacts: this.diagonalContacts, singleDampedMap: this.singleDampedMap, coarseStretch: this.coarseStretch,
      drivenBoundary: this.drivenBoundary, smallRigid: this.smallRigid, mixedSupport: this.mixedSupport,
      // For a detailed stationary field, a set of different normals
      // can constrain a single sliding direction. The packed solver
      // recovers material points only for the loaded body on the GPU.
      packedMotion: ml && scn.bodies.some(b =>
        b.motion === 'static' && (hasFineDetail(b) || b.lipschitz > 1)),
      hasBase: scn.numDynamic > 1 && scn.bodies.some(b => b.motion === 'static' && b.mu > 0),
      contactsOnly: this.contactsOnly, predictsFree: this.predictsFree,
      frictionless: scn.bodies.some(b => b.motion === 'dynamic' && b.mu === 0),
      freeSliding: this.freeSliding,
      fusedWriteback: this.fusedWriteback, kMax: this.kMax, cacheStrideVec4: this.cacheStrideVec4,
      staticWalls: this.planarSupport ? scn.bodies.filter(b => b.motion === 'static').map(b => b.gpuIndex) : [],
      exclusions: scn.noCollidePairs, layerProjection: this.planarSupport && scn.numDynamic > 1,
      supportFlags: this.supportFlags, fixedMotion: this.fixedMotion,
      planarSupport: this.planarSupport, enableCurvedRefresh: !ml, hasFreeParam: scn.hasFreeParam, fuse: this.fuseSmall,
      lanes: this.rigidSubgroups ? this.lanes : this.solverLanes,
      axisTrees: this.treeStorage.axisTrees, axisOnly: this.axisOnly,
      treeWgsl: this.fuseSmall && nTrees > 0 ? buildTreeSolveWgsl({ ...treeCfg, tl: 64, lanes: this.solverLanes }) :
        this.treeStorage.axisTrees ? axisBlocksWgsl(treeCfg) : '',
    })), [avbd, bglPass], [
      ...(this.fuseSmall ? [] : phases.map(p => p.entry)), ml && 'primal_overflow_sweep',
      ml && 'init_avbd_link', ml && 'init_avbd_impact',
      !this.fuseSmall && 'dual_update_contacts',
      this.fuseSmall && 'solve_small_iterations', this.fuseSmall && !this.smallRigid && 'solve_small_post',
      hasJC && !this.fuseSmall && 'init_or_update_joints_dual',
    ]);

    // warm-start writeback of converged multipliers and stick anchors to the pair cache
    if (!this.fusedWriteback) {
      const wb = this._layout('writeback_bgl', this.finalDual ? 'Urrsrsr' : 'Urrrrsr');
      this._pipes(this._module('writeback_cache_module', buildWritebackCacheWgsl(this.mapWgsl, {
        shortTicks, bodyLayout: this.bodyLayout,
        kMax: this.kMax, cacheStrideVec4: this.cacheStrideVec4, cacheRows: this.cacheRows, multiLaneRigid: ml, finalDual: this.finalDual,
        dampedElastic: this.dampedElastic,
      })), [wb], ['writeback_pair_cache']);
      this.bgWriteback = this._group('writeback_bg', wb, [
        this.bufSimParams, this.finalDual ? this.bufBodyStep : this.bufPosesCurr, this.bufBodyStatic, this.bufContactsHot, this.bufContactsCold,
        this.bufPairCache, this.bufSolverWs,
      ]);
    }

    // articulated-tree bilateral KKT solve
    let tree = null;
    if (nTrees > 0 && !this.fuseSmall) {
      tree = this._layout('joints_tree_bgl', 'Usrrsr');
      this._pipes(this._module('joints_tree_module', buildJointsTreeWgsl(this.mapWgsl, {
        ...treeCfg, jointOffsetVec4: this.jointOffsetVec4,
      })), [tree, bglPass], ['solve_articulated_trees']);
    }

    // free-island momentum projection and energy cap (wgsl_island.js): built once, the island buffer does not grow
    if (this.needsIslands && !this.bglIslandE) {
      const NS = Math.max(64, Math.ceil(scn.numBodies / 64) * 64);
      const islandCfg = {
        bodyLayout: this.bodyLayout, postBeforeIslands: Boolean(this.smallRigid && this.fuseSmall),
        jointOffsetVec4: this.jointOffsetVec4, couplingOffsetVec4: this.couplingOffsetVec4, hotStride: ml ? RIGID_STRIDE : 5,
        islandStride: NS, rigidRecovery: this.rigidRecovery, multiLaneRigid: ml, freeSliding: this.freeSliding,
      };
      if (this.singleRigid == null) {
        const words = islandWordsPerBody(this.rigidRecovery, this.freeSliding);
        this.bufIsland = this._buf('island_ws', words * NS * 4, GPUBufferUsage.STORAGE);
        this.bglIsland = this._layout('island_bgl', islandCfg.postBeforeIslands ? 'Urrrsssrr' : 'Urrrrssrr' + (ml ? 's' : ''));
        if (this.smallIsland) {
          const mod = this._module('island_small_module', buildIslandWgsl({ ...islandCfg, small: true }));
          this._pipes(mod, [this.bglIsland], ['island_small']);
        } else {
          this._pipes(this._module('island_module', buildIslandWgsl(islandCfg)), [this.bglIsland], [
            'island_init', 'island_hook_contacts', hasJC && 'island_hook_joints', 'island_flatten', 'island_sum', 'island_apply',
          ]);
        }
      }
      const energyLayout = this.singleRigid != null ? 'Ursrsrrr' : this.rigidRecovery ? 'Ursrsrsr' : 'Urrrsrs';
      this.bglIslandE = this._layout('island_energy_bgl', energyLayout);
      const energyMod = this._module('island_energy_module', buildIslandEnergyWgsl({
        ...islandCfg, small: this.smallBook, singleRigid: this.singleRigid, freePairs: this.freePairs,
      }));
      this._pipes(energyMod, [this.bglIslandE], this.smallBook ? ['energy_small'] : ['energy_max', 'energy_sum', 'energy_apply', ...(this.freePairs ? ['energy_pairs'] : [])]);
    }

    this.bgColor = this._group('coloring_bg', color, [
      this.bufSimParams, this.bufBodyStatic, this.bufContactsHot, this.bufSceneTables, this.bufPairWs, this.bufSolverWs,
      ...(elasticContacts ? [this.bufPosesPred, this.bufContactsCold] : []),
      ...(seedLayers ? [this.bufPosesPrev] : []),
    ]);
    this.bgIndirectOut = this._group('indirect_out_bg', indirectOut, [this.bufIndirect]);
    if (this.needsIslands) {
      if (this.singleRigid == null) this.bgIsland = this._group('island_bg', this.bglIsland, [
        this.bufSimParams, this.bufBodyStatic, ml ? this.bufPairWs : this.bufContactsHot, this.bufSceneTables, this.bufPosesPred,
        this.bufPosesCurr, this.bufIsland, this.bufSolverWs, this.bufVelsPred, ...(ml ? [this.bufBodyStep] : []),
      ]);
      this.bgIslandE = this._group('island_energy_bg', this.bglIslandE, [
        this.bufSimParams, this.bufBodyStatic, this.bufPosesCurr, this.bufPosesPred, this.bufVelsCurr, this.bufVelsPred,
        this.singleRigid != null ? this.bufSolverWs : this.bufIsland, ...(this.rigidRecovery ? [this.bufPosesPrev] : []),
      ]);
    }
    this.bgAvbd = this._group('avbd_bg', avbd, [
      this.bufSimParams, this.bufPosesCurr, this.bufPosesPred, this.bufPosesPrev, this.bufBodyStatic,
      ml || this.fixedMotion ? this.bufVelsPred : this.bufSceneTables, this.bufContactsHot, ml ? this.bufBodyStep : this.bufContactsCold,
      this.bufSolverWs, ...(this.fusedWriteback ? [this.bufPairCache] : []),
    ], true);
    if (tree) {
      this.bgTree = this._group('joints_tree_bg', tree, [
        this.bufSimParams, this.bufPosesCurr, this.bufBodyStatic, this.bufSceneTables, this.bufSolverWs,
        this.bufPosesPrev,
      ]);
    }
  }

  // ---- Capacity growth --------------------------------------------------------------------------------------------

  _writeStepUniform(slot, stepIdx) {
    const scn = this.scenario;
    const o = slot * this.uniformStride;
    const dt = scn.dt / this.substeps;
    const s = this._uniformScratch;
    new Float32Array(s, o, 8).set([dt, 1.0 / dt, 1.0 / (dt * dt), stepIdx * dt, ...take(scn.gravity, 3), stepIdx]);
    new Uint32Array(s, o + 32, 8).set([
      scn.numBodies, scn.numDynamic, scn.forces.length, scn.joints.length,
      this.localLinks ? 0 : scn.coordCouplings.length, stepIdx,
      this.maxBnbSeeds, this.gravityTicks,
    ]);
    new Float32Array(s, o + 64, 4).set([this.fineCellSize, 1.0 / this.fineCellSize, 0.95, 0.99]);
    new Uint32Array(s, o + 80, 4).set([this.hashMask, this.maxPairs, this.maxContacts, this.numCacheSlots - 1]);
  }

  /**
   * Capacities a step was seen to need, from the counter header: a structure grows when its overflow bit is set or its
   * count passed `frac` of its capacity (frac = 1: at capacity). Returns null when nothing needs to grow.
   */
  _capacityWants(cnts, frac, prev = null) {
    const ov = cnts[COUNTER_OVERFLOW];
    const over = (count, cap) => (frac >= 1 ? count >= cap : count > Math.floor(cap * frac));
    const w = {};
    const pairsOf = (c) => Math.max(c[COUNTER_BROAD_PAIRS], c[COUNTER_POLISH_PAIRS], c[COUNTER_BNB_PAIRS]);
    // a count rising since the previous poll is extrapolated one poll ahead (at most 2x): the grown buffers arrive a
    // batch or two after the poll that asked for them
    const rate = prev ? Math.min(2, Math.max(1, pairsOf(cnts) / Math.max(1, pairsOf(prev)))) : 1;
    const nPairs = Math.ceil(rate * pairsOf(cnts));
    // The counters keep counting past a full buffer, so they are the step's demand: grow to 2.5x that, which leaves
    // room for the demand to more than double before the next poll sees it (16k mesh pile collapsing: 191k -> 395k
    // pairs in 12 steps), and at least 1.5x so a steadily growing count costs few rebuilds. Not more: the B&B records
    // share one buffer with the per-pair scratch, so pair capacity nobody uses is taken from them.
    const add = (key, bit, count, cap) => {
      const target = Math.ceil(Math.max(2.5 * count, 1.5 * cap));
      if ((ov & bit || over(count, cap)) && target > cap) w[key] = target;
    };
    add('pairs', OV_PAIRS, nPairs, this.maxPairs);
    // pairs past a full pair buffer produced no contacts, swept or B&B work: scale those counts by the pair demand
    const r = rate * (pairsOf(cnts) > this.maxPairs ? pairsOf(cnts) / Math.max(1, this.maxPairs) : 1);
    add('contacts', OV_CONTACTS, Math.ceil(r * cnts[COUNTER_CONTACTS]), this.maxContacts);
    add('swept', OV_SWEPT, Math.ceil(r * cnts[COUNTER_SWEPT_PAIRS]), this.maxSwept);
    if (this.maxBnbAct > 0) add('act', OV_BNB_ACT, Math.ceil(r * cnts[COUNTER_BNB_ACT]), this.maxBnbAct);
    add('seeds', OV_BNB_SEEDS, Math.ceil(r * cnts[COUNTER_BNB_SEEDS]), this.maxBnbSeeds);
    add('giants', OV_GIANTS, cnts[COUNTER_GIANT_BODIES], this.maxGiants);
    return Object.keys(w).length ? w : null;
  }

  _directMax() { return this.options?.directMaxItems ?? DIRECT_MAX_ITEMS; } // option: tests

  _growTo(want, retry = false) {
    const scn = this.scenario;
    const nextPairs = Math.min(this.maxPairsByLimit, Math.max(this.maxPairs, want.pairs ?? this.maxPairs));
    const nextContacts =
      Math.min(this.maxContactsByLimit, Math.max(this.maxContacts, want.contacts ?? this.maxContacts));
    // u32 words of pair_ws and vec4s of body_grid stay far below the 2 GiB binding limit for these two
    const sweptWant = Math.max(this.maxSwept, want.swept ?? 0);
    const nextSwept = Math.max(Math.min(sweptWant, Math.max(this.maxPairs, nextPairs)), nextPairs);
    const nextGiants = Math.min(Math.max(this.maxGiants, want.giants ?? 0), scn.numBodies + 1);
    // B&B records are sized inside _initCollisionBuffers from these wants; a want it could not meet is not retried
    const wantsBnb = (want.act ?? 0) > Math.max(this.maxBnbAct, this._bnbActWant) ||
      (want.seeds ?? 0) > Math.max(this.maxBnbSeeds, this._bnbSeedWant);
    const grows = nextPairs > this.maxPairs || nextContacts > this.maxContacts || nextSwept > this.maxSwept ||
      nextGiants > this.maxGiants || wantsBnb;
    if (!grows) {
      this._noteCapacityLimit(want);
      return false;
    }
    this.maxSwept = nextSwept;
    this.maxGiants = nextGiants;
    if (want.act) this._bnbActWant = Math.max(this._bnbActWant, want.act);
    if (want.seeds) this._bnbSeedWant = Math.max(this._bnbSeedWant, want.seeds);

    // carried over: the pair cache, the cache stamps in pair_ws (or every cached witness and warm start is dropped),
    // the persistent colours and the joint duals in solver_ws
    const old = {
      cache: this.bufPairCache, ws: this.bufPairWs, solver: this.bufSolverWs, stampOff: this.stampOffsetU32,
      slots: this.numCacheSlots, rows: this.cacheRows,
    };
    const oldColOff = (128 + 3 * this.bodyStride) * 4;
    const colBytes = this.bodyStride * 4;
    const oldDualOff = (this.csrBaseU32 + this.jointDualOffsetU32) * 4;
    const dualBytes = (Math.max(1, scn.joints.length) * 16 + Math.max(1, scn.coordCouplings.length) * 2) * 4;
    for (const b of [
      this.bufNoCollide, this.bufHashHead, this.bufBodyGrid, this.bufContactsHot, this.bufContactsCold,
      this.bufBnbScratch, this.bufIndirect, this.bufPassParams,
    ]) b.destroy();

    this._initCollisionBuffers(nextPairs, nextContacts);
    this._buildCollisionPipelines();
    this._initSolverBuffers();
    this._buildSolverPipelines();

    const enc = this.device.createCommandEncoder({ label: 'grow_buffers_copy' });
    // A failed narrowphase can have overwritten individual cache lines.
    // Restart those hints cold on replay. Proactive growth keeps them.
    if (!retry) {
      const headers = old.slots * this.cacheStrideVec4 * 16;
      enc.copyBufferToBuffer(old.cache, 0, this.bufPairCache, 0, headers);
      if (old.rows) {
        // Growth changes the bank offsets. Only the current bank can
        // be referenced by a live stamp on the next step.
        const bank = this._tick & 1;
        enc.copyBufferToBuffer(old.cache, headers + bank * 64 * old.rows, this.bufPairCache,
          headers + bank * 64 * this.cacheRows, 64 * old.rows);
        enc.copyBufferToBuffer(old.cache, headers + 128 * old.rows, this.bufPairCache,
          headers + 128 * this.cacheRows, 16 * old.rows);
      }
      const stampBytes = Math.min(old.slots, this.numCacheSlots) * 4;
      enc.copyBufferToBuffer(old.ws, old.stampOff * 4, this.bufPairWs, this.stampOffsetU32 * 4, stampBytes);
    }
    enc.copyBufferToBuffer(old.solver, oldColOff, this.bufSolverWs, (128 + 3 * this.bodyStride) * 4, colBytes);
    const dualOff = (this.csrBaseU32 + this.jointDualOffsetU32) * 4;
    enc.copyBufferToBuffer(old.solver, oldDualOff, this.bufSolverWs, dualOff, dualBytes);
    this.device.queue.submit([enc.finish()]);
    for (const b of [old.cache, old.solver, old.ws]) b.destroy();

    if (this.onBuffersRebuilt) this.onBuffersRebuilt();
    this._noteCapacityLimit(want);
    return true;
  }

  // Reaching a device limit is fine until demand actually exceeds it.
  _noteCapacityLimit(want) {
    const have = {
      pairs: this.maxPairs, contacts: this.maxContacts, swept: this.maxSwept, giants: this.maxGiants,
      act: this.maxBnbAct, seeds: this.maxBnbSeeds,
    };
    // wants are 2.5x the observed demand, or 1.5x the old capacity when that is larger (then nothing fell short)
    const names = Object.keys(want).filter((k) => want[k] && k in have && have[k] < want[k] / 2.5);
    if (!names.length) return;
    this.capacityLimited = names.sort().join(',');
  }

  // ---- Stepping ---------------------------------------------------------------------------------------------------

  // Cache generations, overflow checkpoints and timestamps count GPU
  // ticks. Public time, output frames and latency always count whole dt.
  get stepIndex() { return Math.floor(this._tick / this.substeps); }
  get simTime() { return this.stepIndex * this.scenario.dt; }

  get stepTimesMs() {
    if (this.substeps === 1) return this._tickTimesMs;
    const times = [];
    let sum = 0;
    for (let i = 0; i < this._tickTimesMs.length; ++i) {
      sum += this._tickTimesMs[i];
      if ((i + 1) % this.substeps === 0) {
        times.push(sum);
        sum = 0;
      }
    }
    return times;
  }

  /** Advance on the GPU. An output slot receives one snapshot per output interval in this batch. */
  async stepBatch(numSteps = 1, outputSlot = null) {
    const dev = this.device;
    const epoch = this._runEpoch;
    const scn = this.scenario;
    if (outputSlot !== null && (numSteps % scn.stepsPerFrame || numSteps > this.framesPerRead * scn.stepsPerFrame)) {
      throw new RangeError('Output batch must contain whole frames that fit one staging slot');
    }
    const P = this.P;
    const B = dispatch2DDims(scn.numBodies, WG_BODY);
    const hasJC = scn.joints.length > 0 || scn.coordCouplings.length > 0;
    const J = [Math.ceil(Math.max(scn.joints.length, scn.coordCouplings.length, 1) / 64)];
    const sch = this.schedule;
    const ml = this.multiLaneRigid;
    const nTrees = this.treeInfo.numTrees;
    const ONE = [1];
    // capacity-sized direct dispatch, or the indirect slot when the capacity is large (see DIRECT_MAX_ITEMS)
    const direct = (cap, slot) => (cap <= this._directMax() ? [Math.max(1, Math.ceil(cap / 64))] : slot);
    const PAIRS = (slot) => direct(this.maxPairs, slot);
    let CON; // one thread per contact (indirect slot 3); set per batch, after any capacity growth
    // General-path colour sweeps dispatch directly: a colour needs at most max(8192, its size) invocations
    // (colour_lanes), and an indirect dispatch costs ~9 us of CPU plus a validation dispatch on the GPU in Dawn.
    const colourDims = [Math.max(128, Math.ceil(scn.numDynamic / 64))];
    // The overflow bucket can contain adjacent bodies. Both solvers
    // visit it in one workgroup with a barrier between bodies.
    const colorArgs = (c) => c === this.activeColors - 1 ? ONE : ml ? [ML_GRID] : colourDims;

    const ticks = numSteps * this.substeps;
    const ticksPerFrame = scn.stepsPerFrame * this.substeps;
    let remaining = ticks;
    while (remaining > 0) {
      if (this._pendingGrow) {
        this._growTo(this._pendingGrow);
        this._pendingGrow = null;
      }
      CON = direct(this.maxContacts, 48);
      const edges = ml ? INDIRECT_MANIFOLD_SLOT * 16 : CON;
      const pairsDirect = this.maxPairs <= this._directMax();
      // Each unordered candidate has a dynamic endpoint. A search reserves at most 16
      // seeds including carried witnesses, even when the scratch buffer has spare room.
      const d = scn.numDynamic;
      const possiblePairs = Math.min(this.maxPairs, d * (scn.numBodies - d) + d * (d - 1) / 2);
      const contactGrid = (width, slot) => width === 1 ? PAIRS(slot)
        : pairsDirect ? dispatch2DDims(Math.max(1, possiblePairs) * width, 64) : slot;
      const polishGrid = contactGrid(this.polishWidth, 16);
      const emitGrid = contactGrid(this.emitWidth, INDIRECT_BNB_EMIT_SLOT * 16);
      const seeds = Math.min(this.maxBnbSeeds, possiblePairs * 16);
      const seedsDirect = seeds <= this._directMax();
      const directSwept = pairsDirect && this.bnbGrid && possiblePairs <= 32;
      const clearHash = dispatch2DDims(Math.max(16, this.hashSize), 256);
      // A query set holds 2048 timestamp pairs. Drain it before reusing any
      // slots so long trajectories include the late, contact-heavy steps too.
      if (this.hasTimestampQuery && this._recordedTimestampSteps === this.maxTimestampSteps) {
        await this._collectTimestamps();
        if (epoch !== this._runEpoch || this._destroyed) return;
      }
      const available = this.hasTimestampQuery ? this.maxTimestampSteps - this._recordedTimestampSteps : Infinity;
      const batch = Math.min(available, Math.floor(remaining / Math.ceil(remaining / this.maxBatchedSteps)));
      if (this._uniformRingCursor + batch > this.numUniformSlots) this._uniformRingCursor = 0;
      const ringBase = this._uniformRingCursor;
      this._uniformRingCursor = (ringBase + batch) % this.numUniformSlots;
      for (let s = 0; s < batch; s++) this._writeStepUniform(s, this._tick + s);
      const uniforms = new Uint8Array(this._uniformScratch, 0, batch * this.uniformStride);
      dev.queue.writeBuffer(this.bufSimParams, ringBase * this.uniformStride, uniforms);

      const tHost0 = performance.now();
      const encoder = dev.createCommandEncoder({ label: 'step_batch' });
      for (let s = 0; s < batch; s++) {
        const uOff = [(ringBase + s) * this.uniformStride];
        const ts = this.hasTimestampQuery ? this._recordedTimestampSteps++ : -1;
        const writes = { querySet: this.querySet, beginningOfPassWriteIndex: ts * 2, endOfPassWriteIndex: ts * 2 + 1 };
        const pass = encoder.beginComputePass(ts >= 0 ? { timestampWrites: writes } : {});
        // run(entry point, group 0, pass-parameter slot for group 1 or null, workgroups [x, y] or indirect-args offset)
        let g0 = null;
        let g1 = null;
        const run = (ep, group, slot, dims) => {
          pass.setPipeline(P[ep]);
          if (group !== g0) pass.setBindGroup(0, (g0 = group), uOff);
          if (slot !== null && slot !== g1) pass.setBindGroup(1, this.bgPassParams, [(g1 = slot) * this.uniformStride]);
          if (typeof dims === 'number') pass.dispatchWorkgroupsIndirect(this.bufIndirect, dims);
          else pass.dispatchWorkgroups(dims[0], dims[1] ?? 1, 1);
        };

        // 1. inertial predictor and swept world boxes; 2. spatial-hash broadphase
        run('predict_step', this.bgPredictor, null, B);
        run('clear_broadphase', this.bgBroad, null, clearHash);
        run('insert_spatial_hash', this.bgBroad, null, B);
        run('query_spatial_hash', this.bgBroad, null, B);
        // the prepare kernels only size indirect dispatches: skipped when the dispatch they size is a direct one
        if (!pairsDirect) run('prepare_narrow_pass1_indirect', this.bgBroad, null, ONE);
        // 3. narrowphase: Lipschitz cull, carried-witness polish, swept guard, branch-and-bound search, polish, emit
        run('narrow_cull_and_classify', this.bgNarrow, null, PAIRS(0));
        if (!directSwept) run('prepare_narrow_pass23_indirect', this.bgBroad, null, ONE);
        run('narrow_polish_carried', this.bgNarrow, null, polishGrid);
        run('narrow_swept_guard', this.bgBnbSp, null, directSwept ? [Math.max(1, possiblePairs)] : INDIRECT_SWEPT_SLOT * 16);
        if (P.narrow_bnb_setup) run('narrow_bnb_setup', this.bgBnbSp, null, PAIRS(INDIRECT_BNB_EMIT_SLOT * 16));
        if (P.narrow_bnb_search_wide) run('narrow_bnb_search_wide', this.bgBnbSp, null, this.bnbGrid ? [this.bnbGrid] : 32);
        if (!this.bnbNarrowIdle) run('narrow_bnb_search', this.bgBnbSp, null, this.bnbGrid ? [this.bnbGrid] : 32);
        if (!seedsDirect) run('prepare_narrow_bnb_seeds_indirect', this.bgBroad, null, ONE);
        run('narrow_bnb_polish', this.bgBnbSp, null, direct(seeds, INDIRECT_BNB_SEEDS_SLOT * 16));
        run('narrow_bnb_emit', this.bgBnbEmit, null, emitGrid);
        run('prepare_contact_indirect', this.bgBroad, null, ONE);
        if (this.canOverflow) run('save_failed_step', this.bgReplay, null, ONE);

        // 4. constraint adjacency (CSR), scan, persistent graph colouring, colour buckets
        // round 0 clears conflicts, then every round colours at least one remaining body: numDynamic + 1 rounds reach
        // the fixed point whenever the colour bound holds (later rounds would copy each colour onto itself)
        const step = this._tick + s;
        const rounds = Math.min(step === 0 ? 18 : 10, this.solveColors < this.activeColors ? scn.numDynamic + 1 : 18);
        if (this.fusedGraph) {
          run('adjacency_and_colour', this.bgColor, rounds, ONE);
        } else {
          if (this.smallBook) {
            run('adjacency_small', this.bgColor, 0, ONE);
          } else {
            run('clear_adjacency', this.bgColor, 0, B);
            run('count_adjacency_contacts', this.bgColor, 0, edges);
            if (hasJC) run('count_adjacency_joints', this.bgColor, 0, J);
            run('prefix_scan_blocks', this.bgColor, 0, [this.numScanBlocks]);
            run('prefix_scan_top', this.bgColor, 0, ONE);
            run('prefix_scan_add', this.bgColor, 0, [this.numScanBlocks]);
          }
          run('scatter_adjacency_contacts', this.bgColor, 0, ml ? edges : 48); // count-sized: atomic CSR order follows the grid
          if (hasJC) run('scatter_adjacency_joints', this.bgColor, 0, J);
          if (this.smallColour) {
            run('colour_small', this.bgColor, rounds, ONE); // pass-parameter slot r holds r: the number of rounds
          } else {
            // Rigid manifolds handle round zero during counting. The remaining
            // 17 or 9 rounds alternate buffers and finish in the colour array.
            for (let r = ml ? 1 : 0; r < rounds; r++) {
              run('color_round_eval', this.bgColor, r, B);
              if (!ml) run('color_round_commit', this.bgColor, r, B);
            }
            run('count_color_buckets', this.bgColor, 0, B);
            pass.setBindGroup(2, this.bgIndirectOut);
            run('prepare_color_offsets_and_indirect', this.bgColor, 0, ONE);
          }
          run('scatter_color_buckets', this.bgColor, 0, B);
        }

        // 5. coloured primal AVBD sweeps, articulated-tree projection, dual updates (with curved SDF refresh)
        if (ml) {
          run('init_avbd_link', this.bgAvbd, 0, B);
          run('init_avbd_impact', this.bgAvbd, 0, B);
        }
        if (hasJC && P.init_or_update_joints_dual) run('init_or_update_joints_dual', this.bgAvbd, 98, J);
        const sweep = (base) => {
          const cols = ml ? this.gridColors : this.solveColors;
          const ep = this.rigidPhases ? this.rigidPhases[base].entry : 'primal_body_sweep';
          for (let c = 0; c < cols; c++) run(ep, this.bgAvbd, base + c, colorArgs(c));
          if (ml) run('primal_overflow_sweep', this.bgAvbd, base + this.gridColors, ONE);
        };
        const { fuseDual, refine, finalDual } = this;
        if (this.fuseSmall) {
          run('solve_small_iterations', this.bgAvbd, 99, ONE);
        } else {
          // The first endpoint to move in each rigid sweep applies the previous sweep's dual.
          const rounds = this.mixedHinges ? 2 * sch.numDualIters : sch.numDualIters;
          for (let it = 0; it < rounds; it++) {
            const extra = it >= sch.numDualIters;
            const base = extra ? 104 : refine ? (it === 0 ? 200 : it + 1 < sch.numDualIters ? 232 : 168)
              : fuseDual && it > 0 ? 104 : 0;
            sweep(base);
            if (refine && it === 0) run('compact_refinements', this.bgColor, 0, B);
            if (nTrees > 0) run('solve_articulated_trees', this.bgTree, 0, [nTrees]);
            if (!fuseDual) {
              const refresh = !ml && (it & 1) === (sch.refreshAt ?? 1) && it + 1 < rounds;
              run('dual_update_contacts', this.bgAvbd, (extra ? 100 : 96) + Number(refresh), CON);
            }
            if (this.hasDualJointUpdates && P.init_or_update_joints_dual) {
              run('init_or_update_joints_dual', this.bgAvbd, 96, J);
            }
          }
          // fixed-multiplier polish sweeps settle the colour partitions onto the KKT balance
          for (let p = 0; p < sch.numPolishIters; p++) {
            sweep(fuseDual && p === 0 ? 104 : 0);
          }
          if (sch.numPolishIters > 0 && nTrees > 0) run('solve_articulated_trees', this.bgTree, 0, [nTrees]);
        }

        // Update every contact's final multiplier, including the ones
        // whose endpoints converged on the first sweep. The projection
        // changes poses only and can use the compact list afterwards.
        if (finalDual) run('writeback_pair_cache', this.bgWriteback, null, CON);

        // 5b. Free-island momentum projection before velocity recovery.
        if (this.needsIslands && this.singleRigid == null) {
          if (this.smallIsland) {
            run('island_small', this.bgIsland, null, ONE);
          } else {
            run('island_init', this.bgIsland, null, B);
            run('island_hook_contacts', this.bgIsland, null, edges);
            if (hasJC) run('island_hook_joints', this.bgIsland, null, J);
            for (const ep of ['island_flatten', 'island_sum', 'island_apply']) run(ep, this.bgIsland, null, B);
          }
        }
        if (ml) {
          // Momentum projection translates both endpoints equally on free
          // islands. Save the dynamic poses of the bodies that change so
          // velocity recovery never counts post corrections as impulses.
          for (let p = 0; p < sch.numPostIters; p++) {
            const base = finalDual ? (p + 1 < sch.numPostIters ? 264 : 136)
              : p === 0 && fuseDual && !sch.numPolishIters ? 136 : 64;
            sweep(base);
          }
        } else if (this.smallRigid) {
          // The single-workgroup solve already projected the poses.
          if (!this.fuseSmall) {
            for (let c = 0; c < this.solveColors; c++) run('primal_body_sweep', this.bgAvbd, 32 + c, colorArgs(c));
          }
        } else {
          run('recover_velocities', this.bgPredictor, null, B);
        }
        // 6. Recover rigid velocities and bound island kinetic energy.
        if (this.needsIslands) {
          if (this.smallBook) run('energy_small', this.bgIslandE, null, ONE);
          else {
            for (const ep of ['energy_max', 'energy_sum', 'energy_apply']) run(ep, this.bgIslandE, null, B);
            if (this.freePairs) run('energy_pairs', this.bgIslandE, null, B);
          }
        }

        // 7. The general path snapshots the dynamic poses after recovery
        // and runs the coupled (6+m)-DOF velocity-free projection.
        if (!this.rigidRecovery && this.fuseSmall) {
          run('solve_small_post', this.bgAvbd, 99, ONE);
        } else if (!this.rigidRecovery) {
          for (let p = 0; p < sch.numPostIters; p++) {
            run('snapshot_poses', this.bgPredictor, null, B);
            for (let c = 0; c < this.solveColors; c++) run('primal_body_sweep', this.bgAvbd, 32 + c, colorArgs(c));
            if (nTrees > 0) run('solve_articulated_trees', this.bgTree, 32, [nTrees]); // post: keeps the duals
          }
        }
        // 8. warm multipliers and stick anchors back to the pair cache
        if (!finalDual && !this.fusedWriteback) run('writeback_pair_cache', this.bgWriteback, null, CON);
        if (this.canOverflow) run('restore_failed_step', this.bgReplay, null, ONE);
        pass.end();
        const completed = ticks - remaining + s + 1;
        if (outputSlot !== null && completed > 0 && completed % ticksPerFrame === 0) {
          this._copyOutputFrame(encoder, outputSlot, completed / ticksPerFrame - 1);
        }
      }

      const pollStep = this._tick + batch;
      const elapsed = pollStep - this._lastPollStep;
      const final = pollStep === scn.totalSteps * this.substeps;
      const poll = !this._tick || elapsed >= 8 || final ||
        (this.hasTimestampQuery && available === batch);
      let rb = null;
      let slot = -1;
      if (poll) {
        const mapRead = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
        this._counterRing ??= this._ringBusy.map((_, k) => this._buf(`read_counters_${k}`, COUNTER_BYTES, mapRead));
        slot = this._ringBusy.indexOf(false);
        if (slot >= 0) {
          rb = this._counterRing[slot];
          encoder.copyBufferToBuffer(this.bufPairWs, 0, rb, 0, COUNTER_BYTES);
          this._ringBusy[slot] = true;
          this._lastPollStep = pollStep;
        }
      }
      dev.queue.submit([encoder.finish()]);
      const prev = this._lastPoll?.cnts;
      const counters = rb?.mapAsync(GPUMapMode.READ).then(() => {
        const cnts = new Uint32Array(rb.getMappedRange().slice(0));
        rb.unmap();
        if (epoch !== this._runEpoch || this._destroyed) return null;
        if (!this._lastPoll || this._lastPoll.step < pollStep) {
          this.lastActivePairs = cnts[COUNTER_POLISH_PAIRS] + cnts[COUNTER_BNB_PAIRS];
          this.lastActiveContacts = cnts[COUNTER_CONTACTS];
          this._lastPoll = { step: pollStep, cnts };
        }
        return cnts;
      }).finally(() => { this._ringBusy[slot] = false; });
      // The queue already orders the reset writes after the submitted
      // work. Do not record its latency, advance the clock, or enqueue
      // the remainder of this batch on top of the reset poses.
      let perStepMs;
      if (!this.hasTimestampQuery) {
        await dev.queue.onSubmittedWorkDone();
        perStepMs = (performance.now() - tHost0) / batch;
      } else if (remaining > batch && !counters) {
        await dev.queue.onSubmittedWorkDone();
      }

      const cnts = counters && this.canOverflow ? await counters : null;
      if (counters && !this.canOverflow) counters.catch(() => {});
      if (epoch !== this._runEpoch || this._destroyed) return;
      if (!this.hasTimestampQuery) {
        for (let s = 0; s < batch; s++) this._tickTimesMs.push(perStepMs);
      }
      if (cnts) {
        // One asynchronous poll per interval. Never release an output batch
        // with a partial solve, even when demand has fallen again by its end.
        if (cnts[FAULT_STEP]) {
          const start = cnts[FAULT_STEP] - 1;
          const missed = pollStep - start;
          this._tick = start;
          remaining += missed - batch;
          this._lastPollStep = start;
          this._lastPoll = null;
          // Discard only failed passes, even across a computeStats() call.
          const queries = Math.min(this._recordedTimestampSteps ?? 0, missed);
          if (queries) this._recordedTimestampSteps -= queries;
          this._tickTimesMs.length = Math.max(0, this._tickTimesMs.length - (missed - queries));
          const want = this._capacityWants(cnts.subarray(FAULT_COUNTERS), 1);
          if (!want || !this._growTo(want, true)) {
            throw new RangeError(`GPU queue capacity exceeded at step ${start}: ${this.capacityLimited || 'device limit'}`);
          }
          this.overflowReplays++;
          continue;
        }
        this._pendingGrow = this._capacityWants(cnts, 0.5, prev);
      }
      this._tick += batch;
      remaining -= batch;
    }
  }

  // ---- Readback and interaction -----------------------------------------------------------------------------------

  async _readBuffer(src, size, offset = 0) {
    const dev = this.device;
    const tmp = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(src, offset, tmp, 0, size);
    dev.queue.submit([enc.finish()]);
    await tmp.mapAsync(GPUMapMode.READ);
    const out = tmp.getMappedRange().slice(0);
    tmp.unmap();
    tmp.destroy();
    return out;
  }

  /** Diagnostic / test helper: the counters and the contact rows of the last step (never used while stepping). */
  async readActiveContacts() {
    await this.device.queue.onSubmittedWorkDone();
    const cnts = new Uint32Array(await this._readBuffer(this.bufPairWs, 64));
    const nCon = Math.min(cnts[COUNTER_CONTACTS], this.maxContacts);
    const counters = {
      broadPairs: cnts[COUNTER_BROAD_PAIRS], polishPairs: cnts[COUNTER_POLISH_PAIRS], bnbPairs: cnts[COUNTER_BNB_PAIRS],
      contacts: nCon, overflow: cnts[COUNTER_OVERFLOW], bnbAct: cnts[COUNTER_BNB_ACT],
      bnbSeeds: cnts[COUNTER_BNB_SEEDS], swept: cnts[COUNTER_SWEPT_PAIRS], giants: cnts[COUNTER_GIANT_BODIES],
    };
    if (nCon === 0) return { counters, contacts: [] };
    const { poses } = await this.readState();
    const ml = this.multiLaneRigid;
    const stride = ml ? RIGID_STRIDE * 4 : 20; // hot row, 32-bit words
    const hot = await this._readBuffer(this.bufContactsHot, nCon * stride * 4);
    const cached = Math.min(this.cacheRows, nCon);
    const cold = new Float32Array(nCon * 16);
    let dual;
    if (cached) {
      const headers = this.numCacheSlots * 64;
      const bank = headers + (this._tick & 1) * this.cacheRows * 64;
      cold.set(new Float32Array(await this._readBuffer(this.bufPairCache, cached * 64, bank)));
      if (this.finalDual) {
        dual = new Float32Array(await this._readBuffer(this.bufPairCache, cached * 16, headers + this.cacheRows * 128));
      }
    }
    if (nCon > cached) {
      cold.set(new Float32Array(await this._readBuffer(this.bufContactsCold, (nCon - cached) * 64)), cached * 16);
    }
    const hF = new Float32Array(hot);
    const hU = new Uint32Array(hot);
    const hH = new Uint16Array(hot);
    const f16 = (h) => {
      const s = h & 0x8000 ? -1 : 1;
      const e = (h >> 10) & 0x1f;
      const f = h & 0x03ff;
      if (e === 31) return f ? NaN : s * Infinity;
      return e === 0 ? s * Math.pow(2, -14) * (f / 1024) : s * Math.pow(2, e - 15) * (1 + f / 1024);
    };
    const contacts = [];
    for (let i = 0; i < nCon; i++) {
      const o = i * stride;
      const co = i * 16;
      if (hU[o] === 0 && hU[o + 1] === 0) continue;
      const packed = (hU[o] & 0x00800000) !== 0;
      const a = packed ? hU[o] & 0x007fffff : hU[o];
      const b = ml ? hU[o + 1] & 0x007fffff : hU[o + 1];
      const flags = packed ? (hU[o] >>> 24) & 0xdf : hU[o + 3];
      const gapRaw = ml ? hF[o + 5] : packed ? hF[o + 12] : hF[o + 15];
      const p = ml ? rigidPoint(hU, o) : hF.subarray(o + 4, o + 7);
      contacts.push({
        a, b, nameA: this.scenario.bodies[a].name, nameB: this.scenario.bodies[b].name, flags,
        sweptLocked: (flags & 1) !== 0,
        pWorld: [0, 1, 2].map((k) => poses[a * 16 + k] + p[k]),
        gapDyn: gapRaw + Math.abs(cold[co + 7]),
        normal: ml ? rigidNormal(hU[o + 6]) : [hF[o + 8], hF[o + 9], hF[o + 10]],
        mu: ml ? f16(hH[o * 2 + 6]) : hF[o + 11],
        gapRaw,
        XA: [cold[co], cold[co + 1], cold[co + 2]],
        XB: [cold[co + 4], cold[co + 5], cold[co + 6]],
        // The general layout keeps any equilibrium pressure in the
        // otherwise positive scale slot, separate from the warm dual.
        lamN: ml ? (dual && i < cached ? -Math.abs(dual[i * 4]) : hF[o + 8])
          : hF[o + 16] + Math.min(0, hF[o + 7]),
        penK: dual && i < cached ? Math.abs(dual[i * 4 + 1]) : hF[o + stride - 1],
        gRef: ml ? hF[o + 7] : null,
      });
    }
    return { counters, contacts };
  }

  _copyOutputFrame(encoder, slot, index) {
    const N = Math.max(1, this.scenario.numBodies);
    encoder.copyBufferToBuffer(this.bufPosesCurr, 0, this.bufReadPosesRing[slot & 1], index * N * 64, N * 64);
    encoder.copyBufferToBuffer(this.bufVelsCurr, 0, this.bufReadVelsRing[slot & 1], index * N * 48, N * 48);
  }

  enqueueReadState(slot = 0) {
    const encoder = this.device.createCommandEncoder({ label: 'read_output_frame' });
    this._copyOutputFrame(encoder, slot, 0);
    this.device.queue.submit([encoder.finish()]);
  }

  /** Call visit synchronously for each output frame. Its views expire when the slot is unmapped. */
  async visitOutputFrames(slot, count, visit) {
    if (!Number.isInteger(count) || count < 1 || count > this.framesPerRead) {
      throw new RangeError('Frame count must fit one staging slot');
    }
    const bufs = [this.bufReadPosesRing[slot & 1], this.bufReadVelsRing[slot & 1]];
    const N = Math.max(1, this.scenario.numBodies);
    try {
      await Promise.all(bufs.map((b) => b.mapAsync(GPUMapMode.READ)));
      const [poses, vels] = bufs.map((b) => b.getMappedRange());
      for (let i = 0; i < count; i++) {
        visit(new Float32Array(poses, i * N * 64, N * 16), new Float32Array(vels, i * N * 48, N * 12));
      }
    } finally {
      for (const b of bufs) b.unmap();
    }
  }

  async finishReadState(slot = 0) {
    let frame;
    await this.visitOutputFrames(slot, 1, (poses, vels) => { frame = { poses: poses.slice(), vels: vels.slice() }; });
    return frame;
  }

  /** Read back body poses and velocities (only at output frames). */
  async readState() {
    this.enqueueReadState(0);
    return this.finishReadState(0);
  }

  /**
   * Move dynamic bodies to new poses with new velocities between steps (the demo's launcher fires parked bodies this
   * way). Writes the current, previous and predicted poses and the velocities. The next step rebuilds the body's box
   * from these, and its pairs are searched afresh: the old pairs' carried witnesses no longer match the relative pose.
   * @param {Array<{body: number, pos: number[], quat?: number[], vel?: number[], omega?: number[]}>} list
   *   body: GPU index (scenario.bodies order); quat [w, x, y, z]; vel and omega in world axes
   */
  setBodyStates(list) {
    const q = this.device.queue;
    for (const st of list) {
      const b = this.scenario.bodies[st.body];
      if (!b || b.motion !== 'dynamic') continue;
      const qt = st.quat ?? [1, 0, 0, 0];
      const qn = Math.hypot(qt[0], qt[1], qt[2], qt[3]) || 1;
      const quat = take(qt, 4).map((x) => x / qn);
      const delta = this.splitOrigins ? positionResidual(st.pos) : [0, 0, 0];
      const pose = new Float32Array([...take(st.pos, 3), 0, ...delta, b.invMass, ...quat, ...take(b.s0, 4)]);
      // velocity w-slot 1.0: gravity warm-start weight, as at t = 0
      const zero = [0, 0, 0];
      const vel = new Float32Array([...take(st.vel ?? zero, 3), 1.0, ...take(st.omega ?? zero, 3), 0, 0, 0, 0, 0]);
      for (const buf of [this.bufPosesCurr, this.bufPosesPrev, this.bufPosesPred]) {
        q.writeBuffer(buf, st.body * 64, pose);
      }
      for (const buf of [this.bufVelsCurr, this.bufVelsPred]) q.writeBuffer(buf, st.body * 48, vel);
    }
  }

  /**
   * Set or clear the interactive grab handle (needs the enableGrab option). The values are uploaded once and used by
   * every following step until changed; nothing is read back.
   * @param {null | {body: number, anchor: number[], target: number[], omega?: number, zeta?: number,
   *   maxAccel?: number, angularDamping?: number, maxStepFraction?: number}} g
   *   body: GPU body index (scenario.bodies[i]); anchor: point in the body frame; target: world point;
   *   omega: spring rate in rad/s; zeta: damping ratio; maxAccel: force cap in m/s^2; angularDamping: 1/s;
   *   maxStepFraction: the handle drives the anchor at most this fraction of the body's thinnest feature per step
   *   (default 0.25: at 0.5, pieces struck by a dragged gyroid pair moved far enough per step to tear other pairs).
   */
  setGrab(g) {
    if (!this.enableGrab) throw new Error('GpuSdfEngine: construct with { enableGrab: true } to use setGrab()');
    const buf = new ArrayBuffer(this.grabVec4s * 16);
    const b = g ? this.scenario.bodies[g.body] : null;
    if (g && b && b.motion === 'dynamic') {
      const dt = this.scenario.dt / this.substeps;
      // keep the explicit spring and damper well inside their stability range for this time step
      const omega = Math.min(Number(g.omega ?? 32.0), 0.35 / dt);
      const zeta = Math.min(Number(g.zeta ?? 1.0), 0.25 / (omega * dt));
      new Float32Array(buf).set([
        ...take(g.anchor, 3), 0, ...take(g.target, 3), omega, zeta, Number(g.maxAccel ?? 400.0),
        Math.min(Number(g.angularDamping ?? 6.0), 0.1 / dt), Math.max(Number(g.maxStepFraction ?? 0.25), 1e-3),
      ]);
      if (this.splitOrigins) new Float32Array(buf, 48).set(positionResidual(g.target));
      new Uint32Array(buf)[3] = g.body >>> 0;
    }
    this.device.queue.writeBuffer(this.bufSceneTables, this.grabOffsetVec4 * 16, buf);
  }

  reset() {
    if (this.enableGrab) this.setGrab(null);
    this._tick = 0;
    this._tickTimesMs = [];
    this.lastActivePairs = 0;
    this.lastActiveContacts = 0;
    this._runEpoch++;
    this._lastPoll = null;
    this._lastPollStep = 0;
    this._pendingGrow = null;
    this.overflowReplays = 0;
    if (this.hasTimestampQuery) this._recordedTimestampSteps = 0;
    const q = this.device.queue;
    const poseBufs = [this.bufPosesCurr, this.bufPosesPrev, this.bufPosesPred];
    for (const b of poseBufs) q.writeBuffer(b, 0, this._initialPosesCpu);
    for (const b of [this.bufVelsCurr, this.bufVelsPred]) q.writeBuffer(b, 0, this._initialVelsCpu);
    this._clearPairCache();
    this._clearSolverDuals();
    q.writeBuffer(this.bufSolverWs, 4 * (128 + 3 * this.bodyStride), new Uint32Array(this.bodyStride));
    this._initInitialAabbs();
  }

  async _collectTimestamps() {
    const epoch = this._runEpoch;
    const count = this._recordedTimestampSteps * 2;
    const enc = this.device.createCommandEncoder({ label: 'resolve_timestamps' });
    enc.resolveQuerySet(this.querySet, 0, count, this.bufQueryResolve, 0);
    enc.copyBufferToBuffer(this.bufQueryResolve, 0, this.bufQueryRead, 0, count * 8);
    this.device.queue.submit([enc.finish()]);
    await this.bufQueryRead.mapAsync(GPUMapMode.READ);
    if (epoch !== this._runEpoch || this._destroyed) {
      this.bufQueryRead.unmap();
      return;
    }
    const ns = new BigUint64Array(this.bufQueryRead.getMappedRange(), 0, count);
    for (let i = 0; i < count; i += 2) {
      if (ns[i + 1] >= ns[i]) this._tickTimesMs.push(Number(ns[i + 1] - ns[i]) * 1e-6);
    }
    this.bufQueryRead.unmap();
    this._recordedTimestampSteps = 0;
  }

  async computeStats() {
    if (this.hasTimestampQuery && this._recordedTimestampSteps > 0) await this._collectTimestamps();
    const sorted = this.stepTimesMs.slice().sort((a, b) => a - b);
    const at = (q) => (sorted.length > 0 ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))] : 0.0);
    const p50 = Number(at(0.5).toFixed(4));
    return {
      gpu_device: this.deviceName, sleeping_enabled: this.enableSleeping, total_steps: this.stepIndex,
      substeps_per_step: this.substeps,
      step_ms_p50: p50, step_ms_p95: Number(at(0.95).toFixed(4)), step_ms_nosleep_p50: p50,
    };
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    for (const [k, v] of Object.entries(this)) {
      if (k.startsWith('buf') || k === '_counterRing') for (const b of [v].flat()) b?.destroy?.();
    }
    this.querySet?.destroy();
  }
}

function nextPow2(v) {
  let p = 1;
  while (p < v) p <<= 1;
  return p;
}

function prevPow2(v) {
  let p = 1;
  while (p * 2 <= v) p <<= 1;
  return p;
}

// BodyProgram, 40 floats: pos0 + kind (1 program, 2 kinematic), quat0, linear rate + omega, amplitude + phase,
// spin axis + rate, then per coordinate: base, rate, amplitude, omega, phase (4 each).
function packBodyProgram(b, origin) {
  const out = new Float32Array(40);
  out.set([...take(origin, 3), 0, ...take(b.quat0, 4)]);
  const vec3 = (x) => (Array.isArray(x) ? x : [Number(x ?? 0), Number(x ?? 0), Number(x ?? 0)]);
  const unit = (a) => {
    const ax = a.map(Number);
    const n = Math.hypot(ax[0], ax[1], ax[2]) || 1.0;
    return [ax[0] / n, ax[1] / n, ax[2] / n];
  };
  if (b.program) {
    const p = b.program;
    out[3] = 1.0;
    out.set([
      ...vec3(p.v), Number(p.omega ?? 0), ...vec3(p.amp), Number(p.phase ?? 0),
      ...unit(p.spin_axis ?? [0, 0, 1]), Number(p.spin_rate ?? 0),
    ], 8);
  } else if (b.kinematic) {
    const kv = (b.kinematic.vel ?? [0, 0, 0]).map(Number);
    const kw = (b.kinematic.omega ?? [0, 0, 0]).map(Number);
    const osc = b.kinematic.osc_pos;
    out[3] = 2.0;
    out.set([kv[0], kv[1], kv[2], Number(osc?.omega ?? 0)], 8);
    if (osc) out.set([...unit(osc.axis).map((x) => x * Number(osc.amp ?? 0)), Number(osc.phase ?? 0)], 12);
    out.set([kw[0], kw[1], kw[2], Math.hypot(kw[0], kw[1], kw[2])], 16);
  }
  for (let k = 0; k < b.m; k++) {
    const c = b.coords[k] ?? {};
    const prg = c.program ?? null;
    out[20 + k] = prg && prg.s0 !== undefined && prg.s0 !== null ? Number(prg.s0) : Number(c.s0 ?? 0);
    [prg?.v, prg?.amp, prg?.omega, prg?.phase].forEach((x, i) => (out[24 + 4 * i + k] = Number(x ?? 0)));
  }
  return out;
}
