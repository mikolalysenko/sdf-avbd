// Scenario parser and compiled scene model for sdp-scenario-2.
// Works identically in Node.js (./sdf-sim) and in the WebGPU browser demo.

import {
  quatNormalize, quatConj, quatToMat, axisAngleQuat, quatMul, matVec, matTVec, symmetricEigen3x3, morton3D, evalProgram,
  expandBodySpecs,
} from './math.js';
import { makeShape, ShapeRegistry } from './shapes.js';
import { MaterialMap, EMPTY_MAP, MaterialMapRegistry } from './material_map.js';
import { shapeReferenceMoments, buildDeformableArchetype } from './quadrature.js';

export const FORMAT_SCENARIO = 'sdp-scenario-2';

const vec = (v, dflt = [0, 0, 0]) => (v ?? dflt).map(Number);

// Which generalized coordinates s0..s3 the rest-space field f0(X, s, t) itself depends on
// (`transform.coord_offset`, `expr` references), found by probing the CPU evaluator.
const _shapeCoordMaskCache = new WeakMap();
function shapeCoordMask(shape) {
  if (!shape.parametric) return 0;
  if (_shapeCoordMaskCache.has(shape)) return _shapeCoordMaskCache.get(shape);
  const [lo, hi] = shape.bbox();
  let seed = 0x9e3779b9;
  const rnd = () => {
    seed = (Math.imul(seed ^ (seed >>> 15), 0x2c1b3c6d) + 0x297a2d39) >>> 0;
    return seed / 4294967296;
  };
  const pts = Array.from({ length: 96 }, () => [0, 1, 2].map((k) => lo[k] + (hi[k] - lo[k]) * rnd()));
  const zero = [0, 0, 0, 0];
  let mask = 0;
  for (let k = 0; k < 4; k++) {
    const moves = [0.37, -0.61].some((ds) => {
      const sv = [0, 0, 0, 0];
      sv[k] = ds;
      return pts.some((p) => shape.sdfPoint(p[0], p[1], p[2], sv, 0.0) !== shape.sdfPoint(p[0], p[1], p[2], zero, 0.0));
    });
    if (moves) mask |= 1 << k;
  }
  _shapeCoordMaskCache.set(shape, mask);
  return mask;
}

export class ScenarioData {
  constructor(data, source = '<scenario>') {
    if (data.format !== FORMAT_SCENARIO) {
      throw new Error(`${source}: expected format '${FORMAT_SCENARIO}', got '${data.format}'`);
    }
    this.raw = data;
    this.id = data.id;
    this.title = data.title ?? data.id;
    this.dt = Number(data.dt);
    this.duration = Number(data.duration);
    this.outputHz = Number(data.output_hz);
    this.gravity = vec(data.gravity, [0, 0, -9.81]);

    const ratio = 1.0 / (this.dt * this.outputHz);
    if (Math.abs(ratio - Math.round(ratio)) > 1e-6 || Math.round(ratio) < 1) {
      throw new Error(`${source}: 1/(dt * output_hz) must be a positive integer`);
    }
    this.stepsPerFrame = Math.round(ratio);
    this.nFrames = Math.round(this.duration * this.outputHz) + 1;
    this.totalSteps = (this.nFrames - 1) * this.stepsPerFrame;
    this.times = new Float64Array(this.nFrames);
    for (let k = 0; k < this.nFrames; k++) this.times[k] = k / this.outputHz;

    const shapesLib = data.shapes ?? {};
    const builtShapes = new Map();
    for (const k of Object.keys(shapesLib)) makeShape(k, shapesLib, builtShapes);

    this.shapeRegistry = new ShapeRegistry();
    this.mapRegistry = new MaterialMapRegistry();
    this.deformArchetypes = [];
    const deformArchIds = new Map();
    this.byName = new Map();

    // grid_3d instances share the same shape specification, including when it is an inline DAG.
    // Compile it and compute its bounds once, just as for an instance of a named library shape.
    const geometryBySpec = new Map();
    const geometryFor = (spec) => {
      let geom = geometryBySpec.get(spec);
      if (!geom) {
        const shape = makeShape(spec, shapesLib, builtShapes);
        const [lo, hi] = shape.cullBbox();
        geom = {
          shape, id: this.shapeRegistry.register(shape), lo, hi,
          center: lo.map((v, k) => 0.5 * (v + hi[k])),
          half: lo.map((v, k) => 0.5 * (hi[k] - v)),
          radius: Math.hypot(...lo.map((v, k) => Math.max(Math.abs(v), Math.abs(hi[k])))),
        };
        geometryBySpec.set(spec, geom);
      }
      return geom;
    };

    // Parse all bodies in scenario order first
    const parsedBodies = expandBodySpecs(data.bodies).map((spec, i) => {
      const name = spec.name;
      if (this.byName.has(name)) throw new Error(`${source}: duplicate body name '${name}'`);
      const motion = spec.motion ?? 'dynamic';
      const dynamic = motion === 'dynamic';
      const geom = geometryFor(spec.shape);
      const { shape, id: shapeId } = geom;
      const pos0 = vec(spec.pos);
      const quat0 = quatNormalize(vec(spec.quat, [1, 0, 0, 0]));
      const vel0 = vec(spec.vel);
      const omega0 = vec(spec.omega);
      const mu = Number(spec.mu ?? 0.5);

      let map = EMPTY_MAP;
      let coords = [];
      const s0 = [0, 0, 0, 0];
      const sdot0 = [0, 0, 0, 0];
      const smin = [-1e30, -1e30, -1e30, -1e30];
      const smax = [1e30, 1e30, 1e30, 1e30];
      let drivenMask = 0;
      const coordSprings = [];
      if (spec.modes && spec.modes.length > 0) {
        map = new MaterialMap(spec.modes);
        coords = spec.coords ?? new Array(map.m).fill({});
        if (coords.length !== map.m) throw new Error(`${name}: ${map.m} modes vs ${coords.length} coords`);
        for (let k = 0; k < map.m; k++) {
          const c = coords[k] ?? {};
          s0[k] = Number(c.s0 ?? 0.0);
          sdot0[k] = Number(c.sdot0 ?? 0.0);
          if ((c.role ?? 'free') === 'driven') {
            drivenMask |= 1 << k;
            const ev = evalProgram(c.program, 0.0, s0[k]);
            s0[k] = ev.val;
            sdot0[k] = ev.rate;
          }
          if (Number.isFinite(Number(c.min ?? NaN))) smin[k] = Number(c.min);
          if (Number.isFinite(Number(c.max ?? NaN))) smax[k] = Number(c.max);
          const sp = c.spring ?? {};
          coordSprings.push({ k: Number(sp.k ?? 0.0), d: Number(sp.d ?? 0.0), rest: Number(sp.rest ?? 0.0) });
        }
      }
      const m = map.m;
      const modeGroupId = this.mapRegistry.register(map);
      const E = Number(spec.material?.E ?? 0.0);
      const nu = Number(spec.material?.nu ?? 0.3);

      let mass = 0.0;
      let vol = 0.0;
      let comRef = [0, 0, 0];
      let eigInertia = [1, 1, 1];
      let qPrincipal = [1, 0, 0, 0];
      let deformArchId = -1;
      let freeParamMask = 0;
      let masslessFreeMask = 0;
      if (dynamic) {
        const quad = m > 0
          ? (geom.deformMoments ??= shapeReferenceMoments(shape, 28))
          : (geom.rigidMoments ??= shapeReferenceMoments(shape, 24));
        vol = quad.vol;
        const hasMass = spec.mass !== undefined && spec.mass !== null;
        const density = hasMass ? Number(spec.mass) / vol : Number(spec.density ?? 1000.0);
        mass = hasMass ? Number(spec.mass) : density * vol;
        comRef = quad.comRef.slice();
        const eig = symmetricEigen3x3(quad.IUnit.map((v) => density * v));
        eigInertia = eig.eig;
        qPrincipal = eig.quat;
        if (m > 0) {
          const archKey = `${shapeId}:${modeGroupId}`;
          if (!deformArchIds.has(archKey)) {
            deformArchIds.set(archKey, this.deformArchetypes.length);
            this.deformArchetypes.push(buildDeformableArchetype(shape, map));
          }
          deformArchId = deformArchIds.get(archKey);
        }
        // Free coordinates that move the surface itself (spec 2.2 parametric boundary), and free
        // coordinates with no material displacement field at all (zero modal mass: quasi-static).
        const freeMask = ((1 << m) - 1) & ~drivenMask;
        freeParamMask = shapeCoordMask(shape) & freeMask;
        for (let k = 0; k < m; k++) {
          const md = map.modes[k];
          const massless = md.type === 'linear' && (md.terms ?? []).length === 0;
          if ((freeMask & (1 << k)) !== 0 && massless) masslessFreeMask |= 1 << k;
        }
      }

      const body = {
        scenarioIndex: i,
        gpuIndex: i, // updated below if Morton-sorted
        name,
        motion,
        motionCode: dynamic ? 0 : motion === 'kinematic' ? 1 : 2,
        shape,
        shapeId,
        lipschitz: shape.lipschitz,
        parametric: shape.parametric,
        minFeature: shape.minFeatureThickness(),
        bboxLo: geom.lo.slice(),
        bboxHi: geom.hi.slice(),
        bboxCenter: geom.center.slice(),
        bboxHalf: geom.half.slice(),
        boundingRadius: geom.radius,
        pos0,
        quat0,
        vel0,
        omega0,
        mu,
        map,
        modeGroupId,
        m,
        coords,
        s0,
        sdot0,
        smin,
        smax,
        drivenMask,
        freeParamMask,
        masslessFreeMask,
        coordSprings,
        program: spec.program ?? null,
        kinematic: spec.kinematic ?? null,
        lameG: E > 0 ? E / (2.0 * (1.0 + nu)) : 0.0,
        lameLam: E > 0 ? (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu)) : 0.0,
        mass,
        invMass: mass > 0 ? 1.0 / mass : 0.0,
        vol,
        comRef,
        eigInertia,
        qPrincipal,
        deformArchId,
      };
      this.byName.set(name, body);
      return body;
    });

    const dynamicBodies = parsedBodies.filter((b) => b.motion === 'dynamic');
    this.numDynamic = dynamicBodies.length;
    // True when some dynamic body has a free shape-parameter coordinate; only then do the
    // predictor and solver emit their free-parameter code paths.
    this.hasFreeParam = parsedBodies.some((b) => (b.freeParamMask | b.masslessFreeMask) !== 0);
    this.dynamicInScenarioOrder = dynamicBodies;

    // The single-workgroup pressure solve has one slot per body, including
    // fixed supports. Beyond that capacity use the packed rigid solver for
    // passive stacks. Its contact rows rely on all dynamic IDs coming first.
    const needsSupport = parsedBodies.length > 64 && this.numDynamic > 0 &&
      this.numDynamic < parsedBodies.length && Math.hypot(...this.gravity) >= 1e-4;
    this.rigidBatch = (this.numDynamic > 1024 || needsSupport) &&
      !data.forces?.length && !data.joints?.length && !this.deformArchetypes.length &&
      parsedBodies.every(b => !b.m && !b.parametric && !b.drivenMask && b.motion !== 'kinematic' && !b.program);

    // Place dynamic bodies in spatial Morton order for cache locality.
    // Trajectories retain the original ordering via dynamicInScenarioOrder.
    this.bodies = parsedBodies;
    if (this.rigidBatch || parsedBodies.length >= 256) {
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      for (const b of dynamicBodies) {
        for (let k = 0; k < 3; k++) {
          if (b.pos0[k] < lo[k]) lo[k] = b.pos0[k];
          if (b.pos0[k] > hi[k]) hi[k] = b.pos0[k];
        }
      }
      const span = [0, 1, 2].map((k) => Math.max(hi[k] - lo[k], 1e-6));
      // keys in an array, not a Map read in the comparator: this sorts up to 200k bodies
      const cell = (b, k) => Math.floor(((b.pos0[k] - lo[k]) / span[k]) * 1023);
      const key = dynamicBodies.map((b) => morton3D(cell(b, 0), cell(b, 1), cell(b, 2)));
      const order = dynamicBodies.map((b, i) => i);
      order.sort((i, j) => key[i] - key[j] || dynamicBodies[i].scenarioIndex - dynamicBodies[j].scenarioIndex);
      this.bodies = [...order.map((i) => dynamicBodies[i]), ...parsedBodies.filter((b) => b.motion !== 'dynamic')];
      for (let gi = 0; gi < this.bodies.length; gi++) this.bodies[gi].gpuIndex = gi;
    }

    this.numBodies = this.bodies.length;

    // Parse joints & no_collide pairs (using gpuIndex)
    this.noCollidePairs = new Set();
    const addNoCollide = (na, nb) => {
      const ba = this.byName.get(na);
      const bb = this.byName.get(nb);
      if (!ba || !bb) return;
      this.noCollidePairs.add(`${Math.min(ba.gpuIndex, bb.gpuIndex)}:${Math.max(ba.gpuIndex, bb.gpuIndex)}`);
    };
    for (const [na, nb] of data.no_collide ?? []) addNoCollide(na, nb);

    this.joints = [];
    this.coordCouplings = [];
    for (const j of data.joints ?? []) {
      if (j.type === 'coord_coupling') {
        this.coordCouplings.push({
          bias: Number(j.bias ?? 0.0),
          unilateral: Boolean(j.unilateral ?? false),
          terms: j.terms.map((t) => {
            const b = this.byName.get(t.body);
            if (!b) throw new Error(`Unknown body '${t.body}' in coord_coupling`);
            return { bodyGpuIdx: b.gpuIndex, coord: t.coord | 0, weight: Number(t.weight) };
          }),
        });
        continue;
      }

      if (!j.collide && j.a && j.b) addNoCollide(j.a, j.b);
      const ba = j.a ? this.byName.get(j.a) : null;
      const bb = j.b ? this.byName.get(j.b) : null;
      if (j.a && !ba) throw new Error(`Unknown joint body a='${j.a}'`);
      if (j.b && !bb) throw new Error(`Unknown joint body b='${j.b}'`);

      const pa = vec(j.pa);
      const pb = vec(j.pb);
      const axisA = j.axis_a ? normalizeVec3(j.axis_a.map(Number)) : [0, 0, 1];
      const axisB = j.axis_b ? normalizeVec3(j.axis_b.map(Number)) : axisA.slice();

      // Initial relative orientation q_rel0 = conj(qa0) * qb0
      const qa0 = ba ? ba.quat0 : [1, 0, 0, 0];
      const qb0 = bb ? bb.quat0 : [1, 0, 0, 0];
      const qRel0 = quatNormalize(quatMul(quatConj(qa0), qb0));

      // Initial anchor distance for distance joints without explicit length
      const Ra0 = quatToMat(qa0);
      const Rb0 = quatToMat(qb0);
      const xa0 = anchorWorld0(ba, Ra0, pa);
      const xb0 = anchorWorld0(bb, Rb0, pb);
      const dist0 = Math.hypot(xb0[0] - xa0[0], xb0[1] - xa0[1], xb0[2] - xa0[2]);
      let length = dist0;
      if (j.max_length !== undefined) length = Number(j.max_length);
      else if (j.length !== undefined) length = Number(j.length);

      // Orthogonal basis (perp1, perp2) perpendicular to axisA in body A's local frame; the spring reference refB
      // defaults to refA as body B sees it at t=0
      const [perpA1, perpA2] = buildOrthonormalBasis(axisA);
      const sp = j.spring ?? null;
      const refA = sp?.ref_a ? projectPerpUnit(sp.ref_a.map(Number), axisA) : perpA1.slice();
      const refB = projectPerpUnit(sp?.ref_b ? sp.ref_b.map(Number) : matTVec(Rb0, matVec(Ra0, refA)), axisB);

      this.joints.push({
        type: j.type,
        aGpuIdx: ba ? ba.gpuIndex : -1,
        bGpuIdx: bb ? bb.gpuIndex : -1,
        pa,
        pb,
        axisA,
        axisB,
        perpA1,
        perpA2,
        qRel0,
        length,
        hasLimits: Array.isArray(j.limits),
        limitLo: Array.isArray(j.limits) ? Number(j.limits[0]) : -1e30,
        limitHi: Array.isArray(j.limits) ? Number(j.limits[1]) : 1e30,
        hasSpring: Boolean(sp && (Number(sp.stiffness ?? 0) > 0 || Number(sp.damping ?? 0) > 0)),
        springStiffness: Number(sp?.stiffness ?? 0.0),
        springDamping: Number(sp?.damping ?? 0.0),
        springRest: Number(sp?.rest ?? 0.0),
        refA,
        refB,
        hasMotor: Boolean(j.motor && Number(j.motor.max_effort ?? 0) > 0),
        motorTargetRate: Number(j.motor?.target_rate ?? 0.0),
        motorMaxEffort: Number(j.motor?.max_effort ?? 0.0),
      });
    }

    // Parse external forces
    this.forces = (data.forces ?? []).map((f) => {
      const b = this.byName.get(f.body);
      if (!b) throw new Error(`Unknown force target body '${f.body}'`);
      return {
        bodyGpuIdx: b.gpuIndex,
        hasPoint: Array.isArray(f.point),
        point: vec(f.point),
        force: vec(f.force),
        torque: vec(f.torque),
        t0: Number(f.t0 ?? -1e30),
        t1: Number(f.t1 ?? 1e30),
      };
    });
  }

  /**
   * Evaluate exact prescribed pose/rates for kinematic/static bodies or driven coordinates at time t.
   */
  prescribedBodyState(body, t) {
    let c = body.pos0.slice();
    let q = body.quat0.slice();
    let v = [0, 0, 0];
    let w = [0, 0, 0];
    const moving = body.motion !== 'static';
    if (moving && body.program) {
      const ev = evalProgram(body.program, t, body.pos0);
      c = ev.val;
      v = ev.rate;
      const axis = vec(body.program.spin_axis, [0, 0, 1]);
      const rate = Number(body.program.spin_rate ?? 0.0);
      if (Math.abs(rate) > 0) {
        const n = Math.hypot(axis[0], axis[1], axis[2]);
        const u = [axis[0] / n, axis[1] / n, axis[2] / n];
        q = quatNormalize(quatMul(axisAngleQuat(u, rate * t), body.quat0));
        w = [u[0] * rate, u[1] * rate, u[2] * rate];
      }
    } else if (moving && body.kinematic) {
      const kv = vec(body.kinematic.vel);
      const kw = vec(body.kinematic.omega);
      c = [0, 1, 2].map((k) => body.pos0[k] + kv[k] * t);
      v = kv.slice();
      const osc = body.kinematic.osc_pos;
      if (osc) {
        const ax = osc.axis.map(Number);
        const n = Math.hypot(ax[0], ax[1], ax[2]);
        const u = [ax[0] / n, ax[1] / n, ax[2] / n];
        const amp = Number(osc.amp ?? 0.0);
        const om = Number(osc.omega ?? 0.0);
        const ph = Number(osc.phase ?? 0.0);
        const disp = amp * (Math.sin(om * t + ph) - Math.sin(ph));
        const spd = amp * om * Math.cos(om * t + ph);
        c = [0, 1, 2].map((k) => c[k] + u[k] * disp);
        v = [0, 1, 2].map((k) => v[k] + u[k] * spd);
      }
      const wn = Math.hypot(kw[0], kw[1], kw[2]);
      if (wn > 0) q = quatNormalize(quatMul(axisAngleQuat(kw, wn * t), body.quat0));
      w = kw.slice();
    }

    const s = body.s0.slice();
    const sdot = [0, 0, 0, 0];
    const sddot = [0, 0, 0, 0];
    for (let k = 0; k < body.m; k++) {
      if ((body.drivenMask & (1 << k)) !== 0) {
        const ev = evalProgram(body.coords[k]?.program, t, Number(body.coords[k]?.s0 ?? 0.0));
        s[k] = ev.val;
        sdot[k] = ev.rate;
        sddot[k] = ev.acc;
      }
    }
    return { c, q, v, w, s, sdot, sddot };
  }
}

// World position at t=0 of joint anchor p on body b (rotation R); without a body, p is already in world space.
function anchorWorld0(b, R, p) {
  if (!b) return p.slice();
  const y = b.map.phiPoint(p, b.s0);
  return [0, 1, 2].map((r) => b.pos0[r] + R[3 * r] * y[0] + R[3 * r + 1] * y[1] + R[3 * r + 2] * y[2]);
}

function normalizeVec3(v) {
  const n = Math.hypot(v[0], v[1], v[2]);
  if (n < 1e-15) return [0, 0, 1];
  return [v[0] / n, v[1] / n, v[2] / n];
}

function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function buildOrthonormalBasis(u) {
  const p1 = normalizeVec3(cross3(u, Math.abs(u[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]));
  return [p1, normalizeVec3(cross3(u, p1))];
}

function projectPerpUnit(v, axis) {
  const d = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
  const p = [v[0] - d * axis[0], v[1] - d * axis[1], v[2] - d * axis[2]];
  const n = Math.hypot(p[0], p[1], p[2]);
  if (n < 1e-12) return buildOrthonormalBasis(axis)[0];
  return [p[0] / n, p[1] / n, p[2] / n];
}
