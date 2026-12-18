// Mouse picking against the scene's SDF bodies, on the CPU, from one pose readback.
// Shared by the live demo (web/app.js) and the node tests; uses the same shape and material-map
// evaluators the scenario compiler uses, so any body the engine can simulate can be picked.

function quatRot(q, v) {
  const [qw, qx, qy, qz] = q;
  const tx = 2.0 * (qy * v[2] - qz * v[1]);
  const ty = 2.0 * (qz * v[0] - qx * v[2]);
  const tz = 2.0 * (qx * v[1] - qy * v[0]);
  return [v[0] + qw * tx + (qy * tz - qz * ty), v[1] + qw * ty + (qz * tx - qx * tz), v[2] + qw * tz + (qx * ty - qy * tx)];
}

function quatRotInv(q, v) {
  return quatRot([q[0], -q[1], -q[2], -q[3]], v);
}

/**
 * World-space ray through a point of the viewport.
 * @param cam {eye, target, up?, fovY, cutaway?} as used by GpuSdfRenderer
 * @param ndcX, ndcY in [-1, 1], +x right, +y up
 * @param aspect viewport width / height
 */
export function cameraRay(cam, ndcX, ndcY, aspect) {
  const up = cam.up ?? [0, 0, 1];
  let f = [cam.target[0] - cam.eye[0], cam.target[1] - cam.eye[1], cam.target[2] - cam.eye[2]];
  const fl = Math.hypot(f[0], f[1], f[2]) || 1.0;
  f = [f[0] / fl, f[1] / fl, f[2] / fl];
  let s = [f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]];
  let sl = Math.hypot(s[0], s[1], s[2]);
  if (sl < 1e-6) {
    s = [f[2], 0, -f[0]]; // f x (0, 1, 0)
    sl = Math.hypot(s[0], s[1], s[2]) || 1.0;
  }
  s = [s[0] / sl, s[1] / sl, s[2] / sl];
  const u = [s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]];
  const th = Math.tan(0.5 * (cam.fovY ?? (42 * Math.PI) / 180));
  const dx = ndcX * th * aspect;
  const dy = ndcY * th;
  const d = [f[0] + dx * s[0] + dy * u[0], f[1] + dx * s[1] + dy * u[1], f[2] + dx * s[2] + dy * u[2]];
  const dl = Math.hypot(d[0], d[1], d[2]);
  const ray = { origin: [cam.eye[0], cam.eye[1], cam.eye[2]], dir: [d[0] / dl, d[1] / dl, d[2] / dl], forward: f };
  // The unnormalized ray advances one unit of view depth per unit
  // parameter. Keep the eye as the reference for dragging and shots.
  if (cam.cutaway) ray.minDistance = fl * dl;
  return ray;
}

/**
 * Launch velocity that carries a projectile from `origin` to `target` at `speed` under gravity `g` (a vector),
 * on the flatter of the two arcs. Out of range, it returns the arc of furthest reach toward the target.
 */
export function ballisticVelocity(origin, target, speed, g) {
  const gl = Math.hypot(g[0], g[1], g[2]);
  const d = [target[0] - origin[0], target[1] - origin[1], target[2] - origin[2]];
  if (!(gl > 0)) {
    const dl = Math.hypot(d[0], d[1], d[2]) || 1;
    return d.map((v) => (v / dl) * speed);
  }
  const up = g.map((v) => -v / gl);
  const h = d[0] * up[0] + d[1] * up[1] + d[2] * up[2];
  const hor = [d[0] - h * up[0], d[1] - h * up[1], d[2] - h * up[2]];
  const R = Math.hypot(hor[0], hor[1], hor[2]);
  if (R < 1e-9) return up.map((v) => v * speed * Math.sign(h || 1));
  const e = hor.map((v) => v / R);
  const v2 = speed * speed;
  const disc = v2 * v2 - gl * (gl * R * R + 2 * h * v2);
  let tanT;
  if (disc >= 0) {
    tanT = (v2 - Math.sqrt(disc)) / (gl * R); // the flatter arc
  } else if (v2 > 2 * gl * h) {
    tanT = speed / Math.sqrt(v2 - 2 * gl * h); // out of reach: the angle of furthest reach at the target's height
  } else {
    const dl = Math.hypot(d[0], d[1], d[2]); // the target's height is out of reach: straight at it
    return d.map((v) => (v / dl) * speed);
  }
  const c = 1 / Math.sqrt(1 + tanT * tanT);
  const sn = tanT * c;
  return [0, 1, 2].map((k) => speed * (c * e[k] + sn * up[k]));
}

/** Pose of GPU body i from a pose readback (16 floats per body: home, delta, quat wxyz, s). */
export function bodyPoseFromReadback(poses, i) {
  const o = i * 16;
  return {
    pos: [poses[o] + poses[o + 4], poses[o + 1] + poses[o + 5], poses[o + 2] + poses[o + 6]],
    quat: [poses[o + 8], poses[o + 9], poses[o + 10], poses[o + 11]],
    s: [poses[o + 12], poses[o + 13], poses[o + 14], poses[o + 15]],
  };
}

/**
 * First body surface a ray meets.
 * @param scn ScenarioData
 * @param poses Float32Array from GpuSdfEngine.readState()
 * @param ray {origin, dir, minDistance?} from cameraRay
 * @param opts {time?: number, maxDistance?: number}
 * @returns null or {body (GPU index), name, dynamic, distance, point (world), anchor (body frame)}
 */
export function pickBody(scn, poses, ray, opts = {}) {
  const time = opts.time ?? 0.0;
  const minDistance = ray.minDistance ?? 0;
  const maxDistance = opts.maxDistance ?? Infinity;
  const { origin: o, dir: d } = ray;
  const cands = [];
  for (let i = 0; i < scn.numBodies; i++) {
    const b = scn.bodies[i];
    const pose = bodyPoseFromReadback(poses, i);
    // bounding sphere of the body in its current state; deformable bodies get room for their stretch
    let stretch = 1.0;
    if (b.map && b.map.m > 0) {
      const dg = b.map.diag(pose.s);
      stretch = 1.25 * Math.max(dg[0], dg[1], dg[2], 1.0);
    }
    const cl = [b.bboxCenter[0], b.bboxCenter[1], b.bboxCenter[2]];
    const cw = quatRot(pose.quat, cl);
    const c = [pose.pos[0] + cw[0], pose.pos[1] + cw[1], pose.pos[2] + cw[2]];
    const r = b.boundingRadius * stretch;
    const oc = [c[0] - o[0], c[1] - o[1], c[2] - o[2]];
    const tc = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2];
    const perp2 = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - tc * tc;
    if (perp2 > r * r) continue;
    const half = Math.sqrt(r * r - perp2);
    const t1 = tc + half;
    if (t1 <= minDistance) continue;
    cands.push({ i, b, pose, t0: Math.max(tc - half, minDistance), t1: Math.min(t1, maxDistance), r });
  }
  cands.sort((x, y) => x.t0 - y.t0);

  let best = null;
  for (const cd of cands) {
    if (best && cd.t0 >= best.distance) break;
    const { b, pose } = cd;
    const hasMap = b.map && b.map.m > 0;
    // a field that is 1-Lipschitz in material space shrinks by the map's smallest stretch in world space
    let shrink = 1.0 / Math.max(b.shape.lipschitz ?? 1.0, 1.0);
    if (hasMap) {
      const dg = b.map.diag(pose.s);
      shrink *= Math.min(dg[0], dg[1], dg[2], 1.0);
    }
    const eps = Math.max(1e-5, 2e-4 * cd.r);
    const tEnd = best ? Math.min(cd.t1, best.distance) : cd.t1;
    let t = cd.t0;
    for (let it = 0; it < 256 && t <= tEnd; it++) {
      const pw = [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]];
      const y = quatRotInv(pose.quat, [pw[0] - pose.pos[0], pw[1] - pose.pos[1], pw[2] - pose.pos[2]]);
      const X = hasMap ? b.map.inversePoint(y, pose.s) : y;
      const dist = b.shape.sdfPoint(X[0], X[1], X[2], pose.s, time);
      if (!(dist === dist)) break; // NaN: outside the domain of an expression shape
      if (dist < eps) {
        best = { body: cd.i, name: b.name, dynamic: b.motion === 'dynamic', distance: t, point: pw, anchor: y };
        break;
      }
      t += Math.max(0.8 * dist * shrink, 0.5 * eps);
    }
  }
  return best;
}
