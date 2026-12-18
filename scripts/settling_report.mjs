#!/usr/bin/env node
// Inspect the final half second of a completed trajectory, independently
// of the speed checks. Only two output frames need to fit in memory.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { trajectoryArray } from '../src/core/trajectory.js';
import { ScenarioData } from '../src/core/scenario.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';

function pointTravel(a, b, j, radius) {
  const d = Math.hypot(b[j] - a[j], b[j+1] - a[j+1], b[j+2] - a[j+2]);
  // Use the short arc. A sign change alone represents no rotation.
  // The quaternion chord c = 2 sin(theta/4) resolves tiny angles even
  // when a dot product rounded to f32 would give exactly one.
  const h = j + 3;
  const x = Math.hypot(a[h], a[h+1], a[h+2], a[h+3]);
  const y = Math.hypot(b[h], b[h+1], b[h+2], b[h+3]);
  let minus = 0, plus = 0;
  for (let k = h; k < h + 4; k++) {
    const u = a[k] / x, v = b[k] / y;
    minus += (u - v) ** 2;
    plus += (u + v) ** 2;
  }
  const c2 = Math.min(minus, plus);
  return d + radius * Math.sqrt(c2 * (4 - c2));
}

// Positions and linear velocities in the binary stream are at the
// material origin. boundingRadius encloses the shape about that origin.
export function measureRest(bodies, frames, skipPrefix = '', speedLimit = null) {
  const tracked = [];
  let stride = 0;
  for (const b of bodies) {
    if (!b.m && !(skipPrefix && b.name.startsWith(skipPrefix))) {
      tracked.push({ body: b, offset: stride, speed: 0, distance: 0 });
    }
    stride += 13 + 2 * b.m;
  }
  // The final-speed check uses linear speed over the whole population.
  // Track its time history before filtering out fast or spinning bodies.
  const peaks = [];
  let previous, count = 0;
  for (const frame of frames) {
    if (frame.length !== stride) throw Error('Unexpected frame size');
    let max = 0, fastest = null, above = 0;
    for (const entry of tracked) {
      const { body, offset: j } = entry;
      const v = Math.hypot(frame[j+7], frame[j+8], frame[j+9]);
      if (speedLimit != null) {
        if (v > max) {
          max = v;
          fastest = body.name;
        }
        if (v > speedLimit) above++;
      }
      const w = Math.hypot(frame[j+10], frame[j+11], frame[j+12]);
      entry.speed = Math.max(entry.speed, v + body.boundingRadius * w);
      if (previous) entry.distance += pointTravel(previous, frame, j, body.boundingRadius);
      if (!Number.isFinite(entry.distance + entry.speed)) throw Error('Invalid rigid state for ' + body.name);
    }
    if (speedLimit != null) peaks.push({ max_m_s: max, fastest, above });
    previous = frame;
    count++;
  }
  if (count < 2) throw Error('Need at least two output frames');
  const limit = 0.001;
  const quiet = tracked.filter(e => e.speed <= limit).sort((a, b) => a.distance - b.distance);
  const mm = p => quiet.length ? 1000 * quiet[Math.ceil(p * quiet.length) - 1].distance : null;
  return {
    frames: count, rigid: tracked.length, speed_limit_m_s: limit, quiet: quiet.length,
    travel_bound_mm: { p50: mm(0.5), p99: mm(0.99), max: mm(1) },
    worst: mm(1) > 0 ? quiet.at(-1).body.name : null,
    ...(speedLimit == null ? {} : { linear_speed: { limit_m_s: speedLimit, peaks } }),
  };
}

function* tailFrames(file, total, first, stride, ArrayType) {
  const fd = fs.openSync(file, 'r');
  try {
    if (fs.fstatSync(fd).size !== ArrayType.BYTES_PER_ELEMENT * stride * total) throw Error('Trajectory length mismatch');
    const buffers = [new ArrayType(stride), new ArrayType(stride)];
    for (let i = first; i < total; i++) {
      const buffer = buffers[i % 2];
      const n = buffer.byteLength;
      for (let offset = 0; offset < n;) {
        const read = fs.readSync(fd, buffer, offset, n - offset, i * n + offset);
        if (!read) throw Error('Unexpected end of trajectory');
        offset += read;
      }
      yield buffer;
    }
  } finally {
    fs.closeSync(fd);
  }
}

export async function openTrajectory(file, stem) {
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  const header = JSON.parse(fs.readFileSync(stem + '.json', 'utf8'));
  if (header.format !== 'sdp-trajectory-bin-1' || header.scenario_id !== raw.id ||
      header.bodies !== '@scenario_dynamic') {
    throw Error('Expected a binary trajectory from the supplied scene');
  }
  const ArrayType = trajectoryArray(header.dtype);
  await resolveShapeAssets(raw, rel => fs.promises.readFile(path.resolve(path.dirname(file), rel)));
  const bodies = new ScenarioData(raw, file).dynamicInScenarioOrder;
  const stride = bodies.reduce((sum, b) => sum + 13 + 2 * b.m, 0);
  const { times } = header;
  const binary = path.join(path.dirname(stem), header.binary_file);
  return { raw, bodies, times, framesFrom: first => tailFrames(binary, times.length, first, stride, ArrayType) };
}

export function settlingReport({ raw, bodies, times, framesFrom }) {
  const first = times.findIndex(t => t >= times.at(-1) - 0.5 - 1e-9);
  if (first < 0 || first + 1 >= times.length) throw Error('Need two frames in the final half second');
  const frames = framesFrom(first);
  const check = raw.checks?.find(c => c.type === 'speed' && (c.frames ?? 'final') === 'final');
  const skip = check?.skip_prefix ?? '';
  const result = measureRest(bodies, frames, skip, check?.max);
  result.linear_speed?.peaks.forEach((sample, i) => { sample.time_s = times[first + i]; });
  return {
    scene: raw.id, start_s: times[first], end_s: times.at(-1), skip_prefix: skip, ...result,
  };
}

export async function readSettlingReport(file, stem) {
  return settlingReport(await openTrajectory(file, stem));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , file, stem] = process.argv;
  if (!stem) throw Error('Usage: node scripts/settling_report.mjs SCENE.json OUTPUT_STEM');
  console.log(JSON.stringify(await readSettlingReport(file, stem), null, 2));
}
