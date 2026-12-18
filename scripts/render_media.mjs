#!/usr/bin/env node
// Records every scene with the engine's own renderer, headless: a short clip of the whole run and three stills
// (start, middle, end). The pages show these wherever a browser has no WebGPU.
//
//   node scripts/render_media.mjs OUT_DIR [--size 960x540] [--fps 30] [--min-seconds 2] [--max-seconds 8]
//                                 [--camera NAME | --follow BODY] [--contacts] [--refresh] [scene ids...]
//
// Each scene is simulated here from its file (the same kernels as ./sdf-sim, not a replay of a trajectory). A run
// longer than --max-seconds is played faster and one shorter than --min-seconds slower, so that the clip covers
// all of it; the factor is recorded in OUT_DIR/media.json. With --contacts the renderer's contact overlay is on
// and the files are named ID_contacts.*. Needs ffmpeg on the PATH.
//
// The camera is the demo's first preset. Two things are changed for a recording, both only in scenes with fewer
// than 64 moving bodies. If a moving body would start outside the picture, the camera is moved straight back. And
// the scene is first run once without drawing: if half of the moving bodies or more leave the picture during the
// run while staying together, or they stay small in it, the camera follows them instead: same direction of view,
// aimed at their middle, from the same distance, or from closer if they are small. Bodies that fly apart are not
// followed. media.json says which camera a clip used; --refresh
// records again only the scenes whose camera would now be chosen differently.

import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { GpuSdfRenderer, computeScenarioCameras } from '../src/gpu/renderer.js';
import { cameraKey } from '../web/site.js';
import { listScenes } from '../src/site_data.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? args.splice(i, 2)[1] : fallback;
};
const [width, height] = opt('--size', '960x540').split('x').map(Number);
const fps = Number(opt('--fps', '30'));
const maxSeconds = Number(opt('--max-seconds', '8'));
const minSeconds = Number(opt('--min-seconds', '2'));
const camera = opt('--camera', '');
const followName = opt('--follow', '');
if (camera && followName) throw Error('Choose one of --camera or --follow');
const preset = followName ? 'Follow ' + followName : camera;
const contacts = args.includes('--contacts');
if (contacts) args.splice(args.indexOf('--contacts'), 1);
const refresh = args.includes('--refresh');
if (refresh) args.splice(args.indexOf('--refresh'), 1);
const outDir = args.shift();
if (!outDir || width % 64 !== 0) {
  console.error('usage: node scripts/render_media.mjs OUT_DIR [--size WxH (W a multiple of 64)] [--fps N] [--min-seconds S] [--max-seconds S] [--camera NAME | --follow BODY] [--contacts] [--refresh] [scene ids...]');
  process.exit(2);
}
fs.mkdirSync(outDir, { recursive: true });
const wanted = new Set(args);
const scenes = listScenes(ROOT).filter((s) => wanted.size === 0 || wanted.has(s.id));
for (const id of wanted) if (!scenes.some(s => s.id === id)) throw Error('Unknown scene ' + id);

function ffmpeg(ffArgs) {
  const p = spawn('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', ...ffArgs], { stdio: ['pipe', 'ignore', 'inherit'] });
  const done = new Promise((resolve, reject) => {
    p.on('error', reject);
    p.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg exited ${code}`))));
  });
  const write = (buf) => new Promise((resolve) => (p.stdin.write(buf) ? resolve() : p.stdin.once('drain', resolve)));
  return { write, end: () => { p.stdin.end(); return done; } };
}
const rawIn = ['-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${width}x${height}`];
async function still(rgba, file, scale) {
  const f = ffmpeg([...rawIn, '-i', '-', '-frames:v', '1', ...(scale ? ['-vf', `scale=${scale}:-2:flags=lanczos`] : []), '-q:v', '4', file]);
  await f.write(rgba);
  await f.end();
}

// ---- camera -------------------------------------------------------------------------------------------------------
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
const aspect = width / height;
const FOLLOW_FILL = 0.75; // a following shot moves in until the moving bodies' sphere spans this much of the picture's half height

function viewOf(cam) {
  const f = unit(sub(cam.target, cam.eye)), sx = unit(cross(f, cam.up));
  return { f, sx, up: cross(sx, f), th: Math.tan(0.5 * cam.fovY), d: Math.hypot(...sub(cam.target, cam.eye)) };
}
const aimed = (cam, target, d) => {
  const { f } = viewOf(cam);
  return { ...cam, target: target.slice(), eye: target.map((t, k) => t - f[k] * d), distance: d, near: Math.max(d * 0.0015, 1e-5), far: Math.max(cam.far, d * 30) };
};
// how far a sphere reaches from the middle of the picture and how far its centre is (1 = the picture's edge), and
// how much of the picture's half height it spans
function reach(cam, c, r) {
  const { f, sx, up, th } = viewOf(cam), v = sub(c, cam.eye), depth = dot(v, f);
  if (depth <= r) return { edge: Infinity, centre: Infinity, span: Infinity };
  const y = Math.abs(dot(v, up)) / (depth * th), x = Math.abs(dot(v, sx)) / (depth * th * aspect), span = r / (depth * th);
  return { edge: Math.max(y + span, x + span / aspect), centre: Math.max(x, y), span };
}
// the bodies a shot is about: the dynamic ones the demo's framing does not leave out
function subjects(scn) {
  const skip = scn.raw?.demo?.frame_exclude ?? [];
  const idx = [];
  scn.bodies.forEach((b, i) => { if (b.motion === 'dynamic' && !skip.some((p) => b.name.startsWith(p))) idx.push(i); });
  return idx;
}
// Middle and half diagonal of the box around those bodies' bounding spheres. With eight bodies or more the box is
// trimmed: on each axis the outermost tenth at either end is left out, so that a ball shot through the scene or a
// link that has broken away does not decide the picture.
function sphereOf(scn, idx, poses) {
  const pts = [];
  for (const i of idx) {
    const o = i * 16, p = [0, 1, 2].map((k) => (poses ? poses[o + k] + poses[o + 4 + k] : scn.bodies[i].pos0[k]));
    if (p.every(Number.isFinite)) pts.push({ p, r: scn.bodies[i].boundingRadius || 0 });
  }
  const trim = pts.length >= 8 ? Math.floor(0.1 * pts.length) : 0;
  const lo = [0, 1, 2].map((k) => pts.map((q) => q.p[k] - q.r).sort((a, b) => a - b)[trim]);
  const hi = [0, 1, 2].map((k) => pts.map((q) => q.p[k] + q.r).sort((a, b) => b - a)[trim]);
  return { c: lo.map((v, k) => 0.5 * (v + hi[k])), r: 0.5 * Math.hypot(...sub(hi, lo)) };
}

async function load(s) {
  const file = path.join(ROOT, s.url);
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  await resolveShapeAssets(raw, (rel) => fs.promises.readFile(path.resolve(path.dirname(file), rel)));
  const scn = new ScenarioData(raw, file);
  const engine = await GpuSdfEngine.create(dev, scn, { deviceName: gpu.deviceName, hasTimestampQuery: false, enableSleeping: false });
  return { raw, scn, engine, totalSteps: Math.round(raw.duration / raw.dt) };
}

const gpu = await initWebGPU();
const dev = gpu.device;
const indexPath = path.join(outDir, 'media.json');
const index = fs.existsSync(indexPath) ? JSON.parse(fs.readFileSync(indexPath, 'utf8')) : { size: [width, height], fps, scenes: {} };

for (const s of scenes) {
  const t0 = Date.now();
  let { raw, scn, engine, totalSteps } = await load(s);
  const idx = subjects(scn);
  const small = idx.length > 0 && idx.length < 64;
  const views = computeScenarioCameras(scn, followName);
  let cam = preset ? views.find(v => v.name === preset) : views[0];
  if (!cam) throw Error('Missing camera ' + preset + ' in ' + s.id);
  let how = cam.name;
  let followD = 0; // distance of a following shot

  if (small && !preset && !cam.follow) {
    // 1. straight back until everything that moves starts inside the picture
    const d0 = viewOf(cam).d;
    let d = d0;
    const startsInside = (dd) => idx.every((i) => reach(aimed(cam, cam.target, dd), scn.bodies[i].pos0, scn.bodies[i].boundingRadius || 0).edge <= 0.94);
    while (!startsInside(d) && d < 1.8 * d0) d *= 1.04;
    if (d > d0) { cam = aimed(cam, cam.target, d); how += `, back x${(d / d0).toFixed(2)}`; }
    // 2. a run without drawing: do the moving bodies stay in this picture, and do they fill any of it?
    const K = 24;
    let gone = 0, widest = 0, grown = 0, r0 = 0;
    for (let k = 0; k <= K; k++) {
      const target = Math.round((k * totalSteps) / K);
      if (target > engine.stepIndex) await engine.stepBatch(target - engine.stepIndex);
      const { poses } = await engine.readState();
      const sph = sphereOf(scn, idx, poses);
      const out = idx.filter((i) => !(reach(cam, [0, 1, 2].map((c) => poses[i * 16 + c] + poses[i * 16 + 4 + c]), 0).centre <= 1)).length;
      if (k === 0) r0 = sph.r;
      gone = Math.max(gone, out / idx.length); widest = Math.max(widest, reach(cam, sph.c, sph.r).span); grown = Math.max(grown, sph.r / r0);
    }
    engine.destroy();
    ({ raw, scn, engine, totalSteps } = await load(s));
    // half of them or more out of the picture at some moment but still together (their sphere at most doubled), or
    // never a third of the picture's half height
    if ((gone >= 0.5 && grown <= 2) || widest < 1 / 3) {
      const closer = Math.max(1, FOLLOW_FILL / widest);
      followD = viewOf(cam).d / closer;
      how = closer > 1.02 ? `following, x${closer.toFixed(2)} closer` : 'following';
    }
  }
  const follow = followD > 0;
  const name = s.id + (preset ? '_' + cameraKey(preset) : '') + (contacts ? '_contacts' : '');
  const angle = preset ? preset + (contacts ? ' + contacts' : '') : 'Contacts';
  if (refresh && index.scenes[name]?.camera === how) { engine.destroy(); console.log(`${name}: camera ${how}, as recorded`); continue; }

  const renderer = new GpuSdfRenderer(dev, engine, 'rgba8unorm');
  renderer.showContacts = contacts;
  if (cam.showSpin) renderer.showSpin = true;
  const tex = dev.createTexture({ size: [width, height, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const readBuf = dev.createBuffer({ size: width * 4 * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  // one frame per step at most
  const frames = Math.max(2, Math.min(totalSteps, Math.max(Math.round(minSeconds * fps), Math.min(Math.round(raw.duration * fps), Math.round(maxSeconds * fps)))) + 1);
  const speed = raw.duration / ((frames - 1) / fps);
  const clip = ffmpeg([...rawIn, '-r', String(fps), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '27', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path.join(outDir, `${name}.mp4`)]);
  const stillAt = new Map([[0, 0], [Math.floor((frames - 1) / 2), 1], [frames - 1, 2]]);
  let aim = null; // smoothed middle of the moving bodies, for a following shot
  try {
    for (let k = 0; k < frames; k++) {
      const target = Math.round((k * totalSteps) / (frames - 1));
      if (target > engine.stepIndex) await engine.stepBatch(target - engine.stepIndex);
      if (follow) {
        const { poses } = await engine.readState();
        const { c } = sphereOf(scn, idx, poses);
        aim = aim ? aim.map((v, i) => v + 0.18 * (c[i] - v)) : c; // per frame
        cam = aimed(cam, aim, followD);
      }
      renderer.render(tex.createView(), width, height, cam);
      const enc = dev.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: tex }, { buffer: readBuf, bytesPerRow: width * 4, rowsPerImage: height }, [width, height, 1]);
      dev.queue.submit([enc.finish()]);
      await readBuf.mapAsync(GPUMapMode.READ);
      const rgba = Buffer.from(readBuf.getMappedRange().slice(0));
      readBuf.unmap();
      await clip.write(rgba);
      if (stillAt.has(k)) {
        await still(rgba, path.join(outDir, `${name}_${stillAt.get(k)}.jpg`));
        if (stillAt.get(k) === 1) await still(rgba, path.join(outDir, `${name}_thumb.jpg`), 480);
      }
    }
    await clip.end();
  } finally {
    readBuf.destroy();
    tex.destroy();
    renderer.destroy();
    engine.destroy();
  }
  index.scenes[name] = {
    ...((preset || contacts) && { scene: s.id, preset: angle }),
    ...(followName && { follow: followName }),
    frames, speed: Number(speed.toFixed(3)), seconds: Number(((frames - 1) / fps).toFixed(2)), camera: how, bytes: fs.statSync(path.join(outDir, `${name}.mp4`)).size };
  fs.writeFileSync(indexPath, JSON.stringify(index, null, 1));
  console.log(`${name}: ${frames} frames, x${speed.toFixed(2)}, ${(index.scenes[name].bytes / 1024).toFixed(0)} kB, ${((Date.now() - t0) / 1000).toFixed(1)} s, camera ${how}`);
}
process.exit(0);
