#!/usr/bin/env node
// Records every scene with the engine's own renderer, headless: a short clip of the whole run and three stills
// (start, middle, end). The pages show these wherever a browser has no WebGPU.
//
//   node scripts/render_media.mjs OUT_DIR [--size 960x540] [--fps 30] [--max-seconds 8] [--contacts] [scene ids...]
//
// Each scene is simulated here from its file (the same kernels as ./sdf-sim, not a replay of a trajectory) and
// drawn with the demo's first camera preset. A run longer than --max-seconds is played faster so that the clip
// covers all of it; the factor is recorded in OUT_DIR/media.json. With --contacts the renderer's contact overlay
// is on and the files are named ID_contacts.*. Needs ffmpeg on the PATH.

import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { GpuSdfRenderer, computeScenarioCameras } from '../src/gpu/renderer.js';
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
const contacts = args.includes('--contacts');
if (contacts) args.splice(args.indexOf('--contacts'), 1);
const outDir = args.shift();
if (!outDir || width % 64 !== 0) {
  console.error('usage: node scripts/render_media.mjs OUT_DIR [--size WxH (W a multiple of 64)] [--fps N] [--max-seconds S] [--contacts] [scene ids...]');
  process.exit(2);
}
fs.mkdirSync(outDir, { recursive: true });
const wanted = new Set(args);
const scenes = listScenes(ROOT).filter((s) => wanted.size === 0 || wanted.has(s.id));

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

const gpu = await initWebGPU();
const dev = gpu.device;
const indexPath = path.join(outDir, 'media.json');
const index = fs.existsSync(indexPath) ? JSON.parse(fs.readFileSync(indexPath, 'utf8')) : { size: [width, height], fps, scenes: {} };

for (const s of scenes) {
  const t0 = Date.now();
  const file = path.join(ROOT, s.url);
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  await resolveShapeAssets(raw, (rel) => fs.promises.readFile(path.resolve(path.dirname(file), rel)));
  const scn = new ScenarioData(raw, file);
  const engine = await GpuSdfEngine.create(dev, scn, { deviceName: gpu.deviceName, hasTimestampQuery: false, enableSleeping: false });
  const renderer = new GpuSdfRenderer(dev, engine, 'rgba8unorm');
  renderer.showContacts = contacts;
  const name = contacts ? `${s.id}_contacts` : s.id;
  const cam = computeScenarioCameras(scn)[0];
  const tex = dev.createTexture({ size: [width, height, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const readBuf = dev.createBuffer({ size: width * 4 * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  const totalSteps = Math.round(raw.duration / raw.dt);
  const frames = Math.max(2, Math.min(Math.round(raw.duration * fps), Math.round(maxSeconds * fps)) + 1);
  const speed = raw.duration / ((frames - 1) / fps);
  const clip = ffmpeg([...rawIn, '-r', String(fps), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '27', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path.join(outDir, `${name}.mp4`)]);
  const stillAt = new Map([[0, 0], [Math.floor((frames - 1) / 2), 1], [frames - 1, 2]]);
  try {
    for (let k = 0; k < frames; k++) {
      const target = Math.round((k * totalSteps) / (frames - 1));
      if (target > engine.stepIndex) await engine.stepBatch(target - engine.stepIndex);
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
  index.scenes[name] = { frames, speed: Number(speed.toFixed(3)), seconds: Number(((frames - 1) / fps).toFixed(2)), camera: cam.name, bytes: fs.statSync(path.join(outDir, `${name}.mp4`)).size };
  fs.writeFileSync(indexPath, JSON.stringify(index, null, 1));
  console.log(`${name}: ${frames} frames, x${speed.toFixed(2)}, ${(index.scenes[name].bytes / 1024).toFixed(0)} kB, ${((Date.now() - t0) / 1000).toFixed(1)} s`);
}
process.exit(0);
