#!/usr/bin/env node
// Shared-Kernel Offscreen WebGPU PNG Renderer (`scripts/render_audit.js`).
// Renders exact instanced WGSL SDF raymarched frames using the identical `GpuSdfRenderer`
// and `GpuSdfEngine` modules run by `./sdf-sim` and `web/demo/app.js`.
//
// Usage:
//   node scripts/render_audit.js scenarios/14_gyroid_stack_100k.json out_dir [--times 0,0.75,1.5] [--preset 0]

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { initWebGPU } from '../src/gpu/device.js';
import { ScenarioData } from '../src/core/scenario.js';
import { resolveShapeAssets } from '../src/core/shape_assets.js';
import { GpuSdfEngine } from '../src/gpu/engine.js';
import { GpuSdfRenderer, computeScenarioCameras } from '../src/gpu/renderer.js';

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(typeStr, data) {
  const type = Buffer.from(typeStr, 'ascii');
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([type, data])), 0);
  return Buffer.concat([len, type, data, crcBuf]);
}

export function encodeRgbaToPng(rgba, width, height, bytesPerRow) {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const rawScanlines = Buffer.alloc(height * (1 + width * 4));
  for (let y = 0; y < height; y++) {
    const dstRow = y * (1 + width * 4);
    rawScanlines[dstRow] = 0; // filter None
    const srcRow = y * bytesPerRow;
    rawScanlines.set(rgba.subarray(srcRow, srcRow + width * 4), dstRow + 1);
  }
  const idat = zlib.deflateSync(rawScanlines, { level: 6 });
  return Buffer.concat([sig, pngChunk('IHDR', ihdr), pngChunk('IDAT', idat), pngChunk('IEND', Buffer.alloc(0))]);
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length < 2) {
    console.error('Usage: node scripts/render_audit.js SCENARIO.json OUT_DIR [--times t0,t1,...] [--preset idx] [--size WxH] [--spin] [--cutaway] [--contacts]');
    process.exit(1);
  }

  const scenarioPath = args[0];
  const outDir = args[1];
  let timesSpec = null;
  let presetIdx = 0;
  let width = 960;
  let height = 600;
  let showContacts = false;

  for (let i = 2; i < args.length; i++) {
    if (args[i] === '--times' && args[i + 1]) {
      timesSpec = args[++i].split(',').map(Number);
    } else if (args[i] === '--preset' && args[i + 1]) {
      presetIdx = Number(args[++i]) | 0;
    } else if (args[i] === '--size' && args[i + 1]) {
      const [w, h] = args[++i].split('x').map(Number);
      width = w | 0;
      height = h | 0;
    } else if (args[i] === '--contacts') {
      showContacts = true;
    }
  }

  fs.mkdirSync(outDir, { recursive: true });
  const raw = JSON.parse(fs.readFileSync(scenarioPath, 'utf8'));
  await resolveShapeAssets(raw, (rel) => fs.promises.readFile(path.resolve(path.dirname(scenarioPath), rel)));
  const scenario = new ScenarioData(raw, scenarioPath);
  const targets = timesSpec ?? [0.0];

  const gpu = await initWebGPU();
  const dev = gpu.device;
  const engine = await GpuSdfEngine.create(dev, scenario, {
    deviceName: gpu.deviceName,
    hasTimestampQuery: false,
    enableSleeping: false,
  });
  const renderer = new GpuSdfRenderer(dev, engine, 'rgba8unorm');
  renderer.showContacts = showContacts;
  if (args.includes('--spin')) renderer.showSpin = true;
  const presets = computeScenarioCameras(scenario);
  const cam = args.includes('--cutaway') ? presets.find(p => p.cutaway) : presets[Math.min(presetIdx, presets.length - 1)];
  if (!cam) throw new Error('The scene has no matching camera preset');
  if (cam.showSpin) renderer.showSpin = true;

  const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
  const tex = dev.createTexture({
    size: [width, height, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const readBuf = dev.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });

  try {
    for (const targetTime of targets) {
      const targetStep = Math.round(targetTime / scenario.dt);
      if (targetStep > engine.stepIndex) {
        await engine.stepBatch(targetStep - engine.stepIndex);
      }

      renderer.render(tex.createView(), width, height, cam);
      const enc = dev.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: tex }, { buffer: readBuf, bytesPerRow, rowsPerImage: height }, [width, height, 1]);
      dev.queue.submit([enc.finish()]);

      await readBuf.mapAsync(GPUMapMode.READ);
      const rgba = new Uint8Array(readBuf.getMappedRange().slice(0));
      readBuf.unmap();

      const png = encodeRgbaToPng(rgba, width, height, bytesPerRow);
      const tag = `t${targetTime.toFixed(2).replace('.', 'p')}`;
      const outPath = path.join(outDir, `${scenario.id}_${tag}.png`);
      fs.writeFileSync(outPath, png);
      console.log(`Rendered ${outPath} (${width}x${height}, step=${engine.stepIndex}, preset="${cam.name}")`);
    }
  } finally {
    readBuf.destroy();
    tex.destroy();
    renderer.destroy();
    engine.destroy();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
