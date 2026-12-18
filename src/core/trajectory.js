// Streaming binary trajectory writer (`sdp-trajectory-bin-1`) for Node.js CLI (`./sdf-sim`).
// Stream raw little-endian frames without building a whole trajectory in memory.

import fs from 'node:fs';
import path from 'node:path';
import { needsSplitOrigin } from './math.js';

export function trajectoryArray(dtype = 'float32') {
  if (dtype === 'float32') return Float32Array;
  if (dtype === 'float64') return Float64Array;
  throw Error(`Unsupported trajectory dtype: ${dtype}`);
}

export class BinaryTrajectoryWriter {
  constructor(scenario, outputStem) {
    this.scenario = scenario;
    this.outputStem = outputStem;
    this.jsonPath = `${outputStem}.json`;
    this.binPath = `${outputStem}.bin`;
    this.binFilename = path.basename(this.binPath);

    fs.mkdirSync(path.dirname(path.resolve(this.jsonPath)), { recursive: true });
    this.dynBodies = scenario.dynamicInScenarioOrder;
    this.numDyn = this.dynBodies.length;
    this.allRigid = this.dynBodies.every((b) => b.m === 0);

    let floatsPerFrame = 0;
    for (const b of this.dynBodies) {
      floatsPerFrame += 13 + 2 * b.m;
    }
    this.floatsPerFrame = floatsPerFrame;
    this.dtype = this.dynBodies.some(needsSplitOrigin) ? 'float64' : 'float32';
    const ArrayType = trajectoryArray(this.dtype);
    // A frame may straddle two blocks. Carry its unflushed suffix forward.
    this.blockFloats = 65536 / ArrayType.BYTES_PER_ELEMENT;
    this.frameBuf = new ArrayType(this.blockFloats - 1 + floatsPerFrame);
    this.bufferedFloats = 0;
    this.framesWritten = 0;
    this.bytesWritten = 0;
    this.fd = fs.openSync(this.binPath, 'w');
  }

  /**
   * Append one output frame from GPU-readback arrays:
   * - poseData: Float32Array of stride 16 per gpuIndex:
   *     [home_x, home_y, home_z, pad, delta_x, delta_y, delta_z, pad, qw, qx, qy, qz, s0, s1, s2, s3]
   * - velData: Float32Array of stride 12 per gpuIndex:
   *     [vx, vy, vz, pad, wx, wy, wz, pad, sdot0, sdot1, sdot2, sdot3]
   */
  writeFrameFromGpuState(poseData, velData) {
    if (this.framesWritten >= this.scenario.nFrames) throw new Error('Too many trajectory frames');
    const out = this.frameBuf;
    let dst = this.bufferedFloats;
    const dyn = this.dynBodies;
    const N = this.numDyn;

    for (let j = 0; j < N; j++) {
      const b = dyn[j];
      const gi = b.gpuIndex;
      const pOff = gi * 16;
      const vOff = gi * 12;

      // Reconstruct world position in f64 before converting to the output type.
      out[dst + 0] = poseData[pOff + 0] + poseData[pOff + 4];
      out[dst + 1] = poseData[pOff + 1] + poseData[pOff + 5];
      out[dst + 2] = poseData[pOff + 2] + poseData[pOff + 6];

      // Normalize quaternion cleanly
      let qw = poseData[pOff + 8];
      let qx = poseData[pOff + 9];
      let qy = poseData[pOff + 10];
      let qz = poseData[pOff + 11];
      const qn = Math.hypot(qw, qx, qy, qz);
      if (!(qn > 0) || !Number.isFinite(qn)) {
        throw new Error(`Invalid quaternion in frame ${this.framesWritten} for ${b.name}`);
      }
      out[dst + 3] = qw / qn;
      out[dst + 4] = qx / qn;
      out[dst + 5] = qy / qn;
      out[dst + 6] = qz / qn;

      out[dst + 7] = velData[vOff + 0];
      out[dst + 8] = velData[vOff + 1];
      out[dst + 9] = velData[vOff + 2];
      out[dst + 10] = velData[vOff + 4];
      out[dst + 11] = velData[vOff + 5];
      out[dst + 12] = velData[vOff + 6];
      dst += 13;

      const m = b.m;
      if (m > 0) {
        for (let k = 0; k < m; k++) out[dst + k] = poseData[pOff + 12 + k];
        for (let k = 0; k < m; k++) out[dst + m + k] = velData[vOff + 8 + k];
        dst += 2 * m;
      }
    }

    this.bufferedFloats = dst;
    if (dst >= this.blockFloats) this.flush(dst - dst % this.blockFloats);
    this.framesWritten++;
  }

  flush(count = this.bufferedFloats) {
    const bytes = new Uint8Array(this.frameBuf.buffer, 0, count * this.frameBuf.BYTES_PER_ELEMENT);
    for (let offset = 0; offset < bytes.length;) {
      const written = fs.writeSync(this.fd, bytes, offset, bytes.length - offset, this.bytesWritten);
      if (!written) throw new Error(`No progress writing ${this.binPath} at byte ${this.bytesWritten}`);
      this.bytesWritten += written;
      offset += written;
    }
    this.frameBuf.copyWithin(0, count, this.bufferedFloats);
    this.bufferedFloats -= count;
  }

  close() {
    if (this.fd < 0) return;
    fs.closeSync(this.fd);
    this.fd = -1;
  }

  finish(stats) {
    try {
      if (this.framesWritten !== this.scenario.nFrames) {
        throw new Error(`Expected ${this.scenario.nFrames} frames written, got ${this.framesWritten}`);
      }
      this.flush();
      fs.fsyncSync(this.fd);
      const expected = this.framesWritten * this.floatsPerFrame * this.frameBuf.BYTES_PER_ELEMENT;
      if (fs.fstatSync(this.fd).size !== expected) throw new Error(`Trajectory length mismatch in ${this.binPath}`);
    } finally {
      this.close();
    }
    const header = {
      format: 'sdp-trajectory-bin-1',
      scenario_id: this.scenario.id,
      dtype: this.dtype,
      binary_file: this.binFilename,
      bodies: '@scenario_dynamic',
      coord_counts: null,
      times: Array.from(this.scenario.times),
      stats,
    };
    fs.writeFileSync(this.jsonPath, JSON.stringify(header, null, 2) + '\n');
  }
}
