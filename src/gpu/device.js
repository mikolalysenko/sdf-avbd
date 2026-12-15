// Shared WebGPU Device initializer for both Browser (`navigator.gpu`) and Node.js (`webgpu` Dawn).

let _cachedContext = null;

export async function initWebGPU(options = {}) {
  if (_cachedContext && !options.forceNew) {
    return _cachedContext;
  }

  let gpuRoot = typeof navigator !== 'undefined' && navigator.gpu ? navigator.gpu : null;

  if (!gpuRoot) {
    // Node.js native Dawn WebGPU backend — MUST retain gpuRoot globally so V8 GC never frees wgpu::Instance!
    const dawnPkg = 'webgpu';
    const dawnModule = await import(dawnPkg);
    if (dawnModule.globals) {
      Object.assign(globalThis, dawnModule.globals);
    }
    if (!globalThis.__sdpDawnGpuRoot) {
      globalThis.__sdpDawnGpuRoot = dawnModule.create(options.dawnFlags ?? []);
    }
    gpuRoot = globalThis.__sdpDawnGpuRoot;
  }

  const adapter = await gpuRoot.requestAdapter({
    powerPreference: 'high-performance',
  });
  if (!adapter) {
    throw new Error('Failed to acquire WebGPU adapter');
  }

  const info = adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
  const deviceLabel = formatAdapterName(info);

  const features = [];
  for (const f of ['timestamp-query', 'subgroups']) if (adapter.features.has(f)) features.push(f);

  const lim = adapter.limits;
  const requiredLimits = {
    maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
    maxBufferSize: lim.maxBufferSize,
    maxStorageBuffersPerShaderStage: lim.maxStorageBuffersPerShaderStage,
    maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup: lim.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupSizeX: lim.maxComputeWorkgroupSizeX,
  };

  const device = await adapter.requestDevice({
    requiredFeatures: features,
    requiredLimits,
  });

  if (features.includes('subgroups')) laneWidths.set(device, await measureLaneWidth(device, info));

  _cachedContext = {
    gpuRoot,
    adapter,
    device,
    deviceName: deviceLabel,
    hasTimestampQuery: features.includes('timestamp-query'),
    limits: device.limits,
  };
  return _cachedContext;
}

// Invocations of one body the solver may share out within a subgroup: the smallest subgroup size (at most 32), when
// subgroup invocations are numbered like local_invocation_index (checked once on the device), else 1.
const laneWidths = new WeakMap();
export const laneWidth = (device) => laneWidths.get(device) ?? 1;

async function measureLaneWidth(device, info) {
  const min = Math.min(32, info.subgroupMinSize ?? device.adapterInfo?.subgroupMinSize ?? 0);
  if (!(min >= 2)) return 1;
  const module = device.createShaderModule({ code: `enable subgroups;
@group(0) @binding(0) var<storage, read_write> o: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(subgroup_invocation_id) sid: u32) {
  o[li] = select(0u, 1u, li % ${min}u == sid % ${min}u);
}` });
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
  const out = device.createBuffer({ size: 1024, usage });
  const read = device.createBuffer({ size: 1024, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const entries = [{ binding: 0, resource: { buffer: out } }];
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
  pass.dispatchWorkgroups(1);
  pass.end();
  enc.copyBufferToBuffer(out, 0, read, 0, 1024);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const ok = new Uint32Array(read.getMappedRange()).every((v) => v === 1);
  read.unmap();
  out.destroy();
  read.destroy();
  return ok ? min : 1;
}

function formatAdapterName(info) {
  if (!info) return 'WebGPU Device';
  if (info.device && info.device !== '') {
    return String(info.device)
      .split('-')
      .map((s) => (s.length <= 2 && /^m\d$/i.test(s) ? s.toUpperCase() : s.charAt(0).toUpperCase() + s.slice(1)))
      .join(' ');
  }
  if (info.description) return String(info.description);
  if (info.vendor) return String(info.vendor);
  return 'WebGPU Device';
}

// 1D up to 65535 workgroups, else rows of exactly 32768 (the shaders' flat_id relies on it)
export function dispatch2DDims(totalItems, workgroupSize) {
  const totalGroups = Math.max(1, Math.ceil(totalItems / workgroupSize));
  if (totalGroups <= 65535) {
    return [totalGroups, 1, 1];
  }
  const gx = 32768;
  const gy = Math.ceil(totalGroups / gx);
  return [gx, gy, 1];
}
