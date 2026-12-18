// Shared WebGPU Instanced Deformed-SDF Raymarcher + Contact/Joint Overlay Renderer.
// Executes identically in Browser (`navigator.gpu` canvas) and Node.js (`webgpu` offscreen texture).

import { fmtF32 } from '../core/math.js';
import { GRID_BINDING } from '../core/shapes.js';
import { WGSL_COMMON, WGSL_SPLIT_ORIGINS, sweepEndpointWgsl } from './wgsl_common.js';
import { RIGID_STRIDE, WGSL_RIGID_ROW } from './rigid_row.js';
import { wgslBindings } from './wgsl_bindings.js';

const RO = 'read-only-storage';
const XYZ = [0, 1, 2];
const SUN_DIR = normalize3([0.52, -0.62, 0.85]);

// The live view and the recorder use the same stripe for measuring
// screw lead. Authors can still opt in or out through the demo config.
export function spinMarkerDefault(raw) {
  return raw?.demo?.show_spin ?? raw?.checks?.some(c => c.type === 'screw_lead') ?? false;
}

export class GpuSdfRenderer {
  /**
   * @param {GPUDevice} device
   * @param {import('./engine.js').GpuSdfEngine} engine
   * @param {GPUTextureFormat} colorFormat
   */
  constructor(device, engine, colorFormat = 'rgba8unorm', deferred = null) {
    this.device = device;
    this.engine = engine;
    this.colorFormat = colorFormat;
    this.depthFormat = 'depth32float';
    this.showContacts = false;
    this.showJoints = true;
    this.showSpin = spinMarkerDefault(engine.scenario.raw);
    this._depthTex = null;
    this._depthW = 0;
    this._depthH = 0;
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;

    // Camera + lighting uniform buffer (256 bytes)
    this.bufCam = device.createBuffer({
      label: 'render_cam_uniform',
      size: 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._camData = new Float32Array(64);

    const skyModule = device.createShaderModule({ label: 'sky_bg_shader', code: SKY_WGSL });
    this.bglSky = this._layout(null, VF, ['uniform']);
    const [pipeSky] = this._descriptors(skyModule, this.bglSky, [
      [null, 'vs_main', 'fs_main', { topology: 'triangle-list' }, false, 'always'],
    ]);
    this.bgSky = this._group(this.bglSky, [this.bufCam]);

    const sdfModule = device.createShaderModule({ label: 'sdf_raymarch_module', code: sdfWgsl(engine) });
    this.bglSdf = this._layout('sdf_render_bgl', VF, ['uniform', RO, RO, RO], engine.bufSdfGrids);
    const culled = { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' };
    const [pipeSdf] = this._descriptors(sdfModule, this.bglSdf, [
      ['sdf_raymarch_pipe', 'vs_sdf', 'fs_sdf', culled, true, 'less'],
    ]);

    // Joint anchors for vs_joints, 48 bytes each: i32 body a, body b, has spring; f32 pa.xyz at +16, pb.xyz at +32
    const joints = engine.scenario.joints;
    const jointRaw = new ArrayBuffer(Math.max(1, joints.length) * 48);
    const jI32 = new Int32Array(jointRaw);
    const jF32 = new Float32Array(jointRaw);
    joints.forEach((j, i) => {
      jI32.set([j.aGpuIdx, j.bGpuIdx, j.hasSpring ? 1 : 0], i * 12);
      for (let k = 0; k < 3; k++) {
        jF32[i * 12 + 4 + k] = j.pa[k];
        jF32[i * 12 + 8 + k] = j.pb[k];
      }
    });
    this.bufJointVis = device.createBuffer({
      label: 'joint_vis',
      size: Math.max(64, jointRaw.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.bufJointVis, 0, new Uint8Array(jointRaw));

    const overlayModule = device.createShaderModule({ label: 'overlay_lines_module', code: overlayWgsl(engine) });
    this.bglOverlay = this._layout('overlay_bgl', GPUShaderStage.VERTEX, ['uniform', RO, RO, RO, RO, RO]);
    const lines = { topology: 'line-list' };
    const [pipeContactLines, pipeJointLines] = this._descriptors(overlayModule, this.bglOverlay, [
      ['contact_lines_pipe', 'vs_contacts', 'fs_lines', { topology: 'triangle-list' }, false, 'less-equal'],
      ['joint_lines_pipe', 'vs_joints', 'fs_lines', lines, false, 'always'],
    ]);

    const pipelines = { pipeSky, pipeSdf, pipeContactLines, pipeJointLines };
    for (const [name, descriptor] of Object.entries(pipelines)) {
      if (deferred) deferred.push([name, descriptor]);
      else this[name] = device.createRenderPipeline(descriptor);
    }
    this.rebuildBindGroup();
  }

  // Keep the preview interactive until even the ray marcher can draw. The
  // synchronous API may defer expensive compilation until the first frame.
  static async create(device, engine, colorFormat) {
    const descriptors = [];
    const renderer = new GpuSdfRenderer(device, engine, colorFormat, descriptors);
    try {
      await Promise.all(descriptors.map(async ([name, descriptor]) => {
        renderer[name] = await device.createRenderPipelineAsync(descriptor);
      }));
      return renderer;
    } catch (error) {
      renderer.destroy();
      throw error;
    }
  }

  /** Bind group layout: buffers of the given types at bindings 0.., and the SDF grid atlas if `grid` is set. */
  _layout(label, visibility, types, grid = null) {
    const entries = types.map((type, binding) => ({ binding, visibility, buffer: { type } }));
    if (grid) entries.push({ binding: GRID_BINDING, visibility, buffer: { type: RO } });
    return this.device.createBindGroupLayout({ ...(label && { label }), entries });
  }

  _group(layout, buffers, grid = null) {
    const entries = buffers.map((buffer, binding) => ({ binding, resource: { buffer } }));
    if (grid) entries.push({ binding: GRID_BINDING, resource: { buffer: grid } });
    return this.device.createBindGroup({ layout, entries });
  }

  /** One pipeline layout over `bgl`; a pipeline per [label, vs, fs, primitive, depth write, depth compare]. */
  _descriptors(module, bgl, specs) {
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    return specs.map(([label, vs, fs, primitive, depthWriteEnabled, depthCompare]) => ({
      ...(label && { label }),
      layout,
      vertex: { module, entryPoint: vs },
      fragment: { module, entryPoint: fs, targets: [{ format: this.colorFormat }] },
      primitive,
      depthStencil: { format: this.depthFormat, depthWriteEnabled, depthCompare },
    }));
  }

  rebuildBindGroup() {
    const eng = this.engine;
    const bufs = [this.bufCam, eng.bufPosesCurr, eng.bufBodyStatic, eng.bufWorldAabbs];
    this.bgSdf = this._group(this.bglSdf, bufs, eng.bufSdfGrids);
    this._rebuildOverlayBindGroup();
    this.engine.onBuffersRebuilt = () => {
      if (!this._destroyed) this._rebuildOverlayBindGroup();
    };
  }

  _rebuildOverlayBindGroup() {
    const eng = this.engine;
    this.bgOverlay = this._group(this.bglOverlay, [
      this.bufCam, eng.bufPosesCurr, eng.bufBodyStatic, eng.bufContactsHot, eng.bufPairWs, this.bufJointVis,
    ]);
  }

  _ensureDepth(width, height) {
    if (this._depthTex && this._depthW === width && this._depthH === height) return;
    if (this._depthTex) this._depthTex.destroy();
    this._depthTex = this.device.createTexture({
      label: 'sdf_depth_tex',
      size: [width, height, 1],
      format: this.depthFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this._depthW = width;
    this._depthH = height;
  }

  /** Render current GPU engine state into `targetView` (zero CPU pose readback). */
  render(targetView, width, height, camera) {
    const { numBodies, joints } = this.engine.scenario;
    this._ensureDepth(width, height);
    // Round the high part once, then send only small eye and target
    // coordinates through the view matrix. The GPU subtracts that same
    // high part from each pose and sweep before adding its residual.
    const origin = this.engine.splitOrigins ? camera.target.map(Math.fround) : [0, 0, 0];
    const eye = sub3(camera.eye, origin);
    const local = { eye, target: sub3(camera.target, origin), up: camera.up,
      near: camera.near, far: camera.far, fovY: camera.fovY };
    const { viewProj, invViewProj } = computeCameraMatrices(local, width / Math.max(1, height));
    const c = this._camData;
    c.set(viewProj, 0);
    c.set(invViewProj, 16);
    c.set([...eye, this.engine.simTime], 32);
    c.set([width, height, camera.near, camera.far], 36);
    // Grazing rays across shallow relief need more iterations than
    // direct hits. Keep a shorter budget for the massive ensembles.
    c.set([...SUN_DIR, numBodies > 8192 ? 28.0 : numBodies > 1024 ? 56.0 : 128.0], 40);
    // Track directly from the rendered pose buffer. While dragging,
    // keep the view fixed in the frame in which the pick was made.
    const follow = camera.follow;
    if (follow && !camera.hold) c.set([...sub3(follow.origin, origin), follow.index + 1], 44);
    else c.set([...(camera.hold ?? [0, 0, 0]), 0], 44);
    c[48] = Number(this.showSpin);
    // Plane through the orbit target, perpendicular to the view.
    // Distances stay local, even for an assembly far from the origin.
    c[49] = camera.cutaway ? len3(sub3(camera.target, camera.eye)) : 0;
    c[50] = 2 * c[49] * Math.tan(camera.fovY / 2) / height;
    c[51] = 2 * Math.tan(camera.fovY / 2) / height;
    c.set(origin, 52);
    this.device.queue.writeBuffer(this.bufCam, 0, c);

    const enc = this.device.createCommandEncoder({ label: 'render_frame' });
    const pass = enc.beginRenderPass({
      colorAttachments: [
        { view: targetView, clearValue: { r: 0.07, g: 0.09, b: 0.12, a: 1.0 }, loadOp: 'clear', storeOp: 'store' },
      ],
      depthStencilAttachment: {
        view: this._depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    const draw = (pipeline, group, vertices, instances) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.draw(vertices, instances, 0, 0);
    };
    draw(this.pipeSky, this.bgSky, 3, 1);
    if (numBodies > 0) draw(this.pipeSdf, this.bgSdf, 36, numBodies);
    if (this.showJoints && joints.length > 0) draw(this.pipeJointLines, this.bgOverlay, 2, joints.length);
    if (this.showContacts) draw(this.pipeContactLines, this.bgOverlay, 18, Math.min(this.engine.maxContacts, 32768));
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  destroy() {
    this._destroyed = true;
    if (this.engine.onBuffersRebuilt) this.engine.onBuffersRebuilt = null;
    this._depthTex?.destroy();
    this.bufCam.destroy();
    this.bufJointVis.destroy();
  }
}

// Camera + lighting uniform of every pass (render() fills it).
const CAM_UNIFORM = /* wgsl */ `
struct CamUniform {
  view_proj: mat4x4<f32>,
  inv_view_proj: mat4x4<f32>,
  cam_pos: vec4<f32>,      // xyz = eye, w = sim_time
  viewport: vec4<f32>,     // xy = width,height, z = near, w = far
  sun_dir: vec4<f32>,      // xyz = unit sun dir, w = max_steps
  follow: vec4<f32>,       // xyz = original position, w = 1 + pose index (0 for a fixed offset)
  show_spin: f32,
  cut_depth: f32,
  cut_pixel: f32,
  pixel_slope: f32,         // world size of one pixel per unit of view depth
  origin: vec3f,
};
`;

const cameraOffsetWgsl = split => /* wgsl */ `
fn render_home(home: vec3f) -> vec3f {
  return ${split ? 'home_difference(home, cam.origin)' : 'home'};
}

fn render_position(p: BodyPose) -> vec3f {
  return render_home(p.home.xyz) + p.delta.xyz;
}

fn camera_offset() -> vec3f {
  if (cam.follow.w == 0.) { return cam.follow.xyz; }
  let p = poses[u32(cam.follow.w) - 1u];
  return (render_home(p.home.xyz) - cam.follow.xyz) + p.delta.xyz;
}
`;

// Background sky gradient full-screen triangle
const SKY_WGSL = /* wgsl */ `
${CAM_UNIFORM}
${wgslBindings('U cam: CamUniform')}

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var out: VsOut;
  out.pos = vec4<f32>(p[vid], 0.999999, 1.0);
  out.ndc = p[vid];
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let p_far = cam.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
  let world_far = p_far.xyz / p_far.w;
  let rd = normalize(world_far - cam.cam_pos.xyz);

  // Clean studio sky gradient (z-up)
  let up = clamp(rd.z * 0.5 + 0.5, 0.0, 1.0);
  let horizon = vec3<f32>(0.13, 0.16, 0.21);
  let zenith = vec3<f32>(0.05, 0.07, 0.11);
  let nadir = vec3<f32>(0.08, 0.09, 0.11);
  var col = mix(nadir, horizon, smoothstep(0.0, 0.5, up));
  col = mix(col, zenith, smoothstep(0.5, 1.0, up));
  let sun_glow = pow(max(dot(rd, cam.sun_dir.xyz), 0.0), 48.0);
  col = col + vec3<f32>(0.18, 0.16, 0.12) * sun_glow;
  return vec4<f32>(col, 1.0);
}
`;

// Instanced world-AABB deformed SDF raymarcher
function sdfWgsl(eng) {
  const colors = eng.scenario.raw?.demo?.height_colors;
  const heightColors = Array.isArray(colors) && colors.length === 2 &&
    colors.every(v => Number.isFinite(v) && Number.isFinite(Math.fround(v))) && Math.fround(colors[1]) > Math.fround(colors[0]);
  return /* wgsl */ `
${eng.splitOrigins ? WGSL_SPLIT_ORIGINS : WGSL_COMMON}
${eng.shapeWgsl}
${eng.mapWgsl}
${CAM_UNIFORM}
${wgslBindings('U cam: CamUniform, r poses: array<BodyPose>, r body_static, r world_aabbs', eng.bodyLayout)}
${cameraOffsetWgsl(eng.splitOrigins)}
${sweepEndpointWgsl(eng.splitOrigins, eng.scenario.numBodies + 'u')}

struct VsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pt: vec3<f32>,
  @location(1) @interpolate(flat) body_idx: u32,
};

// 12 triangles (36 vertices) of unit cube [0,1]^3 with outward counter-clockwise winding
const CUBE_VERTS = array<vec3<f32>, 8>(
  vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
  vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.0, 1.0, 1.0)
);

const CUBE_INDICES = array<u32, 36>(
  0u, 2u, 1u,  0u, 3u, 2u, // -Z
  4u, 5u, 6u,  4u, 6u, 7u, // +Z
  0u, 1u, 5u,  0u, 5u, 4u, // -Y
  3u, 7u, 6u,  3u, 6u, 2u, // +Y
  0u, 4u, 7u,  0u, 7u, 3u, // -X
  1u, 2u, 6u,  1u, 6u, 5u  // +X
);

@vertex
fn vs_sdf(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
  let lo = sweep_endpoint(iid, 0u, cam.origin);
  let hi = sweep_endpoint(iid, 1u, cam.origin);
  let shift = camera_offset();
  let eye = cam.cam_pos.xyz + shift;
  let inside = all(eye >= lo - vec3<f32>(1e-3)) && all(eye <= hi + vec3<f32>(1e-3));

  // Flip triangle winding when eye is inside the AABB so back-faces render instead of front-faces
  var k = vid;
  if (inside) {
    let tri_base = (vid / 3u) * 3u;
    let rem = vid - tri_base;
    if (rem == 1u) { k = tri_base + 2u; }
    else if (rem == 2u) { k = tri_base + 1u; }
  }

  let corner = CUBE_VERTS[CUBE_INDICES[k]];
  let wp = mix(lo, hi, corner);
  var out: VsOut;
  out.clip_pos = cam.view_proj * vec4<f32>(wp - shift, 1.0);
  out.world_pt = wp;
  out.body_idx = iid;
  return out;
}

struct FsOut {
  @location(0) color: vec4<f32>,
  @builtin(frag_depth) depth: f32,
};

${heightColors ? `// Use the body origin so a tilting block changes colour as one piece.
fn height_color(height: f32) -> vec3f {
  let t = smoothstep(${fmtF32(colors[0])}, ${fmtF32(colors[1])}, height);
  return mix(vec3f(0.012, 0.109, 0.255), vec3f(0.91, 0.275, 0.012), t);
}
` : ''}
fn palette_color(bi: u32, motion_code: u32, X: vec3<f32>, feat: f32, height: f32, section: bool) -> vec3<f32> {
  if (motion_code == 2u) {
    // Static architecture / ground / bowls / rails: slate-stone with subtle spatial grid lines
    let g_scale = select(5.0, 25.0, feat < 0.05);
    let gx = abs(fract(X.x * g_scale + 0.5) - 0.5);
    let gy = abs(fract(X.y * g_scale + 0.5) - 0.5);
    let line = 1.0 - smoothstep(0.0, 0.04, min(gx, gy));
    return mix(vec3<f32>(0.28, 0.32, 0.38), vec3<f32>(0.21, 0.25, 0.30), 0.35 * line);
  }
  if (motion_code == 1u) {
    return vec3<f32>(0.85, 0.62, 0.22);
  }
  // A material-space band makes the sense of rotation visible even
  // on a symmetric body. Toggling the overlay only changes a uniform.
  if (cam.show_spin != 0.) {
    let p = X / max(1.e-8, length(X));
    let ink = vec3f(0.004, 0.009, 0.024);
    let edge = abs(p.x - 0.15);
    let trim = mix(vec3f(0.96), ink, smoothstep(0.09, 0.135, edge));
    ${heightColors ? 'let paint = height_color(height);' :
`let colors = array<vec3f, 6>(vec3f(0.01, 0.34, 0.23), vec3f(0.69, 0.085, 0.025),
      vec3f(0.01, 0.16, 0.57), vec3f(0.8, 0.36, 0.015), vec3f(0.01, 0.34, 0.23), vec3f(0.01, 0.26, 0.58));
    let paint = colors[bi % 6u];`}
    if (section) { return paint; } // Keep the rotation stripe on the outer surface.
    let base = mix(trim, paint, smoothstep(0.175, 0.225, edge));
    return mix(base, ink, smoothstep(0.954, 0.97, p.z));
  }
${heightColors ? '  return height_color(height);' :
`  // Golden-ratio hue variation with a subtle rest-space orientation stripe.
  let h = fract(f32(bi) * 0.61803398875 + 0.13);
  let c1 = vec3<f32>(0.90, 0.42, 0.26);
  let c2 = vec3<f32>(0.24, 0.68, 0.86);
  let c3 = vec3<f32>(0.42, 0.80, 0.48);
  let c4 = vec3<f32>(0.92, 0.74, 0.26);
  var base = mix(c1, c2, clamp(h * 3.0, 0.0, 1.0));
  base = mix(base, c3, clamp(h * 3.0 - 1.0, 0.0, 1.0));
  base = mix(base, c4, clamp(h * 3.0 - 2.0, 0.0, 1.0));

  if (section) { return base; }
  let stripe_f = 1.5 / max(feat, 1e-4);
  let band = sign(sin(X.x * stripe_f) * sin(X.y * stripe_f + 0.4) + 0.15 * cos(X.z * stripe_f));
  return base * (0.92 + 0.08 * band);`}
}

@fragment
fn fs_sdf(in: VsOut) -> FsOut {
  let bi = in.body_idx;
  let lo = sweep_endpoint(bi, 0u, cam.origin);
  let hi = sweep_endpoint(bi, 1u, cam.origin);

  let shift = camera_offset();
  let ro = cam.cam_pos.xyz + shift;
  let rd = normalize(in.world_pt - ro);
  let inv_rd = 1.0 / select(rd, sign(rd) * 1e-8 + vec3<f32>(1e-8), abs(rd) < vec3<f32>(1e-8));

  let t0v = (lo - ro) * inv_rd;
  let t1v = (hi - ro) * inv_rd;
  let tmin_v = min(t0v, t1v);
  let tmax_v = max(t0v, t1v);
  // Perspective clip w measures forward depth. Advance each ray
  // to the section before tracing either rigid or deforming fields.
  let forward = (cam.view_proj * vec4f(rd, 0.)).w;
  let cut = cam.cut_depth / max(forward, 1e-8);
  let t_enter = max(max(tmin_v.x, max(tmin_v.y, tmin_v.z)), max(0.0002, cut));
  let t_exit = min(tmax_v.x, min(tmax_v.y, tmax_v.z));

  if (t_exit < t_enter) {
    discard;
  }

  let pose = poses[bi];
  let st = body_props(bi);
  let shape_id = st.info.x;
  let meta_y = st.info.y;
  let mode_group = meta_y & 0xffu;
  let m_modes = (meta_y >> 8u) & 0xffu;
  let motion_code = (meta_y >> 16u) & 0xffu;

  let c_body = render_position(pose);
  let q_body = pose.quat;
  let s_body = pose.s;
  let sim_t = cam.cam_pos.w;
  let feat = st.bbox_h_feat.w;
  let hit_eps = clamp(0.0015 * feat, 1e-6, 5e-4);
  let inv_lip = 0.92 / max(st.lame_vol.w, 1.0);
  let max_steps = u32(cam.sun_dir.w);

  // Transform ray into body-local coordinates Y(t) = y_ro + t * y_rd
  let y_ro = q_rot_inv(q_body, ro - c_body);
  let y_rd = q_rot_inv(q_body, rd);

  var t = t_enter;
  var hit = false;
  var X_hit = vec3<f32>(0.0);

  if (m_modes == 0u) {
    // Fast rigid path: straight line in rest space
    for (var step = 0u; step < max_steps; step = step + 1u) {
      let X = y_ro + t * y_rd;
      let d = eval_shape(shape_id, X, s_body, sim_t);
      if (d <= hit_eps) {
        hit = true;
        X_hit = X;
        break;
      }
      t = t + max(d * inv_lip, hit_eps * 0.5);
      if (t > t_exit) { break; }
    }
  } else {
    // Deformable pullback path: invert Phi(X, s) = Y(t)
    let a_exp = map_exp_diag(mode_group, s_body);
    let def_scale = 1.0 / max(max(1.0 / a_exp.x, max(1.0 / a_exp.y, 1.0 / a_exp.z)), 1.0);
    for (var step = 0u; step < max_steps; step = step + 1u) {
      let Y = y_ro + t * y_rd;
      let X = map_inverse(mode_group, Y, s_body);
      let d = eval_shape(shape_id, X, s_body, sim_t) * def_scale;
      if (d <= hit_eps) {
        hit = true;
        X_hit = X;
        break;
      }
      t = t + max(d * inv_lip * 0.75, hit_eps * 0.5);
      if (t > t_exit) { break; }
    }
  }

  if (!hit) {
    discard;
  }

  let p_hit = ro + t * rd;
  let clip = cam.view_proj * vec4<f32>(p_hit - shift, 1.0);
  let frag_z = clamp(clip.z / clip.w, 0.0, 1.0);

  // Analytical forward-AD normal in world space: R * F^{-T} * grad_X f_0
  let dg = eval_shape_grad(shape_id, X_hit, s_body, sim_t);
  var g_body = dg.yzw;
  if (m_modes > 0u) {
    let Fm = map_F(mode_group, X_hit, s_body);
    let Finv = sdp_inv3(Fm);
    // Finv^T * g_body: column j of Finv^T is row j of Finv -> (Finv^T * g)_j = dot(Finv[j], g)
    g_body = vec3<f32>(dot(Finv[0], g_body), dot(Finv[1], g_body), dot(Finv[2], g_body));
  }
  let n_world = normalize(q_rot(q_body, g_body) + vec3<f32>(1e-12));

  // Studio 3-point PBR-style shading
  let V = -rd;
  let L_sun = cam.sun_dir.xyz;
  let L_fill = normalize(vec3<f32>(-0.6, -0.5, 0.62));
  let H = normalize(L_sun + V);

  let ndotl = max(dot(n_world, L_sun), 0.0);
  let fill = max(dot(n_world, L_fill), 0.0);
  let hemi = 0.5 + 0.5 * n_world.z;
  let spec = pow(max(dot(n_world, H), 0.0), 36.0);
  let rim = pow(1.0 - max(dot(n_world, V), 0.0), 3.0);

  let albedo = palette_color(bi, motion_code, X_hit, feat, c_body.z + cam.origin.z, t == cut);
  let ambient = albedo * mix(vec3<f32>(0.14, 0.15, 0.18), vec3<f32>(0.30, 0.34, 0.40), hemi);
  let direct = albedo * (0.78 * ndotl + 0.24 * fill);
  var color = ambient + direct + vec3<f32>(0.28) * spec * ndotl + vec3<f32>(0.09, 0.11, 0.14) * rim;

  if (t == cut) {
    // The first sample lies inside the solid. Shade the exposed
    // section with a narrow outline and opposing hatch angles.
    let fixed = motion_code == 2u;
    let stroke = abs(fract((in.clip_pos.x + select(1., -1., fixed) * in.clip_pos.y) / 10.) - 0.5);
    let hatch = mix(0.76, 1., smoothstep(0.015, 0.12, stroke));
    let face = select(albedo, vec3f(0.32, 0.39, 0.48), fixed);
    let interior = smoothstep(0., 1.6 * cam.cut_pixel, -dg.x);
    color = mix(vec3f(0.008, 0.012, 0.021), face * hatch, interior);
  }

  // ACES-like filmic tone curve + sRGB gamma
  color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
  color = pow(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));

  var out: FsOut;
  out.color = vec4<f32>(color, 1.0);
  out.depth = frag_z;
  return out;
}
`;
}

// Contact witness + normal + joint 3D line overlays (read the engine's GPU buffers directly)
function overlayWgsl(eng) {
  return /* wgsl */ `
${eng.splitOrigins ? WGSL_SPLIT_ORIGINS : WGSL_COMMON}
${eng.multiLaneRigid ? WGSL_RIGID_ROW : ''}
${eng.mapWgsl}
${CAM_UNIFORM}
${wgslBindings(
  'U cam: CamUniform, r poses: array<BodyPose>, r body_static, r contacts_hot: array<vec4<u32>>, r pair_ws_ro,' +
  ' r joint_vis: array<vec4<f32>>',
  eng.bodyLayout
)}
${cameraOffsetWgsl(eng.splitOrigins)}

struct LineVsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) from_cut: f32,
  @location(2) @interpolate(linear) across: f32,
};

@vertex
fn vs_contacts(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> LineVsOut {
  var out: LineVsOut;
  let n_con = pair_ws_ro[3u];
  if (iid >= n_con) {
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.color = vec4<f32>(0.0);
    return out;
  }

  let base = iid * ${eng.multiLaneRigid ? RIGID_STRIDE : 5}u;
  let m = contacts_hot[base + 0u];
  if (m.x == 0u && m.y == 0u) {
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.color = vec4<f32>(0.0);
    return out;
  }
  let is_packed = (m.x & 0x00800000u) != 0u;
  let a = select(m.x, m.x & 0x007fffffu, is_packed);
  let b = select(m.y, m.y & 0x007fffffu, is_packed);
  let flags = select(m.w, (m.x >> 24u) & 0xdfu, is_packed);
${eng.multiLaneRigid ? `  let geom = contacts_hot[base + 1u];
  let p_world = render_home(poses[a].home.xyz) + rigid_point(m.y, geom.x, contacts_hot[base + 2u].z);
  let n_ba = rigid_normal(geom.z);
  let t1 = rigid_tangent(n_ba, m.y);` : `  let p_world = render_home(poses[a].home.xyz) + bitcast<vec3<f32>>(contacts_hot[base + 1u].xyz);
  let n_ba = bitcast<vec3<f32>>(contacts_hot[base + 2u].xyz);
  let t1 = bitcast<vec3f>(contacts_hot[base + 3u].xyz);`}
  let t2 = cross(n_ba, t1);

  let s_pair = min(body_props(a).bbox_h_feat.w, body_props(b).bbox_h_feat.w);
  // Draw outlined strips so a thin mark survives video compression
  // on light surfaces. The cross stays at the contact point. Only
  // the display length of the three axes has a pixel minimum.
  // Reduce the minimum size in dense piles to avoid hiding bodies.
  // Sparse views use the full four-pixel stroke.
  let scale = clamp(8. * inverseSqrt(f32(max(n_con, 1u))), 0.25, 1.);
  let center = cam.view_proj * vec4f(p_world - camera_offset(), 1.);
  let arm = max(clamp(0.45 * s_pair, 0.0004, 0.045), 13. * scale * center.w * cam.pixel_slope);
  let axis = vid / 6u;
  let tangent = select(t1, t2, axis == 2u);
  let delta = cam.view_proj * vec4f(arm * select(0.32 * tangent, n_ba, axis == 0u), 0.);
  let start = select(center - delta, center, axis == 0u);
  let end = center + delta;
  let screen = (end.xy * start.w - start.xy * end.w) * cam.viewport.xy;
  let perp = vec2f(-screen.y, screen.x) / max(length(screen), 1e-20);
  let v = vid % 6u;
  var cp = select(start, end, v == 1u || v >= 4u);
  let side = select(-1., 1., v == 2u || v == 3u || v == 5u);
  out.across = side * mix(0.55, 1., scale);
  cp += vec4f((1. + 3. * scale) * side * cp.w * perp / cam.viewport.xy, 0., 0.);
  let normal_color = select(vec3f(0.05, 0.96, 1.), vec3f(1., 0.25, 0.88), (flags & 1u) != 0u);
  let col = select(vec3f(1., 0.85, 0.18), normal_color, axis == 0u);
  cp.z = max(0.0, cp.z - 0.0015 * cp.w); // Slight depth bias so surface contacts stay crisp
  out.clip = cp;
  out.from_cut = cp.w - cam.cut_depth;
  out.color = vec4<f32>(col, 1.0);
  return out;
}

@vertex
fn vs_joints(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> LineVsOut {
  let b = iid * 3u;
  let j_info = bitcast<vec4<i32>>(joint_vis[b + 0u]);
  let pa_loc = joint_vis[b + 1u].xyz;
  let pb_loc = joint_vis[b + 2u].xyz;

  var xa = render_home(pa_loc);
  if (j_info.x >= 0) {
    let ai = u32(j_info.x);
    let mg = body_props(ai).info.y & 0xffu;
    xa = render_position(poses[ai]) + q_rot(poses[ai].quat, map_phi(mg, pa_loc, poses[ai].s));
  }
  var xb = render_home(pb_loc);
  if (j_info.y >= 0) {
    let bi = u32(j_info.y);
    let mg = body_props(bi).info.y & 0xffu;
    xb = render_position(poses[bi]) + q_rot(poses[bi].quat, map_phi(mg, pb_loc, poses[bi].s));
  }

  let wp = select(xa, xb, vid == 1u);
  let col = select(vec3<f32>(0.35, 1.0, 0.55), vec3<f32>(1.0, 0.72, 0.25), j_info.z != 0);
  var cp = cam.view_proj * vec4<f32>(wp - camera_offset(), 1.0);
  cp.z = max(0.0, cp.z - 0.0015 * cp.w);
  var out: LineVsOut;
  out.clip = cp;
  out.from_cut = cp.w - cam.cut_depth;
  out.color = vec4<f32>(col, 1.0);
  return out;
}

@fragment
fn fs_lines(in: LineVsOut) -> @location(0) vec4<f32> {
  if (in.from_cut < 0.) { discard; }
  if (abs(in.across) > 0.53) { return vec4f(0.035, 0.08, 0.12, 1.); }
  return in.color;
}
`;
}

/** Smart geometry-driven default camera + inspection presets for any scenario (zero scenario-ID checks). */
export function computeScenarioCameras(scenario, followName = '') {
  const makeCam = (name, tgt, d, azDeg, elDeg, fovDeg = 42) => {
    const az = (azDeg * Math.PI) / 180;
    const el = (elDeg * Math.PI) / 180;
    const eye = [
      tgt[0] + d * Math.cos(el) * Math.cos(az),
      tgt[1] + d * Math.cos(el) * Math.sin(az),
      tgt[2] + d * Math.sin(el),
    ];
    return {
      name,
      target: tgt.slice(),
      eye,
      up: [0, 0, 1],
      fovY: (fovDeg * Math.PI) / 180,
      near: Math.max(d * 0.0015, 1e-5),
      far: Math.max(d * 30.0, 50.0),
      azimuth: az,
      elevation: el,
      distance: d,
    };
  };

  // Frame active (dynamic + kinematic/driven) bodies first, then include compact nearby static fixtures
  // while clamping huge ground slabs / far-away static bystanders so action is always framed crisply.
  // A scene's demo.frame_exclude lists name prefixes the framing leaves out (a shoot demo's parked launcher
  // bodies and its wide catch floor).
  const skip = scenario.raw?.demo?.frame_exclude ?? [];
  const parked = (b) => skip.some((p) => b.name.startsWith(p));
  const framed = scenario.bodies.filter((b) => !parked(b));
  const activeBodies = framed.filter(
    (b) => b.motion === 'dynamic' || b.motion === 'kinematic' || Boolean(b.program) || b.drivenMask !== 0
  );
  const refBodies = activeBodies.length > 0 ? activeBodies : framed;

  let actLo = [Infinity, Infinity, Infinity];
  let actHi = [-Infinity, -Infinity, -Infinity];
  let maxActR = 0.0;
  let minActR = Infinity;
  let smallestBody = null;

  // On large ensembles (>= 64 bodies), prevent a single distant high-speed launcher/wrecker from shrinking the main
  // structure: one outside the 2-98 % core box (plus a pad) is framed at its mid-flight position.
  let coreLo = null;
  let coreHi = null;
  let corePad = Infinity;
  if (refBodies.length >= 64) {
    const sorted = XYZ.map((k) => refBodies.map((b) => b.pos0[k]).sort((a, b) => a - b));
    const i0 = Math.floor(refBodies.length * 0.02);
    const i1 = Math.min(refBodies.length - 1, Math.ceil(refBodies.length * 0.98));
    coreLo = sorted.map((s) => s[i0]);
    coreHi = sorted.map((s) => s[i1]);
    corePad = 0.45 * Math.max(len3(sub3(coreHi, coreLo)), 0.1);
  }

  const duration = scenario.duration || 1.0;
  let incident = null;
  for (const b of refBodies) {
    const r = b.boundingRadius;
    const speed0 = b.vel0 ? len3(b.vel0) : 0.0;
    // For a large array, look towards the approaching body from the
    // entrance side. The opposite side can hide the entire impact.
    if (coreLo && speed0 * duration > corePad && Math.hypot(...b.vel0.slice(0, 2)) > speed0 * 0.5) {
      let enter = 0;
      let exit = duration;
      for (const k of XYZ) {
        const v = b.vel0[k];
        if (Math.abs(v) < 1e-9) {
          if (b.pos0[k] < coreLo[k] - r || b.pos0[k] > coreHi[k] + r) exit = -1;
          continue;
        }
        const t0 = (coreLo[k] - b.pos0[k]) / v;
        const t1 = (coreHi[k] - b.pos0[k]) / v;
        enter = Math.max(enter, Math.min(t0, t1));
        exit = Math.min(exit, Math.max(t0, t1));
      }
      const energy = b.mass * speed0 ** 2;
      if (enter > 0 && enter < exit && energy > (incident?.energy ?? 0)) {
        const point = XYZ.map(k => b.pos0[k] + enter * b.vel0[k]);
        const heading = Math.atan2(b.vel0[1], b.vel0[0]) * 180 / Math.PI;
        incident = { point, heading, r, energy };
      }
    }
    const outside = (k) => b.pos0[k] < coreLo[k] - corePad || b.pos0[k] > coreHi[k] + corePad;
    const isOutlierProjectile = coreLo && speed0 > 1.0 && XYZ.some(outside);
    if (!isOutlierProjectile && r > maxActR) maxActR = r;
    if (b.motion === 'dynamic' && r < minActR) {
      minActR = r;
      smallestBody = b;
    }
    const p = XYZ.map((k) => (isOutlierProjectile ? b.pos0[k] + 0.5 * b.vel0[k] * duration : b.pos0[k]));
    const h = b.bboxHalf || [r, r, r];
    grow(actLo, actHi, XYZ.map((k) => p[k] - h[k]), XYZ.map((k) => p[k] + h[k]));
  }
  if (!Number.isFinite(actLo[0])) {
    actLo = [-0.5, -0.5, -0.5];
    actHi = [0.5, 0.5, 0.5];
    maxActR = 0.25;
  }

  // Include the downward and opposite parts of a suspended chain's
  // arc. A box around just the initial links loses the tip mid-swing.
  const balls = scenario.joints?.filter(j => j.type === 'ball') ?? [];
  let swing = null;
  if (balls.length >= 2 && scenario.gravity?.[2] < 0) {
    const adj = new Map();
    for (const j of balls) {
      for (const [i, other] of [[j.aGpuIdx, j.bGpuIdx], [j.bGpuIdx, j.aGpuIdx]]) {
        if (!adj.has(i)) adj.set(i, []);
        adj.get(i).push(other);
      }
    }
    const seen = new Set();
    for (const j of balls) {
      const a = scenario.bodies[j.aGpuIdx], b = scenario.bodies[j.bGpuIdx];
      if ((a?.motion === 'static' || !a) === (b?.motion === 'static' || !b)) continue;
      const fromA = !a || a.motion === 'static';
      const pivot = fromA ? a?.pos0 ?? j.pa : b?.pos0 ?? j.pb;
      const todo = [fromA ? j.bGpuIdx : j.aGpuIdx];
      for (const i of todo) {
        const link = scenario.bodies[i];
        if (!link || link.motion !== 'dynamic' || seen.has(i)) continue;
        seen.add(i);
        const r = link.boundingRadius;
        const [x, y, z] = sub3(link.pos0, pivot);
        const reach = Math.hypot(x, y, z) + r;
        grow(actLo, actHi, [pivot[0]-x-r, pivot[1]-y-r, pivot[2]-reach],
          [pivot[0]-x+r, pivot[1]-y+r, link.pos0[2]+r]);
        if (Math.hypot(x, y) > (swing?.span ?? 0)) {
          swing = { span: Math.hypot(x, y), az: Math.atan2(y, x)*180/Math.PI - 90 };
        }
        todo.push(...adj.get(i));
      }
    }
  }

  // A horizontal row hanging from a single small support can swing
  // under gravity even when contact alone holds the assembly together.
  // Reserve the arc in the overview without changing any body or joint.
  if (!swing && !scenario.joints?.length && scenario.gravity?.[2] < 0 &&
      activeBodies.length >= 3 && framed.length === activeBodies.length + 1) {
    const mount = framed.find(b => b.motion === 'static' && !b.program && !b.drivenMask);
    if (mount && mount.boundingRadius <= 2 * maxActR) {
      const pivot = mount.pos0;
      const axis = normalize3(sub3(mid3(actLo, actHi), pivot));
      let reach = 0, nearest = Infinity;
      const horizontal = activeBodies.every(b => {
        const v = sub3(b.pos0, pivot), along = dot3(axis, v);
        nearest = Math.min(nearest, along);
        reach = Math.max(reach, along + b.boundingRadius);
        return along > 0 && Math.abs(v[2]) <= maxActR && len3(cross3(axis, v)) <= maxActR;
      });
      if (horizontal && reach > 4 * maxActR && nearest <= mount.boundingRadius + maxActR) {
        const opposite = pivot.map((x, k) => x - reach * axis[k]);
        grow(actLo, actHi, opposite, opposite);
        actLo[2] = Math.min(actLo[2], pivot[2] - 1.12 * reach);
        swing = { az: Math.atan2(axis[1], axis[0]) * 180 / Math.PI - 90 };
      }
    }
  }
  const actDiag = Math.max(len3(sub3(actHi, actLo)), 1e-3);
  const staticPad = Math.max(0.55 * actDiag, 2.5 * maxActR, 0.04);
  const nearPad = Math.max(1.5 * actDiag, 6.0 * maxActR, 0.08);
  const marginXY = 0.22 * staticPad;
  const clipLo = [actLo[0] - marginXY, actLo[1] - marginXY, actLo[2] - 0.12 * staticPad];
  const clipHi = [actHi[0] + marginXY, actHi[1] + marginXY, actHi[2] + 0.18 * staticPad];
  const lo = actLo.slice();
  const hi = actHi.slice();

  const fixed = (b) => b.motion === 'static' && !b.program && b.drivenMask === 0;
  let course = false;
  let walls = 0;
  let wallCount = 0;
  let basin = false;
  const guides = [[], []];
  for (const b of activeBodies.length > 0 ? framed.filter(fixed) : []) {
    const r = b.boundingRadius;
    const bLo = XYZ.map((k) => (b.bboxLo ? b.pos0[k] + b.bboxLo[k] : b.pos0[k] - r));
    const bHi = XYZ.map((k) => (b.bboxHi ? b.pos0[k] + b.bboxHi[k] : b.pos0[k] + r));
    // Ignore far-away static bystanders outside the active neighborhood
    if (!XYZ.every((k) => bHi[k] >= actLo[k] - nearPad && bLo[k] <= actHi[k] + nearPad)) continue;

    const h = XYZ.map((k) => 0.5 * (bHi[k] - bLo[k]));
    // Narrow vertical guides can enclose just part of the action.
    // Group their panels by normal to find an unobstructed view.
    for (const k of [0, 1]) {
      if (h[2] > 2 * h[1 - k] && h[k] < 0.25 * h[1 - k]) {
        guides[k].push(mid3(bLo, bHi));
      }
    }
    // Detect tall, thin boundaries on each side of the active volume.
    // A low oblique view into an enclosed bin shows only its outer walls.
    if (bHi[2] > 0.5 * (actLo[2] + actHi[2]) && bLo[2] <= actLo[2]) {
      for (const k of [0, 1]) {
        if (h[k] < 0.2 * h[2] && h[1 - k] > 0.25 * (actHi[1 - k] - actLo[1 - k])) {
          wallCount++;
          if (bLo[k] < actLo[k]) walls |= 1 << (2 * k);
          if (bHi[k] > actHi[k]) walls |= 2 << (2 * k);
        }
      }
    }
    if (bLo[2] < actLo[2] && bHi[2] > actLo[2] && bHi[2] < actHi[2] &&
        h[2] > 0.3 * Math.max(h[0], h[1]) && [0, 1].every(k =>
          bLo[k] < actLo[k] && bHi[k] > actHi[k] && h[k] > 0.8 * (actHi[k] - actLo[k]))) basin = true;
    const isFlatSlab = b.shape?.type === 'box' && h[2] < 0.14 * Math.max(h[0], h[1]);
    course ||= isFlatSlab && bHi[2] <= actLo[2] + 1e-4 * maxActR;
    // Include non-flat static courses/terrains/bowls/bolts in full; clamp wide flat ground slabs tightly to the
    // active margin
    const compact = !isFlatSlab && r <= Math.max(5.5 * actDiag, 18.0 * maxActR);
    if (compact || r <= Math.max(1.4 * actDiag, 3.5 * maxActR)) {
      grow(lo, hi, bLo, bHi);
    } else {
      grow(lo, hi, XYZ.map((k) => Math.max(bLo[k], clipLo[k])), XYZ.map((k) => Math.min(bHi[k], clipHi[k])));
    }
  }

  // On a single slab, an initial lineup can be much narrower than
  // the run. Include the shared free translation and leave room for
  // friction to transfer spin into forward speed.
  let heading;
  const v = activeBodies[0]?.vel0;
  if (course && framed.length === activeBodies.length + 1 && !scenario.joints?.length &&
      v && v[2] === 0 && duration * len3(v) > actDiag &&
      activeBodies.every(b => b.motion === 'dynamic' && len3(sub3(b.vel0, v)) < 1e-6)) {
    const path = v.map(x => 1.25 * duration * x);
    grow(lo, hi, XYZ.map(k => actLo[k] + path[k]), XYZ.map(k => actHi[k] + path[k]));
    heading = Math.atan2(v[1], v[0]) * 180 / Math.PI;
  }
  const target = mid3(lo, hi);
  const diag = Math.max(len3(sub3(hi, lo)), 1e-3);
  const dist = diag * 0.96;

  const presets = [];
  let opening;
  for (const k of [0, 1]) {
    const back = guides[k], sides = guides[1 - k];
    if (back.length !== 1 || sides.length !== 2) continue;
    // Both side panels project in front of the back, on opposite sides.
    const [a, b] = sides.map(p => sub3(p, back[0]));
    if (a[k] * b[k] > 0 && a[1 - k] * b[1 - k] < 0) opening = 90 * k + (a[k] < 0 ? 180 : 0);
  }
  const overview = scenario.raw?.demo?.overview_degrees;
  if (Array.isArray(overview) && overview.length === 2 && overview.every(Number.isFinite)) {
    presets.push(makeCam('Overview', target, 1.04 * dist, overview[0], overview[1]));
  } else if (heading !== undefined) {
    presets.push(makeCam('Overview', target, 1.05 * dist, heading - 90, 48));
    const first = activeBodies[0];
    const view = makeCam('Follow Motion', first.pos0, 7 * first.boundingRadius, heading - 105, 22);
    view.follow = { index: first.gpuIndex, origin: first.pos0.slice() };
    presets.push(view);
  } else if (opening !== undefined) {
    const d = Math.max(1.75 * (hi[2] - lo[2]), 1.15 * actDiag);
    presets.push(makeCam('Overview', mid3(actLo, actHi), d, opening - 35, 9));
    presets.push(makeCam('Open Face', mid3(actLo, actHi), d, opening, 12));
  } else if (walls === 15 || wallCount >= 3) {
    const az = actHi[1] - actLo[1] > actHi[0] - actLo[0] ? 0 : -90;
    const rim = [target[0], target[1], 0.5 * (target[2] + hi[2])];
    presets.push(makeCam('Overview', rim, 1.12 * dist, az + 6, 77));
    presets.push(makeCam('Inside the Bin', mid3(actLo, actHi), 1.14 * actDiag, az, 86));
  } else if (basin) {
    presets.push(makeCam('Overview', target, Math.max(1.25 * actDiag, 0.78 * dist), -72, 62));
  } else if (swing) {
    presets.push(makeCam('Overview', target, 1.05 * dist, swing.az, 9));
  } else if (incident) {
    const { point, heading, r } = incident;
    presets.push(makeCam('Overview', target, 0.83 * dist, heading - 151, 26));
    presets.push(makeCam('Impact Zone', point, Math.max(6 * r, 0.32 * actDiag), heading - 148, 18));
  } else if (scenario.joints?.length && scenario.joints.every(j =>
    j.type === 'hinge' && j.aGpuIdx < 0 && Math.abs(j.axisA[2]) > 0.98)) {
    presets.push(makeCam('Overview', target, 1.04 * dist, -83, 65));
  } else {
    // Reserve room for vertical fixtures and for free translation at
    // the ends of wide scenes, including the near side in perspective.
    const tall = hi[2] - lo[2] > 0.55 * diag;
    const wide = hi[0] - lo[0] > 0.95 * diag;
    presets.push(makeCam('Overview', target, (tall ? 1.36 : wide ? 1.17 : 1) * dist, wide ? -80 : -58, 24));
  }
  if (presets.length === 1 && (actDiag < 0.75 * diag || activeBodies.length > 0)) {
    const d = Math.max(actDiag * 0.95, 4.0 * maxActR, 1e-3);
    presets.push(makeCam('Action Close-Up', mid3(actLo, actHi), d, -48, 18));
  }
  if (smallestBody && minActR < 0.12 * maxActR) {
    presets.push(makeCam('Fine-Scale Detail', smallestBody.pos0, Math.max(8.0 * minActR, 1e-3), -45, 20));
  }
  presets.push(makeCam('Front-Side Profile', target, dist * 0.95, -90, 16));
  presets.push(makeCam('Top-Down', target, dist * 1.08, -90, 82));
  // Horizontal span in units of the overview's vertical field.
  // A tall fixture needs less additional distance in portrait than
  // a wide assembly. Close-up presets keep their intended crop.
  const wideView = presets[0];
  // In a free assembly the near corner of a broad array, or a rotating
  // hanger, may project past the picture even when the centre fits.
  // Solve the perspective inequalities for camera distance at 3:2.
  if (!overview && !incident && !swing && activeBodies.length === framed.length && !scenario.joints?.length) {
    const back = normalize3(sub3(wideView.eye, wideView.target));
    const right = normalize3(cross3(wideView.up, back));
    const up = cross3(back, right);
    const slope = 0.94 * Math.tan(wideView.fovY / 2);
    let distance = wideView.distance;
    for (const b of activeBodies) {
      const v = sub3(b.pos0, wideView.target);
      const pad = b.boundingRadius + (Array.isArray(b.program?.amp) ? Math.hypot(...b.program.amp) : 0);
      const depth = dot3(back, v);
      distance = Math.max(distance,
        depth + (Math.abs(dot3(up, v)) + pad * Math.hypot(1, slope)) / slope,
        depth + (Math.abs(dot3(right, v)) + pad * Math.hypot(1, 1.5 * slope)) / (1.5 * slope));
    }
    if (distance > wideView.distance) {
      wideView.eye = back.map((x, i) => wideView.target[i] + distance * x);
      wideView.distance = distance;
    }
  }
  const span = Math.abs(Math.sin(wideView.azimuth)) * (hi[0] - lo[0]) +
               Math.abs(Math.cos(wideView.azimuth)) * (hi[1] - lo[1]);
  wideView.fitAspect = Math.min(1.5, 1.2 * span / (2 * wideView.distance * Math.tan(wideView.fovY / 2)));
  // A long course can dwarf an articulated vehicle. Look for a common
  // chassis with two or more sliding hubs carrying hinged wheels.
  if (scenario.joints?.length && diag > 4 * actDiag && !skip.length) {
    const hubs = new Set();
    for (const j of scenario.joints) {
      if (j.type === 'hinge' && j.aGpuIdx >= 0 && j.bGpuIdx >= 0) {
        hubs.add(j.aGpuIdx);
        hubs.add(j.bGpuIdx);
      }
    }
    const suspension = new Map();
    for (const { type, aGpuIdx: a, bGpuIdx: b } of scenario.joints) {
      if (type !== 'slider' || Math.min(a, b) < 0) continue;
      for (const [base, hub] of [[a, b], [b, a]]) {
        if (!hubs.has(hub)) continue;
        if (!suspension.has(base)) suspension.set(base, new Set());
        suspension.get(base).add(hub);
      }
    }
    const chassis = activeBodies.find(b => (suspension.get(b.gpuIndex)?.size ?? 0) >= 2);
    if (chassis) {
      const side = hi[0] - lo[0] > hi[1] - lo[1] ? -66 : 24;
      const view = makeCam('Follow Suspension', mid3(actLo, actHi), 1.12 * actDiag, side, 16);
      view.fitAspect = 1.35;
      view.follow = { index: chassis.gpuIndex, origin: chassis.pos0.slice() };
      presets.unshift(view);
    }
  }
  // Section the scene along its longer horizontal axis. Orbiting
  // changes the normal, panning moves the plane with the target.
  const across = Math.max(hi[0] - lo[0], hi[1] - lo[1]);
  const extent = Math.max(hi[2] - lo[2], across / 1.4, 1e-4);
  const cut = makeCam('Cutaway', target, 1.48 * extent, hi[1] - lo[1] > 1.01 * (hi[0] - lo[0]) ? 0 : -90, 0);
  cut.cutaway = true;
  cut.fitAspect = across / extent;
  presets.push(cut);

  // On a moving platform the whole scene may fit but each dynamic
  // object can be under two pixels in radius at preview resolution.
  // Start with one of the moving bodies and keep the full overview
  // available. Its pose offset is read in the vertex shader.
  if (smallestBody && !overview && activeBodies.some(b => b.motion === 'kinematic')) {
    const pixel = 2 * wideView.distance * Math.tan(wideView.fovY / 2) / 540;
    const unresolved = activeBodies.every(b => b.motion !== 'dynamic' || b.boundingRadius < 2 * pixel);
    if (unresolved) {
      const view = makeCam('Follow Detail', smallestBody.pos0, 12 * minActR, -62, 16);
      view.follow = { index: smallestBody.gpuIndex, origin: smallestBody.pos0.slice() };
      view.showSpin = true;
      presets.unshift(view);
    }
  }
  // A demo link can single out one body in a crowd. Keep its initial
  // position as the target. The shader adds the displacement from the
  // pose buffer, just as it does for the suspension camera.
  const subject = followName && scenario.byName?.get(followName);
  if (subject?.motion === 'dynamic') {
    const view = makeCam('Follow ' + subject.name, subject.pos0, 4.5 * subject.boundingRadius, -55, 40);
    view.follow = { index: subject.gpuIndex, origin: subject.pos0.slice() };
    presets.unshift(view);
  }
  return presets;
}

/** Grows the box [lo, hi] in place to contain [bLo, bHi]. */
function grow(lo, hi, bLo, bHi) {
  for (const k of XYZ) {
    lo[k] = Math.min(lo[k], bLo[k]);
    hi[k] = Math.max(hi[k], bHi[k]);
  }
}

function len3(v) {
  return Math.hypot(v[0], v[1], v[2]);
}

function sub3(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function mid3(a, b) {
  return [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
}

function normalize3(v) {
  const n = len3(v) || 1.0;
  return [v[0] / n, v[1] / n, v[2] / n];
}

function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function computeCameraMatrices(cam, aspect) {
  const f = normalize3(sub3(cam.target, cam.eye));
  let s = cross3(f, cam.up);
  if (len3(s) < 1e-6) s = cross3(f, [0, 1, 0]);
  s = normalize3(s);
  const u = cross3(s, f);

  // Column-major 4x4 View matrix (right-handed camera looking down -Z_cam)
  const V = new Float64Array([
    s[0], u[0], -f[0], 0,
    s[1], u[1], -f[1], 0,
    s[2], u[2], -f[2], 0,
    -dot3(s, cam.eye), -dot3(u, cam.eye), dot3(f, cam.eye), 1,
  ]);

  // WebGPU [0, 1] Z-range perspective matrix (column-major)
  const tanHalf = Math.tan(0.5 * cam.fovY);
  const { near, far } = cam;
  const P = new Float64Array([
    1.0 / (aspect * tanHalf), 0, 0, 0,
    0, 1.0 / tanHalf, 0, 0,
    0, 0, far / (near - far), -1,
    0, 0, (near * far) / (near - far), 0,
  ]);

  const VP = mulMat4ColMajor(P, V);
  return { viewProj: new Float32Array(VP), invViewProj: new Float32Array(invertMat4ColMajor(VP)) };
}

function mulMat4ColMajor(A, B) {
  const out = new Float64Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += A[k * 4 + row] * B[col * 4 + k];
      out[col * 4 + row] = sum;
    }
  }
  return out;
}

function invertMat4ColMajor(m) {
  const t = (a, b, c) => m[a] * m[b] * m[c];
  const inv = new Float64Array(16);
  inv[0] = t(5, 10, 15) - t(5, 11, 14) - t(9, 6, 15) + t(9, 7, 14) + t(13, 6, 11) - t(13, 7, 10);
  inv[4] = -t(4, 10, 15) + t(4, 11, 14) + t(8, 6, 15) - t(8, 7, 14) - t(12, 6, 11) + t(12, 7, 10);
  inv[8] = t(4, 9, 15) - t(4, 11, 13) - t(8, 5, 15) + t(8, 7, 13) + t(12, 5, 11) - t(12, 7, 9);
  inv[12] = -t(4, 9, 14) + t(4, 10, 13) + t(8, 5, 14) - t(8, 6, 13) - t(12, 5, 10) + t(12, 6, 9);
  inv[1] = -t(1, 10, 15) + t(1, 11, 14) + t(9, 2, 15) - t(9, 3, 14) - t(13, 2, 11) + t(13, 3, 10);
  inv[5] = t(0, 10, 15) - t(0, 11, 14) - t(8, 2, 15) + t(8, 3, 14) + t(12, 2, 11) - t(12, 3, 10);
  inv[9] = -t(0, 9, 15) + t(0, 11, 13) + t(8, 1, 15) - t(8, 3, 13) - t(12, 1, 11) + t(12, 3, 9);
  inv[13] = t(0, 9, 14) - t(0, 10, 13) - t(8, 1, 14) + t(8, 2, 13) + t(12, 1, 10) - t(12, 2, 9);
  inv[2] = t(1, 6, 15) - t(1, 7, 14) - t(5, 2, 15) + t(5, 3, 14) + t(13, 2, 7) - t(13, 3, 6);
  inv[6] = -t(0, 6, 15) + t(0, 7, 14) + t(4, 2, 15) - t(4, 3, 14) - t(12, 2, 7) + t(12, 3, 6);
  inv[10] = t(0, 5, 15) - t(0, 7, 13) - t(4, 1, 15) + t(4, 3, 13) + t(12, 1, 7) - t(12, 3, 5);
  inv[14] = -t(0, 5, 14) + t(0, 6, 13) + t(4, 1, 14) - t(4, 2, 13) - t(12, 1, 6) + t(12, 2, 5);
  inv[3] = -t(1, 6, 11) + t(1, 7, 10) + t(5, 2, 11) - t(5, 3, 10) - t(9, 2, 7) + t(9, 3, 6);
  inv[7] = t(0, 6, 11) - t(0, 7, 10) - t(4, 2, 11) + t(4, 3, 10) + t(8, 2, 7) - t(8, 3, 6);
  inv[11] = -t(0, 5, 11) + t(0, 7, 9) + t(4, 1, 11) - t(4, 3, 9) - t(8, 1, 7) + t(8, 3, 5);
  inv[15] = t(0, 5, 10) - t(0, 6, 9) - t(4, 1, 10) + t(4, 2, 9) + t(8, 1, 6) - t(8, 2, 5);

  const det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  const invDet = Math.abs(det) > 1e-30 ? 1.0 / det : 0.0;
  for (let i = 0; i < 16; i++) inv[i] *= invDet;
  return inv;
}
