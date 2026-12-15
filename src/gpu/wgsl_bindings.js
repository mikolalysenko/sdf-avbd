import { bodyStaticWgsl } from './body_static.js';

// WGSL binding declarations of one bind group, listed in binding order as 'U name' (uniform), 'r name' (read-only
// storage) or 's name' (read-write storage), the same letters as the engine's layout strings. 'name: type' overrides
// the type a name usually has.

const TYPES = {
  params: 'SimParams',
  pass_params: 'vec4<u32>',
  poses_curr: 'array<BodyPose>',
  poses_prev: 'array<BodyPose>',
  poses_pred: 'array<BodyPose>',
  vels_curr: 'array<BodyVel>',
  vels_pred: 'array<BodyVel>',
  world_aabbs: 'array<vec4<f32>>',
  scene_tables: 'array<vec4<f32>>',
  pair_cache: 'array<vec4<f32>>',
  contacts_cold: 'array<vec4<f32>>',
  bnb_scratch: 'array<vec4<f32>>',
  body_step: 'array<vec4<f32>>',
  pair_ws: 'array<atomic<u32>>',
  hash_head: 'array<atomic<u32>>',
  isl: 'array<atomic<u32>>',
  pair_ws_ro: 'array<u32>',
  solver_ws: 'array<u32>',
  solver_ws_ro: 'array<u32>',
  indirect_args: 'array<u32>',
  no_collide_table: 'array<vec2<u32>>',
  body_grid: 'array<vec4<u32>>',
};
const MODES = { U: 'uniform', r: 'storage, read', s: 'storage, read_write' };

export function wgslBindings(list, bodyLayout = null, group = 0) {
  return list
    .split(',')
    .map((entry, i) => {
      const [, mode, name, type] = entry.trim().match(/^([Urs]) (\w+)(?:: (.+))?$/);
      const decl = `@group(${group}) @binding(${i}) var<${MODES[mode]}> ${name}`;
      if (name === 'body_static') return bodyStaticWgsl(decl, bodyLayout);
      return `${decl}: ${type ?? TYPES[name]};`;
    })
    .join('\n');
}

// Workgroup id of a kernel dispatched in up to two dimensions: every 2D dispatch (dispatch2DDims, write_2d_indirect)
// uses rows of 32768 workgroups, so the flat workgroup index is x + 32768 y without the num_workgroups builtin (which
// costs ~0.8 us per dispatch in Dawn on Metal). Uniform across the workgroup (the local invocation id stays a separate
// parameter, or barriers would see non-uniform control flow); flat_id gives the thread index of a 64-thread workgroup.
export const WGSL_IDS = /* wgsl */ `
struct Wg {
  @builtin(workgroup_id) wid: vec3<u32>,
}

fn flat_id(wg: Wg, lid: vec3<u32>) -> u32 { return (wg.wid.x + wg.wid.y * 32768u) * 64u + lid.x; }
`;

// Makes per-item kernels callable from other kernels of their module. An entry point
//   @compute @workgroup_size(64)
//   fn NAME(<builtins>) {
//     let IDX = <the item index from the builtins>;
//     ...
//   }
// becomes fn NAME_at(IDX: u32) { ... } followed by the entry point calling it. The single-workgroup kernels of small
// scenes run such functions in loops. They are built as a second module, so the kernels that keep their own dispatches
// come from the unchanged text.
export function wgslCallableKernels(code, names) {
  for (const name of names) {
    const m = new RegExp(`@compute @workgroup_size\\(64\\)\\nfn ${name}\\((.*)\\) \\{\\n  let (\\w+) = (.*);\\n`).exec(code);
    if (!m) throw new Error(`wgslCallableKernels: no per-item entry point ${name}`);
    const end = code.indexOf('\n}\n', m.index) + 3;
    const body = code.slice(m.index + m[0].length, end);
    code = `${code.slice(0, m.index)}fn ${name}_at(${m[2]}: u32) {\n${body}\n@compute @workgroup_size(64)\nfn ${name}(${m[1]}) {\n  ${name}_at(${m[3]});\n}\n${code.slice(end)}`;
  }
  return code;
}
