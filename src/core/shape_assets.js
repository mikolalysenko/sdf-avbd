// Loads external shape data referenced by a scenario before ScenarioData builds it. A grid shape may name a baked file
// ({"type": "grid", "file": "meshes/knot.sdfgrid"}, path relative to the scenario file) instead of carrying samples.
// The samples are decoded once per file and attached to every node that names it, in place.
import { decodeGridFile } from './mesh_sdf.js';

function* shapeNodes(spec) {
  if (!spec || typeof spec !== 'object') return;
  yield spec;
  if (spec.child) yield* shapeNodes(spec.child);
  if (spec.shape && typeof spec.shape === 'object') yield* shapeNodes(spec.shape);
  for (const c of spec.children ?? []) yield* shapeNodes(c);
  if (spec.base) yield* shapeNodes(spec.base);
  if (spec.subtract) yield* shapeNodes(spec.subtract);
}

/** Every inline or library shape spec in a raw scenario. */
function* scenarioShapeSpecs(raw) {
  for (const spec of Object.values(raw.shapes ?? {})) yield* shapeNodes(spec);
  for (const b of raw.bodies ?? []) {
    if (b && typeof b.shape === 'object') yield* shapeNodes(b.shape);
  }
}

/**
 * @param {object} raw parsed scenario JSON (modified in place)
 * @param {(relPath: string) => Promise<ArrayBuffer | Uint8Array>} readBytes loads a file named relative to the scenario
 * @returns {Promise<object>} raw
 */
export async function resolveShapeAssets(raw, readBytes) {
  const cache = new Map();
  for (const node of scenarioShapeSpecs(raw)) {
    if (node.type !== 'grid' || node.values || !node.file) continue;
    if (!cache.has(node.file)) cache.set(node.file, decodeGridFile(new Uint8Array(await readBytes(node.file))));
    const { values, dims, lo, cell, name, lipschitz_measured } = cache.get(node.file);
    Object.assign(node, { values, dims, lo, cell, name: node.name ?? name, lipschitz_measured });
  }
  return raw;
}
