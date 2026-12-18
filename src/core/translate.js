// Translate an in-memory scene before generator expansion. Programs
// prescribe motion relative to pos. Joint points on named bodies are
// material coordinates, while the other endpoints are in world space.
export function shiftHeight(scene, offset) {
  if (!Number.isFinite(Math.fround(offset))) throw new RangeError('Expected a finite height offset in meters');
  if (!offset) return;
  function shifted([x, y, z] = [0, 0, 0]) {
    return [x, y, z + offset];
  }
  for (const b of scene.bodies) {
    const field = b.generator ? 'origin' : 'pos';
    b[field] = shifted(b[field]);
  }
  for (const j of scene.joints ?? []) {
    if (j.type === 'coord_coupling') continue;
    if (!j.a) j.pa = shifted(j.pa);
    if (!j.b) j.pb = shifted(j.pb);
  }
  // The launcher aims at a horizontal plane, defaulting to z = 0.
  const demo = scene.demo ??= {};
  demo.aim_z = (demo.aim_z ?? 0) + offset;
  if (demo.height_colors) demo.height_colors = demo.height_colors.map(z => z + offset);
}
