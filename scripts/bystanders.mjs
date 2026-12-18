// Use the same 18-column layout for short plates so extra bodies never change earlier positions.
export function withBystanders(source, count) {
  if (!Number.isSafeInteger(count) || count < 0) throw RangeError('Invalid population');
  const scene = structuredClone(source);
  const width = 18, batch = 300, pitch = 0.25, radius = 0.05;
  const half = 0.5 * (width - 1) * pitch;
  for (let start = 0; start < count; start += batch) {
    const plate = start / batch, x = 50 + 6 * plate;
    const extent = half + 0.5;
    scene.bodies.push({
      name: 'dynby_plate_' + plate, motion: 'static', shape: { type: 'box', half: [extent, extent, radius] },
      pos: [x, 50, 50], mu: 0.5,
    });
    for (let j = 0; j < Math.min(batch, count - start); j++) {
      scene.bodies.push({
        name: 'dynby_' + String(j).padStart(4, '0') + '_' + plate,
        motion: 'dynamic', shape: { type: 'sphere', r: radius },
        pos: [x - half + (j % width) * pitch, 50 - half + Math.floor(j / width) * pitch, 50 + radius + radius],
        density: 1000, mu: 0.5,
      });
    }
  }
  return scene;
}
