// Short captions for the official suite, in the order of the benchmark table.
// The full fixture titles describe the setups, including nominal motion.
export const titles = [
  'Crossed lenses', 'Bowl and jacks', 'Gyroid sorter', 'V-thread nut and bolt',
  'Mechanical clock', 'All-terrain car', 'Squishy toy stack', 'Portable hole and wave',
  'Conservation oracles', 'Chains, squash and scale', 'Deformable zoo pile',
  'Thin plates and cards', '16k gyroid blocks', '100k gyroid stack',
];

function officialTitle(scene) {
  // The live scene picker resolves relative paths before starting the GPU.
  const number = scene?.url?.match(/(?:^|\/)scenarios\/(\d+)_/)?.[1];
  if (number && titles[Number(number) - 1]) return number + ' · ' + titles[Number(number) - 1];
}

export function sceneHeading(scene) {
  return officialTitle(scene) || scene?.title || scene?.id?.replaceAll('_', ' ') || 'Signed Distance Physics';
}

export function loadingName(scene) {
  return officialTitle(scene) || scene.id.replaceAll('_', ' ');
}
