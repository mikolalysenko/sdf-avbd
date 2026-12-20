// These optional teaching inputs are outside the checked scene catalogue.
// Only the elastic experiment has friction and stiffness selectors. A query
// string cannot change any parameter of a benchmark scene.
export const lessons = [
  { id: 'cradle', section: 'search', title: 'Two contacts on a nonconvex support' },
  { id: 'glancing', section: 'forces', title: 'Elastic impact', coefficients: [0, .1, .3, .6], moduli: [3000, 6000] },
].map(entry => ({
  ...entry, group: 'Collision guide', url: new URL(entry.id + '.json', import.meta.url).href,
}));

export function lessonLink(scene, params) {
  const url = new URL('./', import.meta.url);
  if (scene?.section) {
    url.hash = scene.section;
    for (const field of ['frame', 'mu', 'E', 'outline', 'view']) if (params.has(field)) url.searchParams.set(field, params.get(field));
  }
  return url.href;
}

export function configureLesson(raw, scene, params) {
  if (scene?.coefficients) {
    const mu = Number(params.get('mu'));
    if (params.has('mu') && scene.coefficients.includes(mu)) raw.bodies.forEach(b => { b.mu = mu; });
    const E = Number(params.get('E'));
    const material = raw.bodies.find(b => b.name === 'drop').material;
    if (scene.moduli.includes(E)) material.E = E;
    raw.title += ' · μ = ' + raw.bodies[0].mu + ' · ' + material.E / 1000 + ' kPa';
  }
  return raw;
}

export function lessonSteps(scene, params, scenario) {
  if (!scene.section) return 0;
  const frame = Number(params.get('frame'));
  if (!Number.isInteger(frame) || frame <= 0 || frame >= scenario.nFrames) return 0;
  return frame * scenario.stepsPerFrame;
}
