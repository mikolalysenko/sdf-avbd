// These optional teaching inputs are outside the checked scene catalogue.
// Only the elastic experiment has a friction selector. An arbitrary query
// string cannot change any parameter of a benchmark scene.
export const lessons = [
  { id: 'cradle', section: 'search', title: 'Two contacts on a nonconvex support' },
  { id: 'glancing', section: 'forces', title: 'Elastic impact', coefficients: [0, .1, .3, .6] },
].map(entry => ({
  ...entry, group: 'Collision guide', url: new URL(entry.id + '.json', import.meta.url).href,
}));

export function lessonLink(scene, params) {
  const url = new URL('./', import.meta.url);
  if (scene?.section) {
    url.hash = scene.section;
    for (const field of ['frame', 'mu']) if (params.has(field)) url.searchParams.set(field, params.get(field));
  }
  return url.href;
}

export function configureLesson(raw, scene, params) {
  if (scene?.coefficients) {
    const mu = Number(params.get('mu'));
    if (params.has('mu') && scene.coefficients.includes(mu)) raw.bodies.forEach(b => { b.mu = mu; });
    raw.title += ' · μ = ' + raw.bodies[0].mu;
  }
  return raw;
}

export function lessonSteps(scene, params, scenario) {
  if (!scene.section) return 0;
  const frame = Number(params.get('frame'));
  if (!Number.isInteger(frame) || frame <= 0 || frame >= scenario.nFrames) return 0;
  return frame * scenario.stepsPerFrame;
}
