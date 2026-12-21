import { lessons, lessonLink } from '../collisions/lessons.js';
import { sceneHeading } from '../scene_titles.js';
import { recordingFor, viewURL, player, h, releaseLink, tryJSON } from '../site.js';

// Browsers playing recordings need no solver, shader or scene compiler downloads.
async function start() {
  if (new URLSearchParams(location.search).get('recording') === '1') return showRecording('');
  if (!navigator.gpu) return showRecording();
  let gpu;
  try {
    const { initWebGPU } = await import('../src/gpu/device.js');
    gpu = await initWebGPU();
  } catch (err) {
    console.warn('WebGPU initialization failed', err);
    return showRecording();
  }
  try {
    const { init } = await import('./app.js');
    await init(gpu);
  } catch (err) {
    console.warn('Simulator startup failed', err);
    return showRecording('The live simulator could not start. Reload the page to try again.');
  }
}

async function showRecording(reason = 'This browser cannot start WebGPU.') {
  const [catalogue, media, build] = await Promise.all([
    tryJSON('data/scenes.json'), tryJSON('media/media.json'), tryJSON('data/build.json'),
  ]);
  const params = new URLSearchParams(location.search);
  const lesson = lessons.find(s => s.id === params.get('scene'));
  if (lesson || location.hash === '#solver') {
    const back = new URL(lessonLink(lesson, params));
    if (location.hash === '#solver') back.hash = 'solver';
    back.searchParams.set('recorded', '1');
    location.replace(back);
    return;
  }
  const scene = catalogue?.scenes.find(s => s.id === params.get('scene')) ?? catalogue?.scenes[0];
  const key = recordingFor(scene?.id, media, params);
  const available = media?.scenes?.[key];
  const message = available
    ? `You’re watching a recording of the original scene at ${available.speed}× speed.`
    : 'You can still explore the measured results and replays.';
  const links = h('nav', { 'aria-label': 'Explore' },
    h('a', { href: '../index.html' }, 'Home'),
    h('a', { href: '../scenes/index.html' }, 'All scenes'),
    h('a', { href: '../collisions/' }, 'Collision guide'),
    h('a', { href: '../collisions/#solver' }, 'GLSL solver'),
    scene ? h('a', { href: '../results/index.html#' + encodeURIComponent(scene.id) }, 'Scene checks') : null,
    h('a', { href: '../benchmarks/index.html' }, 'Replays'));
  const live = new URL(location.href);
  live.searchParams.delete('recording');
  const startLink = h('a', { href: live }, 'Start live demo');
  if (!reason) links.prepend(startLink);
  function onView(next) {
    const url = viewURL(location.href, scene.id, media, next);
    history.replaceState(null, '', url);
    url.searchParams.delete('recording');
    startLink.href = url;
  }
  if (build?.version) links.append(releaseLink(build));
  const view = h('main', { class: 'recording' }, h('h1', null, sceneHeading(scene)),
    h('p', null, [reason, message].filter(Boolean).join(' ')), links);
  if (available) links.before(player(scene.id, media, { initial: key, autoplay: params.get('play') === '1', onView }));
  document.body.replaceChildren(view);
}

start();
