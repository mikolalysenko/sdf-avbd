import { $ } from './art.js';
import { search, sweep } from './search.js';
import { impact } from './impact.js';
import { moving } from './motion.js';
import { results as report } from './results.js';
async function data(file) {
  const response = await fetch(file);
  if (!response.ok) throw Error(file + ' (HTTP ' + response.status + ')');
  return response.json();
}
async function start() {
  const { demo, results } = document.body.dataset;
  document.querySelectorAll('[data-demo-link]').forEach(link => { link.href = demo; });
  document.querySelectorAll('[data-results-link]').forEach(link => { link.href = results; });
  const fallback = new URLSearchParams(location.search).get('recorded') === '1';
  document.querySelectorAll('[data-live]').forEach(link => {
    link.href = demo + '?scene=' + link.dataset.live + '&contacts=1&play=1';
    if (fallback) link.hidden = true;
  });
  if (fallback) document.querySelectorAll('.fallback').forEach(p => { p.hidden = false; });
  const [trace, profile, map, input] = await Promise.all([
    data('trace.json'), data('profile.json'), data('displacements.json'), data('glancing.json'),
  ]);
  search(trace.cradle);
  sweep(trace.guard);
  impact(trace.drops, trace.stiff, input);
  moving(trace.wave, trace.hole);
  report(profile, map);
  document.body.dataset.ready = 'true';
  // The recorded figures above a deep link acquire height after loading.
  if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
}
start().catch(err => {
  $('error').hidden = false;
  $('error').textContent = 'The figures could not load. Please reload this page or open the PDF above.';
  console.error(err);
});
