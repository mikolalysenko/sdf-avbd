// node scripts/collisions/frames.mjs EMPTY_OUTPUT_DIR
// Requires ffmpeg. The 4:3 crops keep the interesting region readable on paper.
import { execFileSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';

const out = process.argv[2];
if (!out) throw Error('Provide a new output directory');
mkdirSync(out);
const frames = [
  ['04_vthread_nut_and_bolt', '1200x900', [0, 1.75, 3.5], '1200:900:0:0', '--cutaway'],
  ['05_mechanical_clock', '1600x1000', [0, 1.5, 3], '1080:810:310:110'],
  ['07_squishy_toy_stack', '1600x1000', [0, .3, 2.5], '880:660:320:105'],
  ['14_gyroid_stack_100k', '1800x1080', [0, .2, 1.5], '744:558:460:245', '--preset', '1'],
];
for (const [scene, size, times, crop, ...args] of frames) {
  execFileSync(process.execPath, ['scripts/render_audit.js', `scenarios/${scene}.json`, out,
    '--size', size, '--times', times.join(','), ...args], { stdio: 'inherit' });
  times.forEach((t, i) => {
    const file = scene + '_t' + t.toFixed(2).replace('.', 'p');
    execFileSync('ffmpeg', ['-v', 'error', '-i', join(out, file + '.png'),
      '-vf', `crop=${crop},scale=640:480:flags=lanczos`, '-frames:v', '1', '-q:v', '2', '-pix_fmt', 'yuvj444p',
      join(out, `${scene.slice(0, 2)}-${i}.jpg`)]);
  });
}
