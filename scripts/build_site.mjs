#!/usr/bin/env node
// Writes the pages and the live demo as plain files that any static host can serve from any path (GitHub Pages).
//
//   node scripts/build_site.mjs OUT_DIR [--media DIR]
//
// OUT_DIR gets the same URL space `npm start` serves: web/ at the root, src/core and src/gpu (the kernels the demo
// shares with ./sdf-sim) under src/, the scenes under scenarios/ and examples/, data/scenes.json and data/build.json
// in place of the two live answers, and DIR (rendered frames and clips from scripts/render_media.mjs) under media/.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildInfo, listScenes } from '../src/site_data.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const out = args[0] && !args[0].startsWith('--') ? path.resolve(args[0]) : null;
const mediaArg = args.indexOf('--media');
const media = mediaArg >= 0 ? path.resolve(args[mediaArg + 1]) : null;
if (!out) {
  console.error('usage: node scripts/build_site.mjs OUT_DIR [--media DIR]');
  process.exit(2);
}
if (fs.existsSync(out) && fs.readdirSync(out).some((f) => f !== '.git')) {
  console.error(`${out} is not empty; give a new directory (a .git entry alone is allowed, for a gh-pages worktree)`);
  process.exit(2);
}

let files = 0;
let bytes = 0;
function copy(from, to, keep = () => true) {
  const st = fs.statSync(from);
  if (st.isDirectory()) {
    for (const name of fs.readdirSync(from)) {
      if (name.startsWith('.')) continue; // .DS_Store, and the ._ files a network share adds
      copy(path.join(from, name), path.join(to, name), keep);
    }
  } else if (keep(from)) {
    fs.mkdirSync(path.dirname(to), { recursive: true });
    fs.copyFileSync(from, to);
    files += 1;
    bytes += st.size;
  }
}

copy(path.join(ROOT, 'web'), out);
copy(path.join(ROOT, 'src', 'server.js'), path.join(out, 'serve.mjs'));
copy(path.join(ROOT, 'src', 'core'), path.join(out, 'src', 'core'));
copy(path.join(ROOT, 'src', 'gpu'), path.join(out, 'src', 'gpu'));
copy(path.join(ROOT, 'scenarios'), path.join(out, 'scenarios'), (f) => f.endsWith('.json'));
copy(path.join(ROOT, 'examples'), path.join(out, 'examples'), (f) => f.endsWith('.json') || f.endsWith('.sdfgrid'));
if (media) copy(media, path.join(out, 'media'), (f) => /\.(jpg|png|webp|mp4|json)$/.test(f));

fs.mkdirSync(path.join(out, 'data'), { recursive: true });
const scenes = listScenes(ROOT);
fs.writeFileSync(path.join(out, 'data', 'scenes.json'), JSON.stringify({ scenes, hasRecordings: fs.existsSync(path.join(out, 'media', 'media.json')) }));
fs.writeFileSync(path.join(out, 'data', 'build.json'), JSON.stringify({ ...await buildInfo(ROOT), static: true }));
fs.writeFileSync(path.join(out, '.nojekyll'), '');

console.log(`${out}: ${files + 3} files, ${(bytes / 1048576).toFixed(1)} MB, ${scenes.length} scenes${media ? '' : ', no media'}`);
