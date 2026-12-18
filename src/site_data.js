// The two small JSON documents the pages ask for: which scenes exist and which revision this is.
// `src/server.js` answers them live; `scripts/build_site.mjs` writes them as files for a static copy.

import fs from 'node:fs';
import path from 'node:path';
import { checkoutInfo } from './revision.js';

// Scene URLs are relative to the site root, so the same list works at `/` and under a path.
export function listScenes(root) {
  const scenes = [];
  const addDir = (dirName, group) => {
    const full = path.join(root, dirName);
    if (!fs.existsSync(full)) return;
    for (const f of fs.readdirSync(full).filter((f) => !f.startsWith('.') && f.endsWith('.json')).sort()) {
      try {
        const raw = JSON.parse(fs.readFileSync(path.join(full, f), 'utf8'));
        if (raw.format !== 'sdp-scenario-2') continue;
        scenes.push({ id: raw.id || path.basename(f, '.json'), title: raw.title || f, url: `${dirName}/${f}`, group });
      } catch {
        // not a scenario
      }
    }
  };
  addDir('scenarios', 'Official Suite (01–14)');
  addDir('examples', 'Showcase Simulations');
  return scenes;
}

export async function buildInfo(root) {
  const { version } = JSON.parse(await fs.promises.readFile(path.join(root, 'package.json'), 'utf8'));
  return { version, ...await checkoutInfo(root) };
}
