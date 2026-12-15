// Zero-dependency HTTP server for the pages under `web/` and the live WebGPU demo.
// Honors HOST and PORT. The URL space is the one `scripts/build_site.mjs` writes out as files:
//   /                      web/index.html (overview)        /demo/        the 3D demo
//   /method/ /results/ /scenes/ /principles/                 pages under web/
//   /src/ /scenarios/ /examples/                             the repository's own directories (shared kernels, scenes)
//   /data/scenes.json /data/build.json                       answered live here
//   /media/                                                  MEDIA_DIR if set (rendered frames and clips), else web/media

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildInfo, listScenes } from './site_data.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const HOST = process.env.HOST || '127.0.0.1';
const PORT = Number(process.env.PORT || 8080);
const MEDIA_DIR = process.env.MEDIA_DIR ? path.resolve(process.env.MEDIA_DIR) : path.join(ROOT, 'web', 'media');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.webp': 'image/webp',
  '.mp4': 'video/mp4',
  '.svg': 'image/svg+xml',
  '.wgsl': 'text/plain; charset=utf-8',
};

const live = {
  '/data/build.json': () => buildInfo(ROOT),
  '/data/scenes.json': () => ({ scenes: listScenes(ROOT) }),
};

function resolvePath(pathname) {
  const rel = pathname.replace(/^\/+/, '');
  const within = (base, sub) => {
    const abs = path.resolve(base, sub);
    return abs === base || abs.startsWith(base + path.sep) ? abs : null;
  };
  if (/^(src|scenarios|examples)\//.test(rel)) return within(ROOT, rel);
  if (rel.startsWith('media/')) return within(MEDIA_DIR, rel.slice('media/'.length));
  return within(path.join(ROOT, 'web'), rel);
}

const server = http.createServer((req, res) => {
  const urlObj = new URL(req.url || '/', `http://${HOST}:${PORT}`);
  const pathname = decodeURIComponent(urlObj.pathname);

  if (live[pathname]) {
    res.writeHead(200, { 'Content-Type': MIME['.json'], 'Cache-Control': 'no-store' });
    res.end(JSON.stringify(live[pathname]()));
    return;
  }

  let absPath = resolvePath(pathname);
  if (!absPath) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }

  // A directory that has an index.html serves it. Without the trailing slash the browser is sent to the slash form
  // first, so that the page's relative links resolve inside the directory.
  if (fs.existsSync(absPath) && fs.statSync(absPath).isDirectory() && fs.existsSync(path.join(absPath, 'index.html'))) {
    if (!pathname.endsWith('/')) {
      res.writeHead(301, { Location: pathname + '/' + urlObj.search });
      res.end();
      return;
    }
    absPath = path.join(absPath, 'index.html');
  }

  if (!fs.existsSync(absPath) || !fs.statSync(absPath).isFile()) {
    res.writeHead(404);
    res.end('Not found');
    return;
  }

  const ext = path.extname(absPath).toLowerCase();
  const size = fs.statSync(absPath).size;
  const headers = { 'Content-Type': MIME[ext] || 'application/octet-stream', 'Cache-Control': 'no-cache', 'Accept-Ranges': 'bytes' };

  // Byte ranges, so that browsers can seek in the recorded clips.
  const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || '');
  if (m && (m[1] || m[2])) {
    const start = m[1] ? Number(m[1]) : Math.max(0, size - Number(m[2]));
    const end = m[1] && m[2] ? Math.min(Number(m[2]), size - 1) : size - 1;
    if (start > end || start >= size) {
      res.writeHead(416, { 'Content-Range': `bytes */${size}` });
      res.end();
      return;
    }
    res.writeHead(206, { ...headers, 'Content-Range': `bytes ${start}-${end}/${size}`, 'Content-Length': end - start + 1 });
    fs.createReadStream(absPath, { start, end }).pipe(res);
    return;
  }

  res.writeHead(200, { ...headers, 'Content-Length': size });
  fs.createReadStream(absPath).pipe(res);
});

server.listen(PORT, HOST, () => {
  console.log(`Signed Distance Physics pages and WebGPU demo on http://${HOST}:${PORT}`);
});
