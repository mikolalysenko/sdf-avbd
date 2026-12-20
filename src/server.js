// The source app and the portable download share this zero-dependency HTTP server.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { pipeline } from 'node:stream/promises';

const here = fileURLToPath(import.meta.url);
const bundled = path.basename(here) === 'serve.mjs';
const root = path.resolve(path.dirname(here), bundled ? '.' : '..');
const web = bundled ? root : path.join(root, 'web');
const media = !bundled && process.env.MEDIA_DIR ? path.resolve(process.env.MEDIA_DIR) : path.join(web, 'media');
const host = process.env.HOST || '127.0.0.1';
const port = Number(process.env.PORT || 8080);
const live = new Map();
if (!bundled) {
  const { buildInfo, listScenes } = await import('./site_data.js');
  live.set('/data/build.json', () => buildInfo(root));
  live.set('/data/scenes.json', () => ({
    scenes: listScenes(root), hasRecordings: fs.existsSync(path.join(media, 'media.json')),
  }));
}

const mime = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8', '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8', '.wgsl': 'text/plain; charset=utf-8',
  '.pdf': 'application/pdf',
  '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.webp': 'image/webp', '.mp4': 'video/mp4',
};

async function serve(req, res) {
  const url = new URL(req.url || '/', 'http://localhost');
  const name = decodeURIComponent(url.pathname);
  if (live.has(name)) {
    const body = JSON.stringify(await live.get(name)());
    res.writeHead(200, { 'Content-Type': mime['.json'], 'Cache-Control': 'no-store' }).end(body);
    return;
  }
  const parts = name.replace(/^\/+/, '').split('/');
  if (name.includes('\\') || parts.some(p => p.startsWith('.'))) return res.writeHead(404).end();
  let dir = web;
  if (parts[0] === 'media') {
    dir = media;
    parts.shift();
  } else if (['src', 'scenarios', 'examples'].includes(parts[0])) {
    dir = path.join(root, parts.shift());
  }

  let file = path.join(dir, ...parts);
  let stat = await fs.promises.stat(file);
  const directory = stat.isDirectory();
  if (directory) {
    file = path.join(file, 'index.html');
    stat = await fs.promises.stat(file);
  }
  const resolved = await fs.promises.realpath(file);
  const base = await fs.promises.realpath(dir);
  if (!stat.isFile() || !resolved.startsWith(base + path.sep)) return res.writeHead(404).end();
  if (directory && !url.pathname.endsWith('/')) {
    res.writeHead(301, { Location: url.pathname.replace(/^\/+/, '/') + '/' + url.search }).end();
    return;
  }

  // Browsers use suffix and open-ended byte ranges when seeking between camera views.
  const { size } = stat;
  const headers = {
    'Content-Type': mime[path.extname(file).toLowerCase()] || 'application/octet-stream',
    'Content-Length': size, 'Accept-Ranges': 'bytes', 'Cache-Control': 'no-cache',
  };
  if (req.method === 'HEAD') return res.writeHead(200, headers).end();
  let options;
  const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || '');
  if (m && (m[1] || m[2])) {
    const start = m[1] ? Number(m[1]) : Math.max(size - Number(m[2]), 0);
    const end = m[1] && m[2] ? Math.min(size - 1, Number(m[2])) : size - 1;
    if (start > end || start >= size) return res.writeHead(416, { 'Content-Range': 'bytes */' + size }).end();
    options = { start, end };
    headers['Content-Range'] = 'bytes ' + start + '-' + end + '/' + size;
    headers['Content-Length'] = end - start + 1;
  }
  res.writeHead(options ? 206 : 200, headers);
  await pipeline(fs.createReadStream(resolved, options), res);
}

const server = http.createServer((req, res) => {
  serve(req, res).catch(err => {
    if (res.headersSent || res.destroyed) return res.destroy();
    if (err.code === 'ENOENT' || err.code === 'ENOTDIR') return res.writeHead(404).end('Not found');
    if (err instanceof URIError || err.code === 'ERR_INVALID_URL' || err.code === 'ERR_INVALID_ARG_VALUE') {
      return res.writeHead(400).end('Bad request');
    }
    res.writeHead(500).end('File unavailable');
  });
});
server.listen(port, host, () => {
  const address = host.includes(':') ? '[' + host + ']' : host;
  console.log('Signed Distance Physics at http://' + address + ':' + server.address().port);
});
