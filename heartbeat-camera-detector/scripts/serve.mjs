// Local server: static files for the app + a tiny API that stores recorded clips on this machine.
// Listens on 127.0.0.1 only. Clips go to $DATA_ROOT/datasets/pulsecam-clips/<id>/ (outside the repo).
import { createReadStream, createWriteStream, existsSync } from 'node:fs';
import { mkdir, readdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { homedir } from 'node:os';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { spawn } from 'node:child_process';

const ROOT = resolve(new URL('..', import.meta.url).pathname);
const CLIPS = resolve(process.env.PULSECAM_CLIPS ?? join(process.env.DATA_ROOT ?? join(homedir(), 'data'), 'datasets', 'pulsecam-clips'));
const PORT = Number(process.env.PORT ?? 8000);
const MAX_VIDEO_BYTES = 2 * 1024 ** 3;
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.wasm': 'application/wasm', '.task': 'application/octet-stream', '.tflite': 'application/octet-stream',
  '.webm': 'video/webm', '.mp4': 'video/mp4', '.map': 'application/json', '.png': 'image/png', '.svg': 'image/svg+xml',
};
const VIDEO_EXT = { 'video/webm': '.webm', 'video/mp4': '.mp4', 'video/x-matroska': '.mkv' };
const validId = (id) => /^[a-z0-9][a-z0-9-]{0,63}$/.test(id);

function send(response, status, body, type = 'application/json') {
  response.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-store' });
  response.end(typeof body === 'string' ? body : JSON.stringify(body));
}

async function readJson(request, limit = 5 * 1024 * 1024) {
  let size = 0;
  const chunks = [];
  for await (const chunk of request) {
    size += chunk.length;
    if (size > limit) throw Object.assign(new Error('metadata too large'), { status: 413 });
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}

/** Rewrites MediaRecorder WebM with a duration and seek index (stream copy, no re-encode). */
function remux(file) {
  return new Promise((done) => {
    const fixed = `${file}.fixed${extname(file)}`;
    const child = spawn('ffmpeg', ['-loglevel', 'error', '-y', '-i', file, '-c', 'copy', fixed], { stdio: 'ignore' });
    child.on('error', () => done(false));
    child.on('close', async (code) => {
      if (code === 0) { await rename(fixed, file); done(true); } else { await rm(fixed, { force: true }); done(false); }
    });
  });
}

async function listClips() {
  if (!existsSync(CLIPS)) return [];
  const clips = [];
  for (const id of await readdir(CLIPS)) {
    try { clips.push(JSON.parse(await readFile(join(CLIPS, id, 'meta.json'), 'utf8'))); } catch { /* incomplete clip */ }
  }
  return clips.sort((a, b) => String(a.recordedAt).localeCompare(String(b.recordedAt)));
}

async function handleApi(request, response, url) {
  const parts = url.pathname.split('/').filter(Boolean);   // api, clips, id?, part?
  if (parts.length === 2 && request.method === 'GET') return send(response, 200, { folder: CLIPS, clips: await listClips() });
  const [, , id, part] = parts;
  if (!validId(id ?? '')) return send(response, 400, { error: 'bad clip id' });
  const folder = join(CLIPS, id);
  if (part === 'video' && request.method === 'PUT') {
    const type = String(request.headers['content-type'] ?? '').split(';')[0];
    const ext = VIDEO_EXT[type];
    if (!ext) return send(response, 415, { error: `unsupported type ${type}` });
    if (Number(request.headers['content-length'] ?? 0) > MAX_VIDEO_BYTES) return send(response, 413, { error: 'clip too large' });
    await mkdir(folder, { recursive: true });
    const file = join(folder, `clip${ext}`);
    await pipeline(request, createWriteStream(file));
    const remuxed = ext === '.webm' ? await remux(file) : false;
    return send(response, 200, { file: `clip${ext}`, bytes: (await stat(file)).size, remuxed });
  }
  if (part === 'meta' && request.method === 'PUT') {
    const meta = await readJson(request);
    meta.id = id;
    await mkdir(folder, { recursive: true });
    await writeFile(join(folder, 'meta.json'), JSON.stringify(meta, null, 2));
    return send(response, 200, { ok: true });
  }
  if (!part && request.method === 'DELETE') {
    await rm(folder, { recursive: true, force: true });
    return send(response, 200, { ok: true });
  }
  return send(response, 404, { error: 'not found' });
}

async function serveStatic(response, url) {
  const relative = normalize(decodeURIComponent(url.pathname)).replace(/^([/\\])+/, '');
  let file = resolve(ROOT, relative || 'index.html');
  if (file !== ROOT && !file.startsWith(ROOT + sep)) return send(response, 403, 'forbidden', 'text/plain');
  try {
    if ((await stat(file)).isDirectory()) file = join(file, 'index.html');
    response.writeHead(200, { 'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream' });
    createReadStream(file).pipe(response);
  } catch {
    send(response, 404, 'not found', 'text/plain');
  }
}

createServer(async (request, response) => {
  const url = new URL(request.url, 'http://localhost');
  try {
    if (url.pathname.startsWith('/api/clips')) return await handleApi(request, response, url);
    if (request.method !== 'GET' && request.method !== 'HEAD') return send(response, 405, 'method not allowed', 'text/plain');
    return await serveStatic(response, url);
  } catch (error) {
    if (!response.headersSent) send(response, error.status ?? 500, { error: error.message });
  }
}).listen(PORT, '127.0.0.1', () => {
  console.log(`Pulsecam on http://localhost:${PORT}  ·  clip dashboard: http://localhost:${PORT}/collect.html`);
  console.log(`Clips are saved to ${CLIPS}`);
});
