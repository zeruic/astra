#!/usr/bin/env node
// Image quality against ground truth, for changes that are allowed to alter
// the image (or for confirming that a build's quality is statistically
// unchanged when relaxed-math compilation re-rolls its temporal noise).
//
//   node scripts/regress/quality.mjs <label> [--url U] [--only regex] [--params '{"key":value}']
//
// For each camera path (idle, idlepx, orbit, fastorbit, still, pan, pitch, zoom) it plays 48 frames at
// 960x540, keeps five of them, renders a converged exact still for each kept
// frame at the same pose and material time on the same build, and reports
// PSNR. Results: artifacts/regress/quality-<label>.json. Without --url it
// starts a dev server on this working tree (port 5243).
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdirSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { inflateSync } from 'node:zlib';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '../..');
const args = process.argv.slice(2);
const flag = (name) => { const i = args.indexOf(`--${name}`); return i < 0 ? undefined : args.splice(i, 2)[1]; };
const url = flag('url'), only = flag('only'), params = JSON.parse(flag('params') ?? '{}');
const label = args[0];
if (!label) { console.log("usage: quality.mjs <label> [--url U] [--only regex] [--params '{...}']"); process.exit(2); }
const out = join(root, 'artifacts/regress', `quality-${label}`);
const SESSION = 'quality', SINK_PORT = 5298, WORK_PORT = 5243;
const ACCEPTED = {
  expEnabled: true, expInterleave: true, expOrderedRepairs: true, expZoomHistory: true,
  expSkipInactiveMaterial: true, expWholeHistory: true, expMatchedDonors: true, expDonorSupport: 0.75,
  expBilinearReprojection: true, expReprojectionIterations: 1,
  expFarDebris: false, expFarDebrisDensity: 0.25, expDepthBuckets: true, expRockLodFade: true,
};
const D = { yaw: -0.5, pitch: 0.082, dist: 13, lookYaw: 0, lookPitch: 0 };
const path = (f) => Array.from({ length: 48 }, (_, i) => f(i));
const PATHS = {
  // idle is the app's own auto-orbit (0.03 rad/s at 60 frames per second).
  idle: path((i) => ({ ...D, yaw: D.yaw + 0.0005 * i })),
  // The same auto-orbit at the pixel speed it has at native 75% (2268 wide):
  // these paths play at 960 wide, where 0.0005 rad is 2.4 times fewer pixels.
  idlepx: path((i) => ({ ...D, yaw: D.yaw + 0.0012 * i })),
  orbit: path((i) => ({ ...D, yaw: D.yaw + 0.004 * i })),
  fastorbit: path((i) => ({ ...D, yaw: D.yaw + 0.02 * i })),
  still: path(() => ({ ...D })),
  pan: path((i) => ({ ...D, lookYaw: 0.004 * i })),
  pitch: path((i) => ({ ...D, pitch: D.pitch + 0.004 * i })),
  zoom: path((i) => ({ ...D, dist: D.dist * 0.997 ** i })),
};
const KEEP = [15, 23, 31, 39, 47];
// At 960x540 and the default pose the window and photon ring sit in the central box.
const CENTRE = [360, 170, 600, 370];

const cli = (...a) => new Promise((done) => {
  const child = spawn('playwright-cli', [`-s=${SESSION}`, ...a], { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] });
  let stdout = '';
  child.stdout.on('data', (d) => { stdout += d; }); child.stderr.on('data', (d) => { stdout += d; });
  child.on('close', () => done(stdout));
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function decodePng(file) {
  const b = readFileSync(file);
  let pos = 8, width = 0, height = 0, channels = 4;
  const idat = [];
  while (pos < b.length) {
    const length = b.readUInt32BE(pos), type = b.toString('latin1', pos + 4, pos + 8), data = b.subarray(pos + 8, pos + 8 + length);
    if (type === 'IHDR') { width = data.readUInt32BE(0); height = data.readUInt32BE(4); channels = data[9] === 6 ? 4 : 3; }
    else if (type === 'IDAT') idat.push(data);
    pos += 12 + length;
  }
  const raw = inflateSync(Buffer.concat(idat)), stride = width * channels, px = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)], row = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let x = 0; x < stride; x++) {
      const left = x >= channels ? px[y * stride + x - channels] : 0, up = y ? px[(y - 1) * stride + x] : 0;
      const corner = y && x >= channels ? px[(y - 1) * stride + x - channels] : 0;
      let predicted = 0;
      if (filter === 1) predicted = left; else if (filter === 2) predicted = up;
      else if (filter === 3) predicted = (left + up) >> 1;
      else if (filter === 4) {
        const estimate = left + up - corner, da = Math.abs(estimate - left), db = Math.abs(estimate - up), dc = Math.abs(estimate - corner);
        predicted = da <= db && da <= dc ? left : db <= dc ? up : corner;
      }
      px[y * stride + x] = (row[x] + predicted) & 255;
    }
  }
  return { width, height, channels, px };
}

/** PSNR in dB over the whole frame, the central box, and everything outside it. */
function psnr(fileA, fileB) {
  const a = decodePng(fileA), b = decodePng(fileB), sum = { all: 0, centre: 0, outer: 0 }, n = { all: 0, centre: 0, outer: 0 };
  for (let y = 0; y < a.height; y++) for (let x = 0; x < a.width; x++) {
    const region = x >= CENTRE[0] && x < CENTRE[2] && y >= CENTRE[1] && y < CENTRE[3] ? 'centre' : 'outer';
    for (let k = 0; k < 3; k++) {
      const d = a.px[(y * a.width + x) * a.channels + k] - b.px[(y * b.width + x) * b.channels + k];
      sum.all += d * d; n.all++; sum[region] += d * d; n[region]++;
    }
  }
  return Object.fromEntries(Object.keys(sum).map((k) => [k, 10 * Math.log10(65025 / Math.max(sum[k] / n[k], 1e-9))]));
}

async function startVite() {
  const child = spawn('npx', ['vite', '--host', '127.0.0.1', '--port', String(WORK_PORT), '--strictPort'], { cwd: root, stdio: 'ignore' });
  for (let i = 0; i < 120; i++) {
    try { if ((await fetch(`http://127.0.0.1:${WORK_PORT}/`)).ok) return child; } catch { /* not up yet */ }
    await sleep(250);
  }
  child.kill(); throw new Error('vite did not start');
}

rmSync(out, { recursive: true, force: true }); mkdirSync(out, { recursive: true });
const sink = createServer((req, res) => {
  const u = new URL(req.url, 'http://x');
  res.setHeader('Access-Control-Allow-Origin', '*');
  const name = u.searchParams.get('name') ?? '';
  if (req.method !== 'POST' || !/^[A-Za-z0-9_.-]+$/.test(name)) { res.writeHead(400); res.end(); return; }
  const chunks = [];
  req.on('data', (c) => chunks.push(c));
  req.on('end', () => { const body = Buffer.concat(chunks).toString('latin1'); writeFileSync(join(out, name), Buffer.from(body.slice(body.indexOf(',') + 1), 'base64')); res.writeHead(200); res.end('ok'); });
});
await new Promise((ok) => sink.listen(SINK_PORT, '127.0.0.1', ok));
const server = url ? null : await startVite();
const base = url ?? `http://127.0.0.1:${WORK_PORT}`;
const template = readFileSync(join(here, 'quality.js'), 'utf8');
const run = async (c) => {
  const file = join(out, '.case.js');
  writeFileSync(file, template.replace('/*CONFIG*/null', JSON.stringify({ case: c, sink: `http://127.0.0.1:${SINK_PORT}`, accepted: ACCEPTED })));
  const stdout = await cli('run-code', `--filename=${file}`);
  const match = /### Result\n(".*")\n/.exec(stdout);
  if (!match) throw new Error(`${c.name} failed: ${stdout.split('\n').filter((l) => /Error|timeout/i.test(l)).slice(0, 3).join(' | ')}`);
  return JSON.parse(JSON.parse(match[1]));
};
const results = {};
await cli('close'); await cli('open', `${base}/?validationSeed=7341`);
try {
  for (const [name, poses] of Object.entries(PATHS)) {
    if (only && !new RegExp(only).test(name)) continue;
    const played = await run({ name, poses, keep: KEEP, params });
    await run({ name: `${name}-truth`, truth: played.frames.map((f) => ({ index: f.index, pose: f.pose, time: f.time })), params });
    const scores = KEEP.map((i) => psnr(join(out, `${name}-truth-${String(i).padStart(2, '0')}.png`), join(out, `${name}-${String(i).padStart(2, '0')}.png`)));
    const mean = (k) => +(scores.reduce((s, x) => s + x[k], 0) / scores.length).toFixed(2);
    results[name] = { psnr: { all: mean('all'), centre: mean('centre'), outer: mean('outer') }, history: played.history, gpuErrors: played.errors.length };
    console.log(`  ${name.padEnd(6)} PSNR all ${mean('all').toFixed(2)}  centre ${mean('centre').toFixed(2)}  outer ${mean('outer').toFixed(2)}  fresh ${played.history?.fresh} repaired ${played.history?.repaired}${played.errors.length ? '  GPU ERRORS' : ''}`);
  }
} finally {
  await cli('close'); sink.close(); server?.kill();
  rmSync(join(out, '.case.js'), { force: true });
  writeFileSync(join(out, 'results.json'), JSON.stringify({ url: base, params, recorded: new Date().toISOString(), results }, null, 1));
}
