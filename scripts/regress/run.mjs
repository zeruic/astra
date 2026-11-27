#!/usr/bin/env node
// Rendering regression harness.
//
//   node scripts/regress/run.mjs record <set> --url http://127.0.0.1:5241
//       capture every case from an already running dev server
//   node scripts/regress/run.mjs record <set>
//       same, from a fresh dev server on this working tree (port 5242)
//   node scripts/regress/run.mjs compare <reference-set> <set> [--noise <set>[,<set>]]
//       exact comparison; --noise names further recordings of the reference
//       and tolerates only the frames those disagree on among themselves
//   node scripts/regress/run.mjs check <reference-set> [--noise <set>] [--only <substring>] [--params '{"key":value}']
//       record the working tree as "work" and compare
//   node scripts/regress/run.mjs perf <label> [--url U] [--only <substring>] [--params '{"key":value}']
//       per-pass GPU timings of pinned workloads -> artifacts/regress/perf-<label>.json
//
// Captures need a dev build (window.__astraValidation) and the playwright-cli
// binary. Results live in artifacts/regress/<set>/ (git-ignored).
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdirSync, readFileSync, writeFileSync, existsSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { inflateSync } from 'node:zlib';
import { CASES } from './cases.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '../..');
const out = join(root, 'artifacts/regress');
const SINK_PORT = 5299, WORK_PORT = 5242, SESSION = process.env.REGRESS_SESSION ?? 'regress';

// The accepted configuration expressed in the pre-prune experiment keys
// (the checkpoint's "4x debris" review preset). A pruned build ignores them.
const ACCEPTED = {
  expEnabled: true, expInterleave: true, expOrderedRepairs: true, expZoomHistory: true,
  expSkipInactiveMaterial: true, expWholeHistory: true, expMatchedDonors: true, expDonorSupport: 0.75,
  expBilinearReprojection: true, expReprojectionIterations: 1,
  expFarDebris: false, expFarDebrisDensity: 0.25, expDepthBuckets: true, expRockLodFade: true,
};

const args = process.argv.slice(2);
const flag = (name) => { const i = args.indexOf(`--${name}`); return i < 0 ? undefined : args.splice(i, 2)[1]; };
const url = flag('url'), noiseSet = flag('noise'), only = flag('only');
// --strict compiles every shader with Chrome's strictMath option (Metal
// math_mode safe). Metal otherwise compiles with relaxed math, where even
// deleting code that never runs changes float contraction and reassociation
// and so shifts the image by a code or two; under strict math a
// behavior-preserving edit stays bit-identical, which is what a refactor
// needs to prove. Production still runs relaxed.
const strict = (() => { const i = args.indexOf('--strict'); if (i < 0) return false; args.splice(i, 1); return true; })();
// extra parameters laid over every case or workload, as JSON
const extraParams = JSON.parse(flag('params') ?? '{}');
const [command, first, second] = args;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const STRICT_INIT = `async page => { await page.addInitScript(() => {
  const create = GPUDevice.prototype.createShaderModule;
  GPUDevice.prototype.createShaderModule = function (descriptor) { return create.call(this, { ...descriptor, strictMath: true }); };
}); }`;
async function openBrowser(target) {
  await cli('close');
  const opened = await cli('open', ...(strict ? [`--config=${join(here, 'strict.config.json')}`] : []));
  if (opened.status !== 0) throw new Error(`could not open the browser:\n${opened.stdout}${opened.stderr}`);
  if (strict) await cli('run-code', STRICT_INIT);
  const loaded = await cli('goto', target);
  if (loaded.status !== 0) throw new Error(`could not load ${target}:\n${loaded.stdout}${loaded.stderr}`);
}
// Asynchronous on purpose: the page posts frames to the sink in this process
// while a capture runs, so the event loop must stay free.
const cli = (...a) => new Promise((done) => {
  const child = spawn('playwright-cli', [`-s=${SESSION}`, ...a], { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] });
  let stdout = '', stderr = '';
  child.stdout.on('data', (d) => { stdout += d; }); child.stderr.on('data', (d) => { stderr += d; });
  child.on('close', (status) => done({ status, stdout, stderr }));
});

function startSink() {
  const server = createServer((req, res) => {
    const u = new URL(req.url, 'http://x');
    res.setHeader('Access-Control-Allow-Origin', '*');
    if (req.method !== 'POST' || u.pathname !== '/save') { res.writeHead(404); res.end(); return; }
    const name = u.searchParams.get('name') ?? '';
    if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(name)) { res.writeHead(400); res.end(); return; }
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const body = Buffer.concat(chunks).toString('latin1');
      const comma = body.indexOf(',');
      mkdirSync(dirname(join(out, name)), { recursive: true });
      writeFileSync(join(out, name), Buffer.from(body.startsWith('data:') ? body.slice(comma + 1) : body, 'base64'));
      res.writeHead(200); res.end('ok');
    });
  });
  return new Promise((ok, fail) => server.once('error', fail).listen(SINK_PORT, '127.0.0.1', () => ok(server)));
}

async function startVite() {
  const child = spawn('npx', ['vite', '--host', '127.0.0.1', '--port', String(WORK_PORT), '--strictPort'],
    { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] });
  let log = '';
  child.stdout.on('data', (d) => { log += d; }); child.stderr.on('data', (d) => { log += d; });
  for (let i = 0; i < 120; i++) {
    if (child.exitCode !== null) throw new Error(`vite exited:\n${log}`);
    try { if ((await fetch(`http://127.0.0.1:${WORK_PORT}/`)).ok) return child; } catch { /* not up yet */ }
    await sleep(250);
  }
  child.kill(); throw new Error(`vite did not start:\n${log}`);
}

async function record(set, base) {
  const cases = CASES.filter((c) => !only || c.name.includes(only));
  const dir = join(out, set);
  if (!only) rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const sink = await startSink();
  const template = readFileSync(join(here, 'capture.js'), 'utf8');
  const summary = existsSync(join(dir, 'summary.json')) && only ? JSON.parse(readFileSync(join(dir, 'summary.json'), 'utf8')) : { cases: {} };
  summary.url = base; summary.recorded = new Date().toISOString(); summary.strictMath = strict;
  await openBrowser(`${base}/?validationSeed=7341`);
  let failed = 0;
  try {
    for (const c of cases) {
      const config = { case: { ...c, params: { ...(c.params ?? {}), ...extraParams } }, set, sink: `http://127.0.0.1:${SINK_PORT}`, accepted: ACCEPTED };
      const file = join(dir, '.case.js');
      writeFileSync(file, template.replace('/*CONFIG*/null', JSON.stringify(config)));
      const t0 = Date.now();
      const run = await cli('run-code', `--filename=${file}`);
      const match = /### Result\n(".*")\n/.exec(run.stdout ?? '');
      if (!match) {
        failed++;
        const reason = (run.stdout ?? '').split('\n').filter((l) => /Error|timeout/i.test(l)).slice(0, 3).join(' | ') || 'no result';
        summary.cases[c.name] = { name: c.name, failed: reason };
        console.log(`  ${c.name.padEnd(24)} FAILED  ${reason}`);
        continue;
      }
      const result = JSON.parse(JSON.parse(match[1]));
      summary.cases[c.name] = result;
      const flagErrors = result.errors.length ? `  GPU errors: ${result.errors.length}` : '';
      console.log(`  ${c.name.padEnd(24)} ${String(result.frames).padStart(2)} frames  ${result.sim.join('x')}  ${((Date.now() - t0) / 1000).toFixed(1)}s${flagErrors}`);
    }
  } finally {
    await cli('close'); sink.close();
    rmSync(join(dir, '.case.js'), { force: true });
    writeFileSync(join(dir, 'summary.json'), JSON.stringify(summary, null, 1));
  }
  return failed;
}

// ——— comparison ———

/** Minimal PNG decoder: 8-bit RGB/RGBA, non-interlaced (what canvas.toDataURL writes). */
function decodePng(file) {
  const b = readFileSync(file);
  let pos = 8, width = 0, height = 0, channels = 4;
  const idat = [];
  while (pos < b.length) {
    const length = b.readUInt32BE(pos), type = b.toString('latin1', pos + 4, pos + 8), data = b.subarray(pos + 8, pos + 8 + length);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0); height = data.readUInt32BE(4);
      if (data[8] !== 8 || (data[9] !== 6 && data[9] !== 2) || data[12] !== 0) throw new Error(`unsupported PNG layout in ${file}`);
      channels = data[9] === 6 ? 4 : 3;
    } else if (type === 'IDAT') idat.push(data);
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

function imageDiff(fileA, fileB) {
  if (!existsSync(fileA) || !existsSync(fileB)) return null;
  const a = decodePng(fileA), b = decodePng(fileB);
  if (a.width !== b.width || a.height !== b.height || a.channels !== b.channels) return { sizeMismatch: true, pixels: Infinity, max: 255 };
  let pixels = 0, max = 0, sum = 0;
  for (let i = 0; i < a.px.length; i += a.channels) {
    let worst = 0;
    for (let k = 0; k < Math.min(3, a.channels); k++) worst = Math.max(worst, Math.abs(a.px[i + k] - b.px[i + k]));
    if (worst) { pixels++; sum += worst; max = Math.max(max, worst); }
  }
  return { pixels, max, mean: pixels ? sum / pixels : 0, total: a.width * a.height };
}

const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);

/** Differences between two recordings, per case. */
function diffSets(setA, setB) {
  const A = JSON.parse(readFileSync(join(out, setA, 'summary.json'), 'utf8')).cases;
  const B = JSON.parse(readFileSync(join(out, setB, 'summary.json'), 'utf8')).cases;
  const result = {};
  for (const name of Object.keys(A)) {
    if (only && !name.includes(only)) continue;
    const a = A[name], b = B[name], d = { frames: [], image: { pixels: 0, max: 0 }, structural: [], keys: [] };
    result[name] = d;
    if (!b) { d.structural.push('missing in ' + setB); continue; }
    if (a.failed || b.failed) { d.structural.push(`capture failed (${a.failed ?? b.failed})`); continue; }
    if (a.errors.length || b.errors.length) d.structural.push(`GPU errors ${a.errors.length}/${b.errors.length}: ${(a.errors[0] ?? b.errors[0]).slice(0, 120)}`);
    if (!same(a.sim, b.sim) || a.frames !== b.frames) { d.structural.push(`size/frames ${a.sim}x${a.frames} vs ${b.sim}x${b.frames}`); continue; }
    for (let i = 0; i < a.frames; i++) if (a.frameHashes[i] !== b.frameHashes[i]) {
      d.frames.push(i);
      if (a.saved.includes(i)) {
        const file = `${name}-${String(i).padStart(2, '0')}.png`;
        const im = imageDiff(join(out, setA, file), join(out, setB, file));
        if (im) { d.image.pixels = Math.max(d.image.pixels, im.pixels); d.image.max = Math.max(d.image.max, im.max); }
      }
    }
    if (a.rays.hash !== b.rays.hash) d.keys.push('rays');
    if (!same({ ...a.rays, hash: 0 }, { ...b.rays, hash: 0 })) d.keys.push('raySummary');
    // wholeHistoryReady/Bytes are script-side status read after an async
    // readback; a later frame can change them, so they are not a fingerprint.
    const counters = (h) => { if (!h) return h; const { wholeHistoryReady, wholeHistoryBytes, ...gpu } = h; return gpu; };
    if (!same(counters(a.history), counters(b.history))) d.keys.push('history');
    for (const key of ['points', 'rocks', 'buckets']) if (!same(a[key], b[key])) d.keys.push(key);
  }
  return result;
}

/** What recordings of the reference disagree on among themselves. */
function referenceNoise(reference) {
  const noise = {};
  for (const other of (noiseSet ?? '').split(',').filter(Boolean)) {
    for (const [name, d] of Object.entries(diffSets(reference, other))) {
      const n = noise[name] ??= { frames: new Set(), keys: new Set(), pixels: 0, max: 0 };
      d.frames.forEach((i) => n.frames.add(i)); d.keys.forEach((k) => n.keys.add(k));
      n.pixels = Math.max(n.pixels, d.image.pixels); n.max = Math.max(n.max, d.image.max);
    }
  }
  return noise;
}

function compare(reference, candidate) {
  const diff = diffSets(reference, candidate), noise = referenceNoise(reference);
  let bad = 0, exact = 0, withinNoise = 0;
  for (const [name, d] of Object.entries(diff)) {
    const n = noise[name] ?? { frames: new Set(), keys: new Set(), pixels: 0, max: 0 };
    if (name.startsWith('unordered-')) {
      // Production rock order: atomic slot allocation reorders the raster's
      // blending every run, so only gross changes are detectable here. The
      // rock counts stay exact, the image must stay as close as the
      // reference is to itself.
      const problems = [...d.structural, ...d.keys.filter((k) => k === 'rocks')];
      if (d.image.pixels > Math.max(400, 2 * n.pixels)) problems.push(`image: ${d.image.pixels} px differ, reference self-noise is ${n.pixels} px`);
      if (problems.length) { bad++; console.log(`  FAIL ${name}: ${problems.join('; ')}`); }
      else { withinNoise++; console.log(`  ok   ${name}: unordered rocks, statistical (${d.image.pixels} px vs self-noise ${n.pixels} px)`); }
      continue;
    }
    const problems = [...d.structural, ...d.keys.filter((k) => !n.keys.has(k))];
    // A frame may differ only if the reference's own recordings differ on that
    // same frame, and then by no more than a small multiple of that.
    const unexpected = d.frames.filter((i) => !n.frames.has(i));
    if (unexpected.length) problems.push(`image: frames ${unexpected.slice(0, 8).join(',')}${unexpected.length > 8 ? ',…' : ''} differ (up to ${d.image.pixels} px, max ${d.image.max} codes on saved frames)`);
    else if (d.frames.length && !(d.image.max <= n.max + 2 && d.image.pixels <= Math.max(16, n.pixels * 3))) {
      problems.push(`image: ${d.image.pixels} px, max ${d.image.max} codes exceeds the reference's own noise (${n.pixels} px, max ${n.max})`);
    }
    if (problems.length) { bad++; console.log(`  FAIL ${name}: ${problems.join('; ')}`); }
    else if (d.frames.length || d.keys.length) { withinNoise++; console.log(`  ok   ${name}: within the reference's own noise (${d.frames.length} frames, ${d.image.pixels} px, max ${d.image.max}${d.keys.length ? '; ' + d.keys.join(',') : ''})`); }
    else exact++;
  }
  console.log(`\n${reference} vs ${candidate}: ${exact} exact, ${withinNoise} within the reference's own noise, ${bad} FAILED of ${Object.keys(diff).length}`);
  return bad;
}

// ——— performance workloads ———

const P_DEFAULT = { yaw: -0.5, pitch: 0.082, dist: 13, lookYaw: 0, lookPitch: 0 };
const P_NEAR = { ...P_DEFAULT, dist: 6, pitch: 0.25 };
const P_FAR = { ...P_DEFAULT, dist: 40 };
const NATIVE = [3024, 1964];
const perfSet = (tag, viewport, quality, pose) => [
  { name: `${tag}-parked`, kind: 'sequence', frames: 96, viewport, pose, params: { quality } },
  // The app's own auto-orbit: 0.03 rad/s at 60 frames per second.
  { name: `${tag}-idle`, kind: 'sequence', frames: 96, viewport, pose, step: { yaw: 0.0005 }, params: { quality } },
  { name: `${tag}-orbit`, kind: 'sequence', frames: 96, viewport, pose, step: { yaw: 0.002 }, params: { quality } },
  { name: `${tag}-zoom`, kind: 'sequence', frames: 96, viewport, pose, step: { distMul: 0.997 }, params: { quality } },
  { name: `${tag}-exact`, kind: 'exact', frames: 32, viewport, pose, params: { quality } },
];
const PERF = [
  ...perfSet('native75', NATIVE, 75, P_DEFAULT),
  ...perfSet('native80', NATIVE, 80, P_DEFAULT).filter((w) => /orbit|parked|idle/.test(w.name)),
  ...perfSet('native75-near', NATIVE, 75, P_NEAR).filter((w) => /orbit|parked|idle/.test(w.name)),
  ...perfSet('native75-far', NATIVE, 75, P_FAR).filter((w) => /orbit|parked|idle/.test(w.name)),
  ...perfSet('hd100', [1920, 1080], 100, P_DEFAULT),
  { name: 'native75-pan', kind: 'sequence', frames: 96, viewport: NATIVE, pose: P_DEFAULT, step: { lookYaw: 0.0017 }, params: { quality: 75 } },
  { name: 'native75-pitch', kind: 'sequence', frames: 96, viewport: NATIVE, pose: P_DEFAULT, step: { pitch: 0.002 }, params: { quality: 75 } },
  { name: 'native75-orbit-rocks1', kind: 'sequence', frames: 96, viewport: NATIVE, pose: P_DEFAULT, step: { yaw: 0.002 }, params: { quality: 75, rockPopulation: 1 } },
  { name: 'native75-orbit-thin', kind: 'sequence', frames: 96, viewport: NATIVE, pose: P_DEFAULT, step: { yaw: 0.002 }, params: { quality: 75, diskH: 0 } },
  { name: 'native75-orbit-noext', kind: 'sequence', frames: 96, viewport: NATIVE, pose: P_DEFAULT, step: { yaw: 0.002 }, params: { quality: 75, extension: false } },
];

async function perf(label, base) {
  mkdirSync(out, { recursive: true });
  const template = readFileSync(join(here, 'perf.js'), 'utf8'), file = join(out, '.perf.js'), results = [];
  await openBrowser(`${base}/?validationSeed=7341`);
  try {
    for (const work of PERF.filter((w) => !only || new RegExp(only).test(w.name))) {
      const configured = { ...work, params: { ...work.params, ...extraParams } };
      writeFileSync(file, template.replace('/*CONFIG*/null', JSON.stringify({ work: configured, accepted: ACCEPTED })));
      const run = await cli('run-code', `--filename=${file}`);
      const match = /### Result\n(".*")\n/.exec(run.stdout ?? '');
      if (!match) { console.log(`  ${work.name.padEnd(24)} FAILED ${(run.stdout ?? '').split('\n').filter((l) => /Error|timeout/i.test(l)).slice(0, 2).join(' | ')}`); continue; }
      const r = JSON.parse(JSON.parse(match[1]));
      results.push(r);
      const top = Object.entries(r.passes).slice(0, 7).map(([k, v]) => `${k} ${v}`).join(', ');
      console.log(`  ${r.name.padEnd(24)} ${r.sim.join('x').padEnd(10)} frame ${String(r.frameMs).padStart(6)} ms (p10 ${r.p10}, p90 ${r.p90}, n=${r.samples})  ${top}${r.errors.length ? '  GPU ERRORS' : ''}`);
    }
  } finally {
    await cli('close'); rmSync(file, { force: true });
    writeFileSync(join(out, `perf-${label}.json`), JSON.stringify({ url: base, recorded: new Date().toISOString(), results }, null, 1));
  }
}

const main = async () => {
  if (command === 'record' && first) {
    const server = url ? null : await startVite();
    try { process.exitCode = (await record(first, url ?? `http://127.0.0.1:${WORK_PORT}`)) ? 1 : 0; } finally { server?.kill(); }
  } else if (command === 'compare' && first && second) {
    process.exitCode = compare(first, second) ? 1 : 0;
  } else if (command === 'perf' && first) {
    const server = url ? null : await startVite();
    try { await perf(first, url ?? `http://127.0.0.1:${WORK_PORT}`); } finally { server?.kill(); }
  } else if (command === 'check' && first) {
    const server = await startVite();
    let failed;
    try { failed = await record('work', `http://127.0.0.1:${WORK_PORT}`); } finally { server.kill(); }
    process.exitCode = (compare(first, 'work') || failed) ? 1 : 0;
  } else {
    console.log('usage: run.mjs record <set> [--url U] | compare <ref> <set> [--noise S] | check <ref> [--noise S] [--only substring] | perf <label> [--url U]');
    process.exitCode = 2;
  }
};
main().catch((e) => { console.error(e); process.exitCode = 1; });
