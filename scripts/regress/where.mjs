#!/usr/bin/env node
// Locate the pixels that differ between two saved frames:
//   node scripts/regress/where.mjs <setA> <setB> <frame-file.png>
import { readFileSync } from 'node:fs';
import { inflateSync } from 'node:zlib';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
const out = join(resolve(dirname(fileURLToPath(import.meta.url)), '../..'), 'artifacts/regress');
function decode(file) {
  const b = readFileSync(file); let pos = 8, w = 0, h = 0, ch = 4; const idat = [];
  while (pos < b.length) { const n = b.readUInt32BE(pos), t = b.toString('latin1', pos + 4, pos + 8), d = b.subarray(pos + 8, pos + 8 + n);
    if (t === 'IHDR') { w = d.readUInt32BE(0); h = d.readUInt32BE(4); ch = d[9] === 6 ? 4 : 3; } else if (t === 'IDAT') idat.push(d); pos += 12 + n; }
  const raw = inflateSync(Buffer.concat(idat)), s = w * ch, px = new Uint8Array(h * s);
  for (let y = 0; y < h; y++) { const f = raw[y * (s + 1)], row = raw.subarray(y * (s + 1) + 1, (y + 1) * (s + 1));
    for (let x = 0; x < s; x++) { const l = x >= ch ? px[y * s + x - ch] : 0, u = y ? px[(y - 1) * s + x] : 0, c = y && x >= ch ? px[(y - 1) * s + x - ch] : 0; let p = 0;
      if (f === 1) p = l; else if (f === 2) p = u; else if (f === 3) p = (l + u) >> 1; else if (f === 4) { const e = l + u - c, da = Math.abs(e - l), db = Math.abs(e - u), dc = Math.abs(e - c); p = da <= db && da <= dc ? l : db <= dc ? u : c; }
      px[y * s + x] = (row[x] + p) & 255; } }
  return { w, h, ch, px };
}
const [setA, setB, file] = process.argv.slice(2);
const a = decode(join(out, setA, file)), b = decode(join(out, setB, file));
let n = 0, max = 0, x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1; const first = []; const rows = new Map();
for (let y = 0; y < a.h; y++) for (let x = 0; x < a.w; x++) { let d = 0; for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(a.px[(y * a.w + x) * a.ch + k] - b.px[(y * a.w + x) * a.ch + k]));
  if (d) { n++; max = Math.max(max, d); x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); if (first.length < 12) first.push([x, y, d]); rows.set(y >> 4, (rows.get(y >> 4) ?? 0) + 1); } }
console.log(JSON.stringify({ size: [a.w, a.h], differing: n, max, bbox: n ? [x0, y0, x1, y1] : null, first, perBandOf16Rows: Object.fromEntries([...rows].sort((p, q) => p[0] - q[0])) }));
