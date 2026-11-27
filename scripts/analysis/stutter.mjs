// Consecutive-frame crop analysis for motion smoothness.
// usage: node stutter.mjs <prefix> <count> <tileOffX> <tileOffY>
// temporal: mean |Δ| per consecutive pair (should be uniform for smooth motion; alternating
// high/low means tiles refresh on alternate frames). spatial: |Δ| across 8x8 tile boundary
// columns/rows vs interior ones within each frame (stale tiles offset from fresh ones raise it).
import { execFileSync } from 'node:child_process';
import { readFileSync, existsSync } from 'node:fs';
const [prefix, countS, offXS = '0', offYS = '0'] = process.argv.slice(2);
const count = Number(countS), offX = Number(offXS), offY = Number(offYS);
const S = './';
function loadBmp(pngPath) {
  const bmp = pngPath.replace(/\.png$/, '.bmp');
  if (!existsSync(bmp)) execFileSync('sips', ['-s', 'format', 'bmp', pngPath, '--out', bmp], { stdio: 'ignore' });
  const b = readFileSync(bmp);
  const off = b.readUInt32LE(10), w = b.readInt32LE(18), h = Math.abs(b.readInt32LE(22)), bpp = b.readUInt16LE(28);
  const topDown = b.readInt32LE(22) < 0;
  const stride = Math.floor((w * bpp / 8 + 3) / 4) * 4;
  const px = new Float32Array(w * h);
  for (let y = 0; y < h; y++) { const row = topDown ? y : h - 1 - y; for (let x = 0; x < w; x++) { const o = off + row * stride + x * (bpp / 8); px[y * w + x] = 0.114 * b[o] + 0.587 * b[o + 1] + 0.299 * b[o + 2]; } }
  return { w, h, px };
}
const frames = []; for (let i = 0; i < count; i++) frames.push(loadBmp(`${S}${prefix}-${i}.png`));
const { w, h } = frames[0];
const temporal = [];
for (let f = 1; f < frames.length; f++) { let s = 0; const a = frames[f - 1].px, b = frames[f].px; for (let i = 0; i < w * h; i++) s += Math.abs(a[i] - b[i]); temporal.push(s / (w * h)); }
const mean = temporal.reduce((p, q) => p + q, 0) / temporal.length;
const sd = Math.sqrt(temporal.reduce((p, q) => p + (q - mean) ** 2, 0) / temporal.length);
let alt = 0; for (let i = 1; i < temporal.length; i++) alt += Math.abs(temporal[i] - temporal[i - 1]); alt /= (temporal.length - 1);
console.log(`${prefix}: temporal |Δ| per pair: ${temporal.map((v) => v.toFixed(2)).join(' ')}`);
console.log(`  mean ${mean.toFixed(2)}  sd/mean ${(sd / mean).toFixed(2)}  pair-to-pair swing/mean ${(alt / mean).toFixed(2)}`);
const seams = [];
for (const fr of frames) {
  let sb = 0, nb = 0, si = 0, ni = 0;
  for (let y = 0; y < h; y++) for (let x = 1; x < w; x++) { const d = Math.abs(fr.px[y * w + x] - fr.px[y * w + x - 1]); if (((x + offX) & 7) === 0) { sb += d; nb++; } else { si += d; ni++; } }
  for (let y = 1; y < h; y++) for (let x = 0; x < w; x++) { const d = Math.abs(fr.px[y * w + x] - fr.px[(y - 1) * w + x]); if (((y + offY) & 7) === 0) { sb += d; nb++; } else { si += d; ni++; } }
  seams.push((sb / nb) / (si / ni));
}
console.log(`  tile-seam/interior gradient ratio per frame: ${seams.map((v) => v.toFixed(3)).join(' ')}  (1.00 = no seams)`);
