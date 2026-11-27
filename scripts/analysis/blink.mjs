// Star blink events per frame pair inside a zone: pixels whose luminance jumps
// by more than a threshold between consecutive frames.
// usage: node blink.mjs <prefix> <count> [x0 y0 x1 y1]
import { execFileSync } from 'node:child_process';
import { readFileSync, existsSync } from 'node:fs';
const [prefix, countS, ...rest] = process.argv.slice(2);
const count = Number(countS);
const zone = rest.length === 4 ? rest.map(Number) : [530, 110, 700, 330];
const S = './';
function loadBmp(pngPath) {
  const bmp = pngPath.replace(/\.png$/, '.bmp');
  if (!existsSync(bmp)) execFileSync('sips', ['-s', 'format', 'bmp', pngPath, '--out', bmp], { stdio: 'ignore' });
  const b = readFileSync(bmp);
  const off = b.readUInt32LE(10), w = b.readInt32LE(18), h = Math.abs(b.readInt32LE(22)), bpp = b.readUInt16LE(28);
  const topDown = b.readInt32LE(22) < 0;
  const stride = Math.floor((w * bpp / 8 + 3) / 4) * 4;
  const px = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = topDown ? y : h - 1 - y;
    for (let x = 0; x < w; x++) { const o = off + row * stride + x * (bpp / 8); px[y * w + x] = 0.114 * b[o] + 0.587 * b[o + 1] + 0.299 * b[o + 2]; }
  }
  return { w, h, px };
}
const frames = []; for (let i = 0; i < count; i++) frames.push(loadBmp(`${S}${prefix}-${i}.png`));
const { w } = frames[0]; const [x0, y0, x1, y1] = zone;
const series24 = [], series40 = []; let sum = 0, n = 0;
for (let f = 1; f < frames.length; f++) {
  const a = frames[f - 1].px, b = frames[f].px; let c24 = 0, c40 = 0;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const d = Math.abs(a[y * w + x] - b[y * w + x]); sum += d; n++; if (d > 24) c24++; if (d > 40) c40++; }
  series24.push(c24); series40.push(c40);
}
const avg = (s) => (s.reduce((p, q) => p + q, 0) / s.length).toFixed(1);
console.log(`${prefix.padEnd(14)} zone ${zone.join(',')}  mean|Δ| ${(sum / n).toFixed(2)}  px>24/pair avg ${avg(series24)} [${series24.join(' ')}]  px>40/pair avg ${avg(series40)} [${series40.join(' ')}]`);
