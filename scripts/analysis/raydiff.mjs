// Compare two gRayFinal readbacks (rg32uint rows, given stride). usage: node raydiff.mjs a.bin b.bin w h bpr [x0 y0 x1 y1]
import { readFileSync } from 'node:fs';
const [fa, fb, wS, hS, bprS, ...z] = process.argv.slice(2);
const w = +wS, h = +hS, bpr = +bprS; const zone = z.length === 4 ? z.map(Number) : [0, 0, w, h];
const A = readFileSync(fa), B = readFileSync(fb);
const rd = (buf, x, y) => [buf.readUInt32LE(y * bpr + x * 8), buf.readUInt32LE(y * bpr + x * 8 + 4)];
const oct = (word) => { const sx = ((word & 0xffff) << 16 >> 16) / 32767, sy = ((word >>> 16) << 16 >> 16) / 32767; let vx = sx, vy = sy, vz = 1 - Math.abs(sx) - Math.abs(sy); if (vz < 0) { const tx = (1 - Math.abs(sy)) * (sx >= 0 ? 1 : -1), ty = (1 - Math.abs(sx)) * (sy >= 0 ? 1 : -1); vx = tx; vy = ty; } const l = Math.hypot(vx, vy, vz) || 1; return [vx / l, vy / l, vz / l]; };
let n = 0, validA = 0, validB = 0, fresh = 0, regionFlip = 0, lodChange = 0, dirGt1e4 = 0, dirGt1e3 = 0, dirGt1e2 = 0, validFlip = 0; const regions = {}; const lodHist = new Array(33).fill(0); const stampsB = {};
let sumAng = 0, nAng = 0;
for (let y = zone[1]; y < zone[3]; y++) for (let x = zone[0]; x < zone[2]; x++) {
  const [ax, ay] = rd(A, x, y), [bx, by] = rd(B, x, y); n++;
  const va = (ay & 4) !== 0, vb = (by & 4) !== 0; if (va) validA++; if (vb) validB++; if (va !== vb) validFlip++;
  const ra = (ay >> 8) & 7, rb = (by >> 8) & 7; regions[rb] = (regions[rb] || 0) + 1;
  const la = (ay >> 3) & 31, lb = (by >> 3) & 31; lodHist[lb]++;
  const sa = ay >>> 16, sb = by >>> 16; stampsB[sb] = (stampsB[sb] || 0) + 1; if (sa !== sb) fresh++;
  if (!(va && vb)) continue;
  if (ra !== rb) { regionFlip++; continue; }
  if (la !== lb) lodChange++;
  const da = oct(ax), db = oct(bx); const dot = Math.min(1, Math.max(-1, da[0] * db[0] + da[1] * db[1] + da[2] * db[2])); const ang = Math.acos(dot);
  sumAng += ang; nAng++; if (ang > 1e-4) dirGt1e4++; if (ang > 1e-3) dirGt1e3++; if (ang > 1e-2) dirGt1e2++;
}
console.log(`zone ${zone.join(',')} n=${n} validA=${validA} validB=${validB} validFlip=${validFlip} stampChanged=${fresh} regionFlip=${regionFlip} lodChange=${lodChange}`);
console.log(`dir change: mean ${(sumAng / Math.max(1, nAng)).toExponential(2)} rad; >1e-4: ${dirGt1e4}  >1e-3: ${dirGt1e3}  >1e-2: ${dirGt1e2}`);
console.log(`regions(B): ${JSON.stringify(regions)}  stamps(B): ${JSON.stringify(stampsB)}`);
console.log(`lod hist(B, quarter steps): ${lodHist.map((v, i) => v ? `${i / 4}:${v}` : '').filter(Boolean).join(' ')}`);
