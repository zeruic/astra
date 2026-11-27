// Frame-to-frame difference per screen region for a burst of screenshots.
// usage: node shimmer.mjs <prefix> <count> [regionSet]   (reads <prefix>-N.png, converts via sips)
// Reports lag-1 and lag-2 mean |Δ| luminance: coherent drift (animation) roughly
// doubles from lag 1 to lag 2, frame-independent noise (jitter shimmer) does not.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

const [prefix, countS, regionSet = 'p1'] = process.argv.slice(2);
const count = Number(countS);
const S = './';

function loadBmp(pngPath) {
  const bmp = pngPath.replace(/\.png$/, '.bmp');
  execFileSync('sips', ['-s', 'format', 'bmp', pngPath, '--out', bmp], { stdio: 'ignore' });
  const b = readFileSync(bmp);
  const off = b.readUInt32LE(10), w = b.readInt32LE(18), h = Math.abs(b.readInt32LE(22)), bpp = b.readUInt16LE(28);
  const topDown = b.readInt32LE(22) < 0;
  const stride = Math.floor((w * bpp / 8 + 3) / 4) * 4;
  const px = new Float32Array(w * h); // luminance
  for (let y = 0; y < h; y++) {
    const row = topDown ? y : h - 1 - y;
    for (let x = 0; x < w; x++) {
      const o = off + row * stride + x * (bpp / 8);
      px[y * w + x] = 0.114 * b[o] + 0.587 * b[o + 1] + 0.299 * b[o + 2];
    }
  }
  return { w, h, px };
}
const frames = [];
for (let i = 0; i < count; i++) frames.push(loadBmp(`${S}${prefix}-${i}.png`));
const { w } = frames[0];
// 1280x720 layouts. p1: default pose after Reset view. p3: Reset view + 100 px upward drag (camera above the disk plane).
const regionSets = {
  p1: {
    windowIn: [580, 160, 760, 330],
    edgeLeft: [470, 170, 560, 400],
    edgeRightTop: [760, 90, 940, 200],
    farSky: [60, 40, 300, 200],
    diskFront: [150, 320, 450, 420],
    diskAtEdge: [560, 380, 760, 470],
  },
  p3: {
    windowUp: [580, 150, 840, 290],
    windowLow: [580, 420, 840, 560],
    edgeAbove: [700, 60, 900, 130],
    edgeLeft: [430, 200, 520, 500],
    outerTopLeft: [40, 40, 300, 250],
    diskFront: [150, 320, 450, 420],
    diskBelowEdge: [560, 600, 800, 660],
  },
};
const regions = regionSets[regionSet];
const lagMean = (x0, y0, x1, y1, lag) => {
  let sum = 0, n = 0, big = 0;
  for (let f = lag; f < frames.length; f++) {
    const a = frames[f - lag].px, b = frames[f].px;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const d = Math.abs(a[y * w + x] - b[y * w + x]); sum += d; n++; if (d > 24) big++;
    }
  }
  return { mean: sum / n, big: 100 * big / n };
};
for (const [name, [x0, y0, x1, y1]] of Object.entries(regions)) {
  const l1 = lagMean(x0, y0, x1, y1, 1);
  const l2 = lagMean(x0, y0, x1, y1, 2);
  console.log(`${name.padEnd(14)} lag1 mean|Δ| ${l1.mean.toFixed(2)}  (>24: ${l1.big.toFixed(2)}%)   lag2 ${l2.mean.toFixed(2)}   lag2/lag1 ${(l2.mean / Math.max(l1.mean, 1e-6)).toFixed(2)}`);
}
