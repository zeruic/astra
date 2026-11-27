/* Startup GPU bake of the deep-sky nebula atlas — the inline port of the
   retired scripts/build-volumetric-nebula-atlas.py (and the reason the
   419 KB PNG asset and its fetch/failure path no longer exist).

   Up to ten localized nebulae (user-set count), each a full 3D volume
   render performed at startup and on count changes:

     noise    three anisotropically blurred gaussian fields (low/mid/fine)
              — hash white noise, then separable wrap gaussian per axis
              with scipy's truncate=4 kernel; per-channel normalization
              uses the ANALYTIC filtered std (Π_axis √Σw²), not a
              reduction, since filtered unit noise has known variance
     density  variant-shaped unions of warped gaussian cloud masses
              (cavity / bipolar / swept), log-normal turbulent occupancy,
              irregular ionized cavities, foreground dust — then a GPU
              histogram + single-thread percentile pass reproduces the
              script's 93rd-percentile density normalization without a
              CPU readback
     lights   two broad area lights integrated through the volume along
              axes (Beer–Lambert prefix transmittance), per variant
     patch    front-to-back integration per patch pixel: ambient dust,
              two-light scattering shaped by soft density normals,
              recombination glow in the ionized interior; exposure
              tonemap and a support fade that kills square borders
     compose  gnomonic tangent-plane placement of the three patches into
              the 4096×2048 equirect atlas (RGB display-encoded radiance,
              A integrated optical depth) — exactly the contract sky.ts
              already consumed from the PNG

   Design constraints carried over from the offline generator: no
   photograph, survey raster, sensor noise, star halo, extracted edge,
   analytic shell or global cloudy floor. An RGB Milky Way derivative
   (NASA SVS Deep Star Maps) and an H-alpha emission mask (NASA LAMBDA)
   were evaluated and rejected during development: lensing magnified their
   diffuse photographic floor into radial pole residue, and local-contrast
   extraction turned emission structure into dried-contour shapes. Detail
   here is carried by mass and illumination throughout the volume — there
   is no abs/noise ridge extraction and no luminous distance shell.

   The volume is 144^3 (the script used 176^3; sigmas scale with the grid
   so spatial statistics match) and every intermediate is destroyed after
   the bake; only the atlas texture persists. The sky deliberately
   re-rolls per bake (fresh visit or count change): placement and hue walk
   the golden angle with jitter — spread, never even — and every other
   spec parameter randomizes per nebula. */

export const NEBULA_VOL = 144;
export const NEBULA_PATCH = 320;
export const NEBULA_ATLAS_W = 4096;
export const NEBULA_ATLAS_H = 2048;
export const NEBULA_DOMAIN = 1.35;
/** Density histogram range/bins for the percentile normalization. */
export const NEBULA_HIST_BINS = 256;
export const NEBULA_HIST_MAX = 4.0;

export interface NebulaSpec {
  seed: number;
  /** 0 = cavity, 1 = bipolar, 2 = swept */
  variant: number;
  targetRa: number;
  targetDec: number;
  angularRadius: number;
  roll: number;
  lineColor: [number, number, number];
  hotColor: [number, number, number];
  dustColor: [number, number, number];
  exposure: number;
  opacity: number;
  /** Blur sigmas for the mid field in SCRIPT voxels (z, y, x). */
  midSigma: [number, number, number];
}

export const MAX_NEBULAE = 10;

/** The curated anisotropies per variant (script's mid_sigma table). */
const MID_SIGMAS: [number, number, number][] = [
  [4.5, 7.5, 4.0],
  [7.5, 4.0, 5.0],
  [3.5, 5.0, 9.5],
];

const mulberry32 = (a: number) => () => {
  a |= 0; a = (a + 0x6D2B79F5) | 0;
  let t = Math.imul(a ^ (a >>> 15), 1 | a);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

const hsv = (h: number, s: number, v: number): [number, number, number] => {
  const hh = ((h % 360) + 360) % 360 / 60;
  const c = v * s;
  const x = c * (1 - Math.abs((hh % 2) - 1));
  const m = v - c;
  const rgb = hh < 1 ? [c, x, 0] : hh < 2 ? [x, c, 0] : hh < 3 ? [0, c, x]
    : hh < 4 ? [0, x, c] : hh < 5 ? [x, 0, c] : [c, 0, x];
  return [rgb[0] + m, rgb[1] + m, rgb[2] + m];
};

/** Roll a fresh sky: `count` nebulae spread evenly-but-not-quite. Placement
    walks the golden angle in right ascension with a latitude ladder plus
    jitter (a jittered Fibonacci layout: no grid, no clumps), and hue walks
    the same golden angle from a random start so colors spread the way the
    positions do without repeating a palette. Everything else — variant,
    radius, roll, exposure, opacity, the noise seeds — rolls per nebula, so
    every bake (each visit, each count change) is a new sky. */
export const generateNebulaSpecs = (
  count: number,
  seed = Math.floor(Math.random() * 0x7fffffff),
): NebulaSpec[] => {
  const rng = mulberry32(seed);
  const n = Math.max(0, Math.min(MAX_NEBULAE, Math.round(count)));
  const specs: NebulaSpec[] = [];
  const hue0 = rng() * 360;
  const GOLDEN = 137.50776405;
  for (let i = 0; i < n; i++) {
    // Fibonacci latitude ladder, deliberately perturbed.
    const t = n === 1 ? 0.5 : (i + 0.5) / n;
    const y = Math.max(-0.96, Math.min(0.96, (1 - 2 * t) + (rng() - 0.5) * 0.5));
    const dec = (Math.asin(y) * 180) / Math.PI;
    const ra = (i * GOLDEN + rng() * 60) % 360;
    const hue = hue0 + i * GOLDEN + (rng() - 0.5) * 48;
    const hotShift = (rng() < 0.5 ? -1 : 1) * (55 + rng() * 70);
    const variant = Math.floor(rng() * 3);
    specs.push({
      seed: Math.floor(rng() * 0x7fffffff),
      variant,
      targetRa: ra,
      targetDec: dec,
      angularRadius: 14 + rng() * 10,
      roll: rng() * 360 - 180,
      lineColor: hsv(hue, 0.78 + 0.17 * rng(), 0.34 + 0.26 * rng()),
      hotColor: hsv(hue + hotShift, 0.45 + 0.25 * rng(), 0.55 + 0.25 * rng()),
      dustColor: hsv(hue + (rng() - 0.5) * 30, 0.6 + 0.2 * rng(), 0.05 + 0.07 * rng()),
      exposure: 1.42 + rng() * 0.3,
      opacity: 2.05 + rng() * 0.55,
      midSigma: MID_SIGMAS[variant],
    });
  }
  return specs;
};

/** Low/fine blur sigmas in SCRIPT voxels (z, y, x). */
export const NEBULA_LOW_SIGMA: [number, number, number] = [14, 17, 12];
export const NEBULA_FINE_SIGMA: [number, number, number] = [1.6, 2.4, 1.45];

/** scipy gaussian_filter kernel radius at its default truncate=4. */
export const nebulaKernelRadius = (sigma: number) =>
  Math.max(1, Math.round(4 * sigma + 0.5));

/** Std of unit white noise after one separable wrap-gaussian axis pass
    (√Σw² of the normalized kernel); the product over axes replaces the
    script's sample-std normalization exactly in expectation. */
export const nebulaAxisStd = (sigma: number): number => {
  const r = nebulaKernelRadius(sigma);
  let sum = 0;
  const w: number[] = [];
  for (let i = -r; i <= r; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    w.push(v);
    sum += v;
  }
  let sq = 0;
  for (const v of w) sq += (v / sum) * (v / sum);
  return Math.sqrt(sq);
};

/** Anchor direction shared with sky.ts's hard-coded centers. */
export const nebulaDirection = (raDeg: number, decDeg: number): [number, number, number] => {
  const lon = (raDeg * Math.PI) / 180;
  const lat = (decDeg * Math.PI) / 180;
  return [Math.cos(lat) * Math.cos(lon), Math.sin(lat), Math.cos(lat) * Math.sin(lon)];
};

export interface NebulaFrame {
  center: [number, number, number];
  east: [number, number, number];
  north: [number, number, number];
  tanExtent: number;
}

/** Rolled gnomonic tangent frame for one spec (the compose pass inverts
    exactly the projection the offline placer used). */
export const nebulaFrame = (spec: NebulaSpec): NebulaFrame => {
  const center = nebulaDirection(spec.targetRa, spec.targetDec);
  const lon = Math.atan2(center[2], center[0]);
  const lat = Math.asin(Math.max(-1, Math.min(1, center[1])));
  const east = [-Math.sin(lon), 0, Math.cos(lon)];
  const north = [
    -Math.sin(lat) * Math.cos(lon), Math.cos(lat), -Math.sin(lat) * Math.sin(lon),
  ];
  const roll = (spec.roll * Math.PI) / 180;
  const c = Math.cos(roll), s = Math.sin(roll);
  const rolledEast = east.map((e, i) => c * e + s * north[i]) as [number, number, number];
  const rolledNorth = east.map((e, i) => -s * e + c * north[i]) as [number, number, number];
  return {
    center,
    east: rolledEast,
    north: rolledNorth,
    tanExtent: Math.tan((spec.angularRadius * Math.PI) / 180),
  };
};

export interface NebulaBlurPlan {
  /** Per axis pass (x, y, z): per-channel sigma (low, mid, fine) in
      144-grid voxels, plus the matching truncate=4 radii. */
  axes: { sigma: [number, number, number]; radius: [number, number, number] }[];
  /** 1/std of each filtered field — the analytic normalization. */
  invStd: [number, number, number];
}

export const nebulaBlurPlan = (spec: NebulaSpec): NebulaBlurPlan => {
  // Script sigmas are in 176-grid voxels over the same physical domain.
  const rescale = NEBULA_VOL / 176;
  // Script order is (z, y, x); our axis passes run x, y, z.
  const per = (zyx: [number, number, number]) =>
    [zyx[2] * rescale, zyx[1] * rescale, zyx[0] * rescale];
  const low = per(NEBULA_LOW_SIGMA);
  const mid = per(spec.midSigma);
  const fine = per(NEBULA_FINE_SIGMA);
  const axes = [0, 1, 2].map((axis) => {
    const sigma: [number, number, number] = [low[axis], mid[axis], fine[axis]];
    return {
      sigma,
      radius: sigma.map(nebulaKernelRadius) as [number, number, number],
    };
  });
  const invStd = [0, 1, 2].map((channel) => {
    let std = 1;
    for (const axis of axes) std *= nebulaAxisStd(axis.sigma[channel]);
    return 1 / Math.max(std, 1e-6);
  }) as [number, number, number];
  return { axes, invStd };
};

const COMMON_W = /* wgsl */ `
const VOL = ${NEBULA_VOL};
const DOMAIN = ${NEBULA_DOMAIN};
const HIST_BINS = ${NEBULA_HIST_BINS}u;
const HIST_MAX = ${NEBULA_HIST_MAX};

fn nbHash(v: vec4u) -> u32 {
  var x = (v.x*0x9E3779B9u) ^ (v.y*0x85EBCA6Bu) ^ (v.z*0xC2B2AE35u) ^ (v.w*0x27D4EB2Fu);
  x = (x ^ (x >> 16u))*0x7FEB352Du;
  x = (x ^ (x >> 15u))*0x846CA68Bu;
  return x ^ (x >> 16u);
}
fn nbUnit(v: vec4u) -> f32 {
  return (f32(nbHash(v) & 0x00FFFFFFu)+0.5)/16777216.0;
}
fn nbSmoothstep(lo: f32, hi: f32, v: f32) -> f32 {
  let t = clamp((v-lo)/(hi-lo), 0.0, 1.0);
  return t*t*(3.0-2.0*t);
}
`;

/* Stage 1: white gaussian noise into r,g,b (low, mid, fine sources). One
   Box–Muller pair per channel from counter-hashed uniforms. */
export const NEBULA_NOISE_W = /* wgsl */ `
struct NoiseUni { seed: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> NU: NoiseUni;
@group(0) @binding(1) var noiseOut: texture_storage_3d<rgba16float, write>;
${COMMON_W}
fn gauss(p: vec3u, channel: u32, seed: u32) -> f32 {
  let u1 = nbUnit(vec4u(p.x, p.y, p.z, seed*8u+channel*2u));
  let u2 = nbUnit(vec4u(p.x, p.y, p.z, seed*8u+channel*2u+1u));
  return sqrt(-2.0*log(max(u1, 1e-7)))*cos(6.28318530718*u2);
}
@compute @workgroup_size(4,4,4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u32(VOL) || gid.y >= u32(VOL) || gid.z >= u32(VOL)) { return; }
  textureStore(noiseOut, gid, vec4f(
    gauss(gid, 0u, NU.seed), gauss(gid, 1u, NU.seed), gauss(gid, 2u, NU.seed), 0.0));
}
`;

/* Stage 2: one separable wrap-gaussian pass along a chosen axis; each
   channel keeps its own sigma/radius (the mid field is anisotropic per
   variant). Runs three times (x, y, z) through a ping-pong pair. */
export const NEBULA_BLUR_W = /* wgsl */ `
struct BlurUni {
  sigma: vec3f, axis: u32,
  radius: vec3u, pad0: u32,
}
@group(0) @binding(0) var<uniform> BU: BlurUni;
@group(0) @binding(1) var blurIn: texture_3d<f32>;
@group(0) @binding(2) var blurOut: texture_storage_3d<rgba16float, write>;
${COMMON_W}
fn axisVec(axis: u32) -> vec3i {
  if (axis == 0u) { return vec3i(1,0,0); }
  if (axis == 1u) { return vec3i(0,1,0); }
  return vec3i(0,0,1);
}
@compute @workgroup_size(4,4,4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u32(VOL) || gid.y >= u32(VOL) || gid.z >= u32(VOL)) { return; }
  let dir = axisVec(BU.axis);
  var acc = vec3f(0.0);
  var wsum = vec3f(0.0);
  let maxR = i32(max(BU.radius.x, max(BU.radius.y, BU.radius.z)));
  for (var i = -maxR; i <= maxR; i++) {
    let p = (vec3i(gid)+dir*i+vec3i(VOL)*2) % vec3i(VOL);
    let s = textureLoad(blurIn, vec3u(p), 0).rgb;
    let fi = f32(i);
    let w = select(vec3f(0.0),
      exp(-fi*fi/(2.0*BU.sigma*BU.sigma)),
      abs(vec3f(fi)) <= vec3f(BU.radius));
    acc += s*w;
    wsum += w;
  }
  textureStore(blurOut, gid, vec4f(acc/max(wsum, vec3f(1e-6)), 0.0));
}
`;

/* Stage 3: the variant-shaped density volume plus its histogram. Broad
   unions of warped cloud masses (soft interiors, never shells), an
   irregular ionized cavity, a filled log-normal turbulent medium, and the
   bipolar variant's foreground dust lane. Density is written PRE
   normalization; the percentile pass supplies the scale. */
export const NEBULA_DENSITY_W = /* wgsl */ `
struct DensityUni {
  invStd: vec3f, variant: u32,
}
@group(0) @binding(0) var<uniform> DU: DensityUni;
@group(0) @binding(1) var fieldsTex: texture_3d<f32>;
@group(0) @binding(2) var densityOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var<storage, read_write> hist: array<atomic<u32>>;
${COMMON_W}
fn fieldAt(p: vec3u) -> vec3f {
  return textureLoad(fieldsTex, p, 0).rgb*DU.invStd;
}
@compute @workgroup_size(4,4,4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u32(VOL) || gid.y >= u32(VOL) || gid.z >= u32(VOL)) { return; }
  let f = fieldAt(gid);
  let low = f.x; let mid = f.y; let fine = f.z;
  // np.roll copies of the low field decorrelate the three warp axes
  // without more full-resolution fields.
  let lowRy = textureLoad(fieldsTex,
    vec3u(gid.x, (gid.y+u32(VOL)-u32(VOL/3)) % u32(VOL), gid.z), 0).r*DU.invStd.x;
  let lowRz = textureLoad(fieldsTex,
    vec3u((gid.x+u32(VOL)-u32(VOL/4)) % u32(VOL), gid.y, gid.z), 0).r*DU.invStd.x;
  let axisStep = 2.0*DOMAIN/f32(VOL-1);
  let x = -DOMAIN + f32(gid.x)*axisStep;
  let y = -DOMAIN + f32(gid.y)*axisStep;
  let z = -DOMAIN + f32(gid.z)*axisStep;
  let xx = x + 0.11*low;
  let yy = y + 0.085*lowRy;
  let zz = z + 0.075*lowRz;

  var body = 0.0;
  var envelope = 0.0;
  var cavity = 1.0;
  var dust = 0.0;
  if (DU.variant == 0u) {
    body =
      1.00*exp(-pow((xx+0.23)/0.64,2.0)-pow((yy-0.02)/0.52,2.0)-pow((zz+0.03)/0.58,2.0))
      +0.82*exp(-pow((xx-0.34)/0.52,2.0)-pow((yy+0.19)/0.41,2.0)-pow((zz-0.12)/0.50,2.0))
      +0.68*exp(-pow((xx+0.37)/0.45,2.0)-pow((yy-0.34)/0.35,2.0)-pow((zz-0.16)/0.43,2.0));
    envelope = nbSmoothstep(0.035, 0.45, body);
    let voidA = exp(-pow((xx+0.08)/0.29,2.0)-pow((yy-0.02)/0.23,2.0)-pow((zz+0.05)/0.27,2.0));
    let voidB = exp(-pow((xx-0.38)/0.22,2.0)-pow((yy+0.04)/0.18,2.0)-pow((zz-0.02)/0.24,2.0));
    cavity = 1.0 - 0.68*max(voidA, 0.65*voidB);
  } else if (DU.variant == 1u) {
    // Tilted 3D axis: the central lane cannot project to a straight stripe.
    let u = (0.68*xx + 0.68*yy + 0.27*zz)*1.15;
    let v = (-0.72*xx + 0.69*yy - 0.08*zz)*1.15;
    let w = (-0.24*xx - 0.14*yy + 0.96*zz)*1.15;
    body =
      0.96*exp(-pow((u-0.34)/0.49,2.0)-pow(v/0.48,2.0)-pow(w/0.53,2.0))
      +0.92*exp(-pow((u+0.36)/0.52,2.0)-pow((v+0.04)/0.46,2.0)-pow((w-0.04)/0.55,2.0))
      +0.32*exp(-pow(u/0.30,2.0)-pow(v/0.32,2.0)-pow(w/0.38,2.0));
    envelope = nbSmoothstep(0.04, 0.43, body);
    cavity = 1.0 - 0.34*exp(-pow(u/0.30,2.0)-pow(v/0.24,2.0)-pow(w/0.30,2.0));
    dust = exp(-pow((u+0.03+0.07*mid)/0.16,2.0)-pow(v/0.58,2.0)-pow((w-0.22)/0.27,2.0))
      *nbSmoothstep(-0.55, 0.72, low+0.35*fine);
  } else {
    // Swept fan of overlapping filled sheets — no radial field, no loop.
    let bend = yy + 0.24*xx*xx - 0.10*zz;
    body =
      0.86*exp(-pow((xx+0.20)/0.82,2.0)-pow((bend-0.22)/0.34,2.0)-pow((zz+0.06)/0.68,2.0))
      +0.68*exp(-pow((xx-0.23)/0.64,2.0)-pow((bend+0.18)/0.30,2.0)-pow((zz-0.12)/0.58,2.0))
      +0.46*exp(-pow((xx+0.50)/0.42,2.0)-pow((yy+0.18)/0.46,2.0)-pow((zz-0.23)/0.45,2.0));
    envelope = nbSmoothstep(0.035, 0.42, body);
  }
  // Transparent breathing room around the tangent patch, from UNWARPED
  // coordinates — a safety window, not the visible silhouette.
  envelope *= (1.0-nbSmoothstep(1.12, 1.30, abs(x)))*(1.0-nbSmoothstep(1.12, 1.30, abs(y)));

  let cloud = 0.72*low + 0.42*mid + 0.12*fine;
  let occupancy = nbSmoothstep(-0.06, 0.72, cloud);
  let billow = exp(clamp(0.38*low + 0.23*mid, -1.0, 1.15));
  var density = pow(max(envelope,0.0), 1.18)*cavity
    *(0.012 + 0.988*pow(occupancy, 1.45))*billow;
  density *= 0.50 + 0.50*nbSmoothstep(-0.38, 0.78, fine);

  textureStore(densityOut, gid, vec4f(density, dust, 0.0, 0.0));
  if (density > 0.01) {
    let bin = min(u32(density/HIST_MAX*f32(HIST_BINS)), HIST_BINS-1u);
    atomicAdd(&hist[bin], 1u);
  }
}
`;

/* Stage 4: single-thread 93rd-percentile scan of the histogram — the
   script's np.percentile(positive, 93) reference — writing 1/reference. */
export const NEBULA_PERCENTILE_W = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> scaleOut: array<f32>;
${COMMON_W}
@compute @workgroup_size(1)
fn main() {
  var total = 0u;
  for (var i = 0u; i < HIST_BINS; i++) { total += atomicLoad(&hist[i]); }
  var reference = 1.0;
  if (total > 0u) {
    let goal = u32(round(f32(total)*0.93));
    var cum = 0u;
    for (var i = 0u; i < HIST_BINS; i++) {
      cum += atomicLoad(&hist[i]);
      if (cum >= goal) {
        reference = (f32(i)+1.0)/f32(HIST_BINS)*HIST_MAX;
        break;
      }
    }
  }
  scaleOut[0] = 1.0/max(reference, 1e-5);
  // Reset for the next nebula's density pass.
  for (var i = 0u; i < HIST_BINS; i++) { atomicStore(&hist[i], 0u); }
}
`;

/* Stage 5: one distant area light integrated through the volume along an
   axis (prefix optical depth EXCLUDING the voxel itself). Runs twice per
   nebula with variant-specific axes/opacities. */
export const NEBULA_LIGHT_W = /* wgsl */ `
struct LightUni {
  axis: u32, reverse: u32, pad0: u32, pad1: u32,
  opacity: f32, pad2: f32, pad3: f32, pad4: f32,
}
@group(0) @binding(0) var<uniform> LU: LightUni;
@group(0) @binding(1) var densityTex: texture_3d<f32>;
@group(0) @binding(2) var<storage, read> densScale: array<f32>;
@group(0) @binding(3) var lightOut: texture_storage_3d<r32float, write>;
${COMMON_W}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u32(VOL) || gid.y >= u32(VOL)) { return; }
  let step = 2.0*DOMAIN/f32(VOL);
  var depth = 0.0;
  for (var i = 0; i < VOL; i++) {
    let along = select(u32(i), u32(VOL-1-i), LU.reverse == 1u);
    var p = vec3u(0u);
    if (LU.axis == 0u) { p = vec3u(along, gid.x, gid.y); }
    else { p = vec3u(gid.x, along, gid.y); }
    textureStore(lightOut, p, vec4f(exp(-depth*step*LU.opacity), 0.0, 0.0, 0.0));
    let d = clamp(textureLoad(densityTex, p, 0).r*densScale[0], 0.0, 2.35);
    depth += d;
  }
}
`;

/* Stage 6: front-to-back Beer–Lambert integration per patch pixel. Dense
   foreground clumps occlude the ionized layers behind them; soft-density
   normals only modulate scattering and cannot manufacture contours. */
export const NEBULA_INTEGRATE_W = /* wgsl */ `
struct IntegrateUni {
  lineColor: vec3f, exposure: f32,
  hotColor: vec3f, opacity: f32,
  dustColor: vec3f, variant: u32,
  invStdLow: f32, pad0: f32, pad1: f32, pad2: f32,
}
@group(0) @binding(0) var<uniform> IU: IntegrateUni;
@group(0) @binding(1) var densityTex: texture_3d<f32>;
@group(0) @binding(2) var volSamp: sampler;
@group(0) @binding(3) var fieldsTex: texture_3d<f32>;
@group(0) @binding(4) var lightATex: texture_3d<f32>;
@group(0) @binding(5) var lightBTex: texture_3d<f32>;
@group(0) @binding(6) var<storage, read> densScale: array<f32>;
@group(0) @binding(7) var patchOut: texture_storage_2d<rgba16float, write>;
${COMMON_W}
fn densityAt(uvw: vec3f) -> f32 {
  let raw = textureSampleLevel(densityTex, volSamp, uvw, 0.0).r;
  return clamp(raw*densScale[0], 0.0, 2.35);
}
fn dustAt(uvw: vec3f) -> f32 {
  return textureSampleLevel(densityTex, volSamp, uvw, 0.0).g;
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let patchN = textureDimensions(patchOut).x;
  if (gid.x >= patchN || gid.y >= patchN) { return; }
  // Patch pixel -> volume column. uvw addresses texel centers.
  let ux = (f32(gid.x)+0.5)/f32(patchN);
  let uy = (f32(gid.y)+0.5)/f32(patchN);
  let x = -DOMAIN + 2.0*DOMAIN*ux;
  let y = -DOMAIN + 2.0*DOMAIN*uy;
  let step = 2.0*DOMAIN/f32(VOL);
  let texel = 1.0/f32(VOL);

  var transmittance = 1.0;
  var radiance = vec3f(0.0);
  for (var zi = 0; zi < VOL; zi++) {
    let uvw = vec3f(ux, uy, (f32(zi)+0.5)*texel);
    let z = -DOMAIN + 2.0*DOMAIN*(f32(zi)+0.5)*texel;
    let d = densityAt(uvw);
    let dust = dustAt(uvw);
    // Warped ionization distance (the warp reuses the blurred low field).
    let low = textureSampleLevel(fieldsTex, volSamp, uvw, 0.0).r*IU.invStdLow;
    let lowRy = textureSampleLevel(fieldsTex, volSamp,
      uvw-vec3f(0.0, f32(VOL/3)*texel, 0.0), 0.0).r*IU.invStdLow;
    let lowRz = textureSampleLevel(fieldsTex, volSamp,
      uvw-vec3f(f32(VOL/4)*texel, 0.0, 0.0), 0.0).r*IU.invStdLow;
    let xx = x + 0.11*low;
    let yy = y + 0.085*lowRy;
    let zz = z + 0.075*lowRz;
    let sourceR = sqrt(pow(xx+0.12,2.0)+pow(yy-0.08,2.0)+pow(zz+0.06,2.0));
    let ion = exp(-pow(sourceR/0.78, 2.0));

    let coldClumps = nbSmoothstep(0.72, 1.55, d)*(1.0-ion);
    let extinction = d*(0.88+1.65*coldClumps) + dust*2.2;

    let ip = vec3u(u32(ux*f32(VOL)), u32(uy*f32(VOL)), u32(zi));
    let visA = textureLoad(lightATex, min(ip, vec3u(u32(VOL-1))), 0).r;
    let visB = textureLoad(lightBTex, min(ip, vec3u(u32(VOL-1))), 0).r;

    // Soft-density normal from a widened central difference (stands in
    // for the script's sigma-1.35 pre-blur before np.gradient).
    let e = 1.5*texel;
    let gx = densityAt(uvw+vec3f(e,0.0,0.0))-densityAt(uvw-vec3f(e,0.0,0.0));
    let gy = densityAt(uvw+vec3f(0.0,e,0.0))-densityAt(uvw-vec3f(0.0,e,0.0));
    let gz = densityAt(uvw+vec3f(0.0,0.0,e))-densityAt(uvw-vec3f(0.0,0.0,e));
    let glen = max(sqrt(gx*gx+gy*gy+gz*gz), 1e-4);
    let nx = -gx/glen; let ny = -gy/glen; let nz = -gz/glen;
    let facingA = clamp(nx*0.78 - ny*0.42 + nz*0.46, 0.0, 1.0);
    let facingB = clamp(-nx*0.36 + ny*0.72 - nz*0.60, 0.0, 1.0);

    let shapeA = 0.20 + 0.80*facingA;
    let shapeB = 0.24 + 0.76*facingB;
    let ambient = d*IU.dustColor*(0.010 + 0.018*ion);
    let scattered = d*(
      IU.lineColor*(0.018 + 1.08*pow(visA, 1.60)*shapeA)
      + IU.hotColor*(0.012 + 0.92*pow(visB, 1.75)*shapeB*(0.18+0.82*ion)));
    let recombination = pow(d, 1.42)*ion*ion
      *(IU.lineColor*0.62 + IU.hotColor*0.38)*0.38;

    radiance += transmittance*(ambient+scattered+recombination)*step;
    transmittance *= exp(-extinction*step*IU.opacity);
  }
  var alpha = 1.0 - transmittance;
  var tone = vec3f(1.0) - exp(-radiance*IU.exposure);
  // Exact suppression of negligible tails: no square patch boundary.
  let support = nbSmoothstep(0.002, 0.055, alpha);
  alpha *= support;
  tone *= support;
  textureStore(patchOut, gid.xy, vec4f(tone, alpha));
}
`;

/* Stage 7: gnomonic placement of up to MAX_NEBULAE patch layers into the
   equirect atlas, source-over in spec order (generated patches rarely
   overlap; the blend keeps overlaps correct). RGB is display-encoded
   exactly like the retired PNG so sky.ts's ^2.2 decode is untouched. A
   zero count writes a fully transparent atlas. */
export const NEBULA_COMPOSE_W = /* wgsl */ `
struct PatchFrame {
  center: vec3f, tanExtent: f32,
  east: vec3f, pad0: f32,
  north: vec3f, pad1: f32,
}
struct ComposeUni {
  count: u32, pad0: u32, pad1: u32, pad2: u32,
  frames: array<PatchFrame, ${MAX_NEBULAE}>,
}
@group(0) @binding(0) var<uniform> CU: ComposeUni;
@group(0) @binding(1) var patches: texture_2d_array<f32>;
@group(0) @binding(2) var patchSamp: sampler;
@group(0) @binding(3) var atlasOut: texture_storage_2d<rgba8unorm, write>;
${COMMON_W}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(atlasOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  // Equirect direction, matching sky.ts: lon = pi - 2pi*(x+0.5)/W.
  let lon = 3.14159265359 - 6.28318530718*(f32(gid.x)+0.5)/f32(dims.x);
  let lat = 1.57079632679 - 3.14159265359*(f32(gid.y)+0.5)/f32(dims.y);
  let view = vec3f(cos(lat)*cos(lon), sin(lat), cos(lat)*sin(lon));
  var outRgb = vec3f(0.0);
  var outA = 0.0;
  for (var i = 0u; i < CU.count; i++) {
    let fr = CU.frames[i];
    let forward = dot(view, fr.center);
    if (forward <= 0.0) { continue; }
    let u = 0.5 + dot(view, fr.east)/forward/(2.0*fr.tanExtent);
    let v = 0.5 - dot(view, fr.north)/forward/(2.0*fr.tanExtent);
    if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) { continue; }
    let s = textureSampleLevel(patches, patchSamp, vec2f(u, v), i, 0.0);
    outRgb = s.rgb*s.a + outRgb*outA*(1.0-s.a);
    outA = s.a + outA*(1.0-s.a);
    outRgb /= max(outA, 1e-6);
  }
  textureStore(atlasOut, gid.xy,
    vec4f(pow(clamp(outRgb, vec3f(0.0), vec3f(1.0)), vec3f(1.0/2.2)), clamp(outA, 0.0, 1.0)));
}
`;
