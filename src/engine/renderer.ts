import { DebrisDepth } from './debris-depth';
import { withStableStarField } from './wgsl/stable-star-field';
import { StableStarField } from './stable-star-field';
import { StarCatalog } from './star-catalog';
import { TemporalMaterial } from './temporal-material';
import { RepairQueue } from './repair-queue';
import { VolumeMips } from './volume-mips';
import { GpuProfiler } from './gpu-profiler';
import {
  ADVECTION_SCALE, CRITICAL_RAY_STRETCH, CRUST_FILTER_STRENGTH, DONOR_SUPPORT,
  HISTORY_SEARCH_RADIUS, IDLE_REFRESH_MAX_YAW_STEP, LENS_FIXED_MAX_YAW_STEP, LENS_FIXED_RAY_STRETCH,
  LENS_FIXED_TRANSMISSION_REJECTION, MATERIAL_STEP_SCALE, MIN_ROCK_HALF_SIZE, MOVING_GPU_BUDGET_MS, MOVING_REFRESH_EIGHTHS,
  NOISE_FILTER_DISTANCE, NOISE_FILTER_WIDTH, NOISE_LOD_BIAS, PARKED_GPU_BUDGET_MS,
  PARKED_REFRESH_EIGHTHS, REPAIR_TILE_SIZE, REPROJECTION_ITERATIONS, STABLE_SAMPLING_DISTANCE,
  STABLE_SAMPLING_WIDTH, TRANSMISSION_REJECTION, WORLD_REJECTION_TOLERANCE, ZOOM_RESPONSE,
} from './tuning';
/* WebGPU frame graph.

   Passes:                                        runs when
   ─ sky bake + mips (compute, cubemap)           environment params change (debounced)
   ─ star catalogue (compute)                     star density changes
   ─ debris cull/expand (compute), then the       every frame the image changes
     rock raster into three depth buckets
   ─ march (compute, wgsl/inline-volume.ts):      every frame the image changes
     geodesics with the medium integrated
     inside every chord. The temporal variant
     re-marches a share of the pixels (an
     eighth; less while idle)
   ─ temporal variant only: world-space           after the march
     reprojection of the rest, then one exact
     re-trace of the critical rays and of the
     pixels whose history does not fit
   ─ stable star field (or ray-field advance)     after the march
   ─ bucket compose → current HDR frame           after the march
   ─ temporal resolve → accum ping-pong           whenever the march ran
   ─ bright + 4-level halation pyramid            when the HDR image changed
   ─ composite → swapchain (raster)               whenever something is presented

   Antialiasing is temporal: every ray is sub-pixel jittered and the resolve
   blends it into a neighborhood-clamped history, so edges (photon ring, disk
   rim, lensed stars) converge to supersampled quality even in motion. Paused
   + idle switches to clamp-free 1/n accumulation of 64 complete exact jittered
   frames, then goes fully quiescent. */

import { CameraController, type CameraState } from './camera';
import { AutoScaleGovernor, type QualityWorkload } from './auto-quality';
import { horizon, innerHorizon, keplerOmega, materialInnerRadius, realtimeCaptureRadius } from './physics';
import { buildStaticObserverFrame } from './observer';
import {
  ACCUM_MAX, SKY_N, type SimParams, type SimStats,
} from './types';
import { INLINE_VOLUME_W } from './wgsl/inline-volume';
import { DEBRIS_W } from './wgsl/debris';
import { NOISE_BAKE_SIZES, NOISE_BAKE_W } from './wgsl/noise-bake';
import {
  DEBRIS_CLUSTER_COUNT,
  DEBRIS_CULL_FINALIZE_W,
  DEBRIS_CULL_W,
  DEBRIS_EXPAND_LARGE_W,
  DEBRIS_EXPAND_MICRO_W,
  LARGE_MEMBER_BUDGET_TOTAL,
  MICRO_MEMBER_BUDGET,
} from './wgsl/debris-cull';
import { WORK_QUEUE_CAPACITY_OFFSET, workQueueBytes } from './wgsl/work-queue';
import { SKY_MIP_W, SKY_W } from './wgsl/sky';
import {
  NEBULA_ATLAS_H, NEBULA_ATLAS_W, NEBULA_BLUR_W, NEBULA_COMPOSE_W,
  NEBULA_DENSITY_W, NEBULA_HIST_BINS, NEBULA_INTEGRATE_W, NEBULA_LIGHT_W,
  MAX_NEBULAE, NEBULA_NOISE_W, NEBULA_PATCH, NEBULA_PERCENTILE_W, NEBULA_VOL,
  generateNebulaSpecs, nebulaBlurPlan, nebulaDirection, nebulaFrame,
} from './wgsl/nebula-bake';
import { BRIGHT_W, COMPOSITE_W, HALATION_DOWN_W, HALATION_UP_W, RESAMPLE_W, TAA_W } from './wgsl/post';
import { RAY_ADVANCE_W } from './wgsl/ray-advance';

type M3 = Float32Array; // 9 floats, column-major

const skyMipLevelCount = (edge: number): number =>
  Math.floor(Math.log2(Math.max(1, edge))) + 1;

const m3 = (...v: number[]) => new Float32Array(v); // column-major input
const m3Mul = (a: M3, b: M3): M3 => {
  const o = new Float32Array(9);
  for (let c = 0; c < 3; c++)
    for (let r = 0; r < 3; r++)
      o[c * 3 + r] = a[r] * b[c * 3] + a[3 + r] * b[c * 3 + 1] + a[6 + r] * b[c * 3 + 2];
  return o;
};
/* look rotation in the orbit frame: yaw toward `right`, then pitch toward `up`.
   Columns are the rotated (right, up, fwd) axes expressed in the orbit frame. */
const lookM3 = (yaw: number, pitch: number): M3 => {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  return m3(cy, 0, -sy, -sy * sp, cp, -cy * sp, sy * cp, sp, cy * cp);
};
const norm3 = (v: number[]) => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};
const cross3 = (a: number[], b: number[]) => [
  a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
];
const mat3RotXY = (ax: number, ay: number): M3 => {
  const cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay);
  return m3(cy, 0, -sy, sy * sx, cx, cy * sx, sy * cx, -sx, cy * cx);
};
const halton = (i: number, b: number) => {
  let f = 1, r = 0;
  while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); }
  return r;
};
const SKY_DEBOUNCE_MS = 150;
/** Auto-quality evidence horizon: long enough to average vsync quantization,
    short enough that a gesture's cost change dominates it within ~1 s. */
const PERF_WINDOW_MS = 1200;
const DISK_MATERIAL_LIFE = 8;
const DISK_EPOCH_PERIOD = DISK_MATERIAL_LIFE * 65536;
// Rock populations draw indirectly: the cull and expansion passes in
// wgsl/debris-cull.ts write one record per live rock and size both tiers' draws.
/* The shared slider is the dense equatorial scale height. The volumetric
   debris material includes displaced smoke strata above and below that body,
   so its geodesic envelope must be wider than the analytic slab. Keeping the
   expansion in geometry makes the layers real ray intersections with
   parallax, not shade extrusion. */
const diskTraceHeight = (params: Pick<SimParams, 'diskH' | 'diskFlare' | 'smokeThickness'>) =>
  Math.min(0.24, params.diskH * params.diskFlare * params.smokeThickness);

type HalationSize = readonly [width: number, height: number];
/** Shared allocation/dispatch dimensions. The floor-half chain mirrors normal
    mip sizing and remains valid for odd and minimum internal resolutions. */
const halationSizes = (width: number, height: number): readonly [
  HalationSize, HalationSize, HalationSize, HalationSize,
] => {
  const level0: HalationSize = [Math.max(8, width >> 2), Math.max(8, height >> 2)];
  const level1: HalationSize = [Math.max(1, level0[0] >> 1), Math.max(1, level0[1] >> 1)];
  const level2: HalationSize = [Math.max(1, level1[0] >> 1), Math.max(1, level1[1] >> 1)];
  const level3: HalationSize = [Math.max(1, level2[0] >> 1), Math.max(1, level2[1] >> 1)];
  return [level0, level1, level2, level3];
};

const errorDetail = (error: unknown) => {
  if (error instanceof Error) return `${error.name}: ${error.message}`;
  return String(error);
};

const missingWebGpuMessage = () => {
  const origin = location.origin;
  if (!window.isSecureContext) {
    return [
      'WebGPU is blocked because this page is not a secure context.',
      `Current origin: ${origin}`,
      '',
      'Binding Vite to 0.0.0.0 makes the page reachable, but plain HTTP on a LAN address is not WebGPU-eligible. '
        + 'For a phone or another computer, serve Astra through trusted HTTPS or an HTTPS tunnel. '
        + 'localhost/127.0.0.1 works only on the machine running the server.',
    ].join('\n');
  }
  return [
    'WebGPU was not exposed by this browser or operating system.',
    `Current origin: ${origin} (secure context)`,
    '',
    'Check the browser’s WebGPU setting and reload. On Safari, also verify that the OS supports WebGPU '
      + 'and that Lockdown Mode or device policy is not disabling it.',
  ].join('\n');
};

interface SceneUniformState {
  tanHalfFov: number;
  diskInner: number;
  diskOuter: number;
  spin: number;
  /** Kerr-Newman charge q = Q/M (already constrained with spin by the store). */
  charge: number;
  rPlus: number;
  rMinus: number;
  pivotOmega: number;
}

interface CameraBasisState {
  pos: [number, number, number];
  basis: M3;
}

/** CPU-side scene derivation kept in one place so the ISCO/extent/orbital
    frequency contract has a single authority — every consumer (uniforms,
    debris cull, auto-orbit pivots) must derive from here, never re-derive. */
const deriveSceneUniformState = (params: SimParams): SceneUniformState => {
  const tanHalfFov = Math.tan(params.fov * Math.PI / 360);
  const spin = params.spin;
  const charge = params.charge;
  const diskInner = materialInnerRadius(spin, charge);
  const diskOuter = Math.max(params.diskOut, diskInner + 2.5);
  // Prograde Kerr-Newman Keplerian frequency; q = 0 is the Kerr closed form.
  const omegaAt = (radius: number) => keplerOmega(radius, spin, charge);
  return {
    tanHalfFov,
    diskInner,
    diskOuter,
    spin,
    charge,
    rPlus: horizon(spin, charge),
    rMinus: innerHorizon(spin, charge),
    pivotOmega: omegaAt(Math.sqrt(Math.max(diskInner * diskOuter, 1))),
  };
};

/** Exact orbit/head-look basis. */
const cameraBasisForState = (camera: CameraState): CameraBasisState => {
  const cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
  const pos: [number, number, number] = [
    camera.dist * cp * Math.cos(camera.yaw),
    camera.dist * cp * Math.sin(camera.yaw),
    camera.dist * sp,
  ];
  if (Math.abs(pos[2]) < 0.02) pos[2] = 0.02;
  const fwd = norm3([-pos[0], -pos[1], -pos[2]]);
  const right = norm3(cross3(fwd, [0, 0, 1]));
  const up = cross3(right, fwd);
  const orbitBasis = m3(
    right[0], right[1], right[2],
    up[0], up[1], up[2],
    fwd[0], fwd[1], fwd[2],
  );
  return {
    pos,
    basis: m3Mul(orbitBasis, lookM3(camera.lookYaw, camera.lookPitch)),
  };
};

/* Local error tolerance and step budget of the interior continuation
   (extension.ts, adaptive Dormand-Prince). 1e-6 reproduces the binary64
   reference to ~3e-6 rad median / 4e-5 rad p99 on quiet window rays at ~35
   accepted steps plus ~4 retries; the budget covers the tail of the
   distribution (critical-curve rays wind for hundreds of steps). */
const EXTENSION_TOL = 1e-6;
const EXTENSION_MAX_STEPS = 400;

const buildGeometryUniform = (
  scene: SceneUniformState,
  params: SimParams,
  camera: CameraState,
  basisState: CameraBasisState,
  diskHeight: number,
  width: number,
  height: number,
  maxSteps: number,
  traceMode: number,
  jitter: readonly [number, number],
  frameStamp = 0,
  target = new Float32Array(48),
) => {
  const { pos, basis } = basisState;
  const observer = buildStaticObserverFrame(pos, scene.spin, {
    right: [basis[0]!, basis[1]!, basis[2]!],
    up: [basis[3]!, basis[4]!, basis[5]!],
    forward: [basis[6]!, basis[7]!, basis[8]!],
  }, scene.charge);
  const frame = observer.covariant;
  target.set([
    pos[0], pos[1], pos[2], scene.tanHalfFov,
    ...frame.observer,
    ...frame.right,
    ...frame.up,
    ...frame.forward,
    scene.spin, scene.diskInner, scene.diskOuter, Math.max(32, camera.dist + 10),
    maxSteps, traceMode, diskHeight, width,
    height, jitter[0], jitter[1], realtimeCaptureRadius(scene.spin, scene.charge),
    // Kerr-Newman charge and the maximal-extension controls (Uni tail).
    scene.charge * scene.charge, params.extension ? 1 : 0, params.topoHorizon, params.topoErgo,
    params.topoGrid, params.topoEdge, params.ringGlow, params.ringWidth,
    params.ctcTint, EXTENSION_TOL, EXTENSION_MAX_STEPS, frameStamp,
    params.smokeOpacity,
  ], 0);
  return target;
};

/** Lapse of the static observer at the camera (Kerr-Newman, Kerr-Schild
    form). The march's gravitational redshift is measured relative to it, and
    so is the reflected light of the rocks. */
const cameraLapseAt = (
  scene: SceneUniformState,
  cameraPosition: readonly [number, number, number],
) => {
  // `r` is the oblate Kerr-Schild radius of the camera.
  const rho2 = cameraPosition[0] * cameraPosition[0]
    + cameraPosition[1] * cameraPosition[1]
    + cameraPosition[2] * cameraPosition[2];
  const a2 = scene.spin * scene.spin;
  const q = rho2 - a2;
  const r2 = Math.max(
    1e-8,
    0.5 * (q + Math.sqrt(q * q + 4 * a2 * cameraPosition[2] * cameraPosition[2])),
  );
  const r = Math.sqrt(r2);
  // Kerr-Schild scalar (2r - q^2) r^2 / (r^4 + a^2 z^2).
  const lapseF = (2 * r - scene.charge * scene.charge) * r2 / Math.max(
    1e-8,
    r2 * r2 + a2 * cameraPosition[2] * cameraPosition[2],
  );
  return Math.sqrt(Math.max(1 - lapseF, 1e-4));
};

interface NoiseMip { size: number; data: Uint8Array }
let diskNoiseMipCache: NoiseMip[] | null = null;

/* A compact, deterministic 3-D value-noise lattice. Four decorrelated
   channels plus a full averaged mip chain replace dozens of shader hashes per
   disk hit and give the shade pass a real band limit. */
const makeDiskNoiseMips = (): NoiseMip[] => {
  if (diskNoiseMipCache) return diskNoiseMipCache;
  const hash = (v: number) => {
    v ^= v >>> 16; v = Math.imul(v, 0x7feb352d);
    v ^= v >>> 15; v = Math.imul(v, 0x846ca68b);
    return (v ^ (v >>> 16)) >>> 0;
  };
  const lattice = (x: number, y: number, z: number, cells: number, seed: number) => {
    x = ((x % cells) + cells) % cells;
    y = ((y % cells) + cells) % cells;
    z = ((z % cells) + cells) % cells;
    return hash(Math.imul(x + 17, 73856093) ^ Math.imul(y + 31, 19349663)
      ^ Math.imul(z + 47, 83492791) ^ seed) / 0xffffffff;
  };
  const valueAt = (x: number, y: number, z: number, cell: number, seed: number) => {
    const cells = 64 / cell;
    if (cell === 1) return lattice(x, y, z, cells, seed);
    const gx = x / cell, gy = y / cell, gz = z / cell;
    const ix = Math.floor(gx), iy = Math.floor(gy), iz = Math.floor(gz);
    const sx0 = gx - ix, sy0 = gy - iy, sz0 = gz - iz;
    const sx = sx0 * sx0 * (3 - 2 * sx0);
    const sy = sy0 * sy0 * (3 - 2 * sy0);
    const sz = sz0 * sz0 * (3 - 2 * sz0);
    const mix = (a: number, b: number, t: number) => a + (b - a) * t;
    const z0 = mix(
      mix(lattice(ix, iy, iz, cells, seed), lattice(ix + 1, iy, iz, cells, seed), sx),
      mix(lattice(ix, iy + 1, iz, cells, seed), lattice(ix + 1, iy + 1, iz, cells, seed), sx), sy,
    );
    const z1 = mix(
      mix(lattice(ix, iy, iz + 1, cells, seed), lattice(ix + 1, iy, iz + 1, cells, seed), sx),
      mix(lattice(ix, iy + 1, iz + 1, cells, seed), lattice(ix + 1, iy + 1, iz + 1, cells, seed), sx), sy,
    );
    // Coarse value noise has lower variance than its lattice. A mild centered
    // gain keeps the broad/medium channels useful after trilinear filtering.
    return Math.min(1, Math.max(0, 0.5 + (mix(z0, z1, sz) - 0.5) * 1.35));
  };
  let size = 64;
  let data = new Uint8Array(size * size * size * 4);
  // Bake a small hierarchy into every channel instead of asking one lattice
  // scale to serve as both cloud body and surface texture. Runtime still pays
  // for one RGBA fetch: these octaves are generated once on the CPU.
  const channelRecipes: ReadonlyArray<ReadonlyArray<readonly [number, number]>> = [
    [[8, 0.48], [4, 0.34], [2, 0.18]], // broad cloud banks with eroded faces
    [[4, 0.46], [2, 0.36], [1, 0.18]], // coherent lifted plumes
    [[4, 0.24], [2, 0.42], [1, 0.34]], // medium/fine boundary breakup
    [[2, 0.38], [1, 0.62]],            // compact knot modulation
  ];
  const channelSeed = [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344];
  const octaveSalt = [0x9e3779b9, 0x7f4a7c15, 0x94d049bb];
  const turbulentAt = (
    x: number, y: number, z: number,
    recipe: ReadonlyArray<readonly [number, number]>, seed: number,
  ) => {
    let value = 0;
    for (let octave = 0; octave < recipe.length; octave++) {
      const [cell, weight] = recipe[octave]!;
      value += weight * valueAt(
        x, y, z, cell, (seed ^ octaveSalt[octave]!) >>> 0,
      );
    }
    // Independent octaves contract variance. Restore useful filled interiors
    // without extracting ridges or midpoint contours.
    return Math.min(1, Math.max(0, 0.5 + (value - 0.5) * 1.40));
  };
  for (let z = 0; z < size; z++) for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const i = ((z * size + y) * size + x) * 4;
    // RGBA carries broad, medium, fine, and independent fine structure in one
    // fetch. Runtime shading can therefore regain multi-scale smoke after the
    // two finite-lifetime generations consumed the other two reads; coherent
    // debris uses the medium channel as its island and the independent channel
    // only as an intensity modulator rather than exposing single-texel sparks.
    for (let c = 0; c < 4; c++) {
      data[i + c] = Math.round(
        turbulentAt(x, y, z, channelRecipes[c]!, channelSeed[c]!)*255,
      );
    }
  }
  const mips: NoiseMip[] = [{ size, data }];
  while (size > 1) {
    const prev = data, ps = size;
    size >>= 1;
    data = new Uint8Array(size * size * size * 4);
    for (let z = 0; z < size; z++) for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const dst = ((z * size + y) * size + x) * 4;
      for (let c = 0; c < 4; c++) {
        let sum = 0;
        for (let dz = 0; dz < 2; dz++) for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
          sum += prev[((((z * 2 + dz) * ps + y * 2 + dy) * ps + x * 2 + dx) * 4) + c];
        }
        data[dst + c] = Math.round(sum / 8);
      }
    }
    mips.push({ size, data });
  }
  diskNoiseMipCache = mips;
  return mips;
};

export class BlackHoleRenderer {
  readonly camera = new CameraController();
  onStats: ((s: SimStats) => void) | null = null;
  onError: ((msg: string) => void) | null = null;
  onReady: (() => void) | null = null;
  /** Startup progress 0..1: adapter/device/assets, then pipeline compiles
      (the long pole), then 1.0 exactly when the first frame is submitted. */
  onProgress: ((frac: number) => void) | null = null;

  private canvas: HTMLCanvasElement;
  private params: SimParams;
  private device: GPUDevice | null = null;
  private gpuProfiler: GpuProfiler | null = null;
  private repairQueue: RepairQueue | null = null;
  private temporalMaterial: TemporalMaterial | null = null;
  private historyCamera: CameraState | null = null;
  private stableStarField: StableStarField | null = null;
  private starCatalog: StarCatalog | null = null;
  /** The pose whose field a full-refresh zoom adopted as the star reference;
      dropped once the pitch or distance leaves it. */
  private zoomStarReferencePose: CameraState | null = null;
  private debrisDepthLayers: DebrisDepth | null = null;
  /** The march's bind group for the exact repairs (RepairQueue.refineGroup). */
  private repairGroup: GPUBindGroup | null = null;
  private repairBoundQueue: GPUBuffer | null = null;
  /** The march's bind group entries; the repair, history-repair and star
      passes derive their groups from them. */
  private inlineEntries: GPUBindGroupEntry[] = [];
  private validationAllowApproximate = false;
  readonly validationErrors: string[] = [];
  private validationHideDebris = false;
  private validationOrderedRocks = false;
  private validationFrameListener: (() => void) | null = null;
  private validationFrameReject: ((reason: Error) => void) | null = null;
  private validationMode: 'off' | 'exact' | 'parked' | 'moving' = 'off';
  private validationDelta = 0;
  private validationPoseSequence: CameraState[] | null = null;
  private ctx: GPUCanvasContext | null = null;
  private fmt!: GPUTextureFormat;
  private disposed = false;
  private ready = false;
  private raf = 0;
  private startGen = 0;

  // pipelines
  private pSky: GPUComputePipeline | null = null;
  private pSkyMip: GPUComputePipeline | null = null;
  /** Base march variant, compiled at startup so that a march is ready before
      the first frame: TAA off, captures, and every frame while the temporal
      variant is still compiling. */
  private pMarchBase: GPUComputePipeline | null = null;
  /** Pipelines compiled on first use: the temporal march and stable stars. */
  private lazyPipelines = new Map<string, GPUComputePipeline>();
  private pendingPipelines = new Set<string>();
  private failedPipelines = new Set<string>();
  /** The march variant of the last frame: 'temporal' or 'base'. */
  private activeMarchKey = 'base';
  private pTaa: GPUComputePipeline | null = null;
  private pBright: GPUComputePipeline | null = null;
  private pHalationDown: GPUComputePipeline | null = null;
  private pHalationUp: GPUComputePipeline | null = null;
  private pResample: GPUComputePipeline | null = null;
  /** The device can bind six rgba16float targets: one rock pass writes all
      three depth layers. Otherwise one pass per layer. */
  private rockLayersAtOnce = false;
  private pDebris: GPURenderPipeline | null = null;
  private pDebrisMicro: GPURenderPipeline | null = null;
  private pComposite: GPURenderPipeline | null = null;

  // layouts
  private inlineBGL!: GPUBindGroupLayout;
  private skyBGL!: GPUBindGroupLayout;
  private skyMipBGL!: GPUBindGroupLayout;
  private taaBGL!: GPUBindGroupLayout;
  private filtBGL!: GPUBindGroupLayout;
  private halationUpBGL!: GPUBindGroupLayout;
  private debrisBGL!: GPUBindGroupLayout;
  private compBGL!: GPUBindGroupLayout;

  // resources
  private samp!: GPUSampler;
  private diskNoiseSamp!: GPUSampler;
  private astronomicalSkySamp!: GPUSampler;
  private inlineGeoU!: GPUBuffer;
  private inlineU!: GPUBuffer;
  private skyU!: GPUBuffer;
  private skyCentersU!: GPUBuffer;
  private taaU!: GPUBuffer;
  private compU!: GPUBuffer;
  private debrisU!: GPUBuffer;
  private skyTex!: GPUTexture;
  private skyCubeView!: GPUTextureView;
  private astronomicalSkyTex!: GPUTexture;
  private astronomicalSkyView!: GPUTextureView;
  /* Nebula-atlas bake pipelines: seven single-shot compute stages that
     synthesize the deep-sky atlas at startup (see wgsl/nebula-bake.ts). */
  private pNebNoise: GPUComputePipeline | null = null;
  private pNebBlur: GPUComputePipeline | null = null;
  private pNebDensity: GPUComputePipeline | null = null;
  private pNebPercentile: GPUComputePipeline | null = null;
  private pNebLight: GPUComputePipeline | null = null;
  private pNebIntegrate: GPUComputePipeline | null = null;
  private pNebCompose: GPUComputePipeline | null = null;
  private nebNoiseBGL!: GPUBindGroupLayout;
  private nebBlurBGL!: GPUBindGroupLayout;
  private nebDensityBGL!: GPUBindGroupLayout;
  private nebPercentileBGL!: GPUBindGroupLayout;
  private nebLightBGL!: GPUBindGroupLayout;
  private nebIntegrateBGL!: GPUBindGroupLayout;
  private nebComposeBGL!: GPUBindGroupLayout;
  private nebulaPipesReady: Promise<unknown>[] = [];
  /** Serializes atlas bakes: stages share one uniform buffer, so a count
      change during a running bake must queue behind it, never interleave. */
  private nebulaBakeChain: Promise<void> = Promise.resolve();
  /** Live-selected cubemap edge. The sky is static between environment
      edits, so spending memory here sharpens the background without adding
      another steady-state shade instruction or texture read. */
  private skyN = SKY_N;
  private diskNoiseTex!: GPUTexture;
  private bakeNoiseTex: GPUTexture[] = [];
  private bakeNoiseViews: GPUTextureView[] = [];
  private bakeNoiseMoments: GPUTexture[] = [];
  private diskNoiseView!: GPUTextureView;
  private crustMomentsTex!: GPUTexture;
  private simTargets: {
    /* Rock depth buckets (wgsl/debris-depth.ts): bucketPrefix holds the
       medium in front of each bucket, bucketInfo the medium's depth span, the
       sky LOD and capture flag, and the bucket coverages; bucketSpanPrev is
       last frame's depth span (layer 0 of bucketInfo). gRay is the march's escape-direction field.
       The one-element work queue only fills binding 1 for the pipelines
       that do not use it. */
    bucketPrefix: GPUTexture; bucketInfo: GPUTexture; gRay: GPUTexture;
    bucketColor: GPUTexture; bucketDistance: GPUTexture;
    bucketSpanPrev: GPUTexture; bucketPrefixWarp: GPUTexture;
    /* Last frame's final field (gRayFinal), copied after every frame.
       Neighbour differences within an 8x8 tile give the march a per-pixel
       escape-direction gradient: it de-jitters the direction the star layer
       reads and sizes the diffuse-sky mip footprint. */
    gRayPrev: GPUTexture;
    /* This frame's complete field: pixels the march wrote plus stale pixels
       rotated to the current pose by the advance pass. The composite reads
       it; it is what gRayPrev copies. */
    gRayFinal: GPUTexture;
    workQueue: GPUBuffer;
    cur: GPUTexture;
    inlineFront: GPUTexture;
    materialPoint: GPUTexture; materialPointPrev: GPUTexture;
    materialFrontPrev: GPUTexture;
    materialPointWarp: GPUTexture; materialFrontWarp: GPUTexture;
    debrisDepth: GPUTexture; accum: GPUTexture[];
    bloomL0: GPUTexture; bloomL1: GPUTexture; bloomL2: GPUTexture; bloomL3: GPUTexture;
    bloomUp2: GPUTexture; bloomUp1: GPUTexture; bloomUp0: GPUTexture;
  } | null = null;
  private curView!: GPUTextureView;
  private debrisDepthView!: GPUTextureView;
  private skyBG!: GPUBindGroup;
  private skyMipBGs: GPUBindGroup[] = [];
  private inlineBG!: GPUBindGroup;
  private rayAdvanceBGL!: GPUBindGroupLayout;
  private rayAdvanceBG!: GPUBindGroup;
  private pRayAdvance: GPUComputePipeline | null = null;
  private rayAdvanceU!: GPUBuffer;
  /** Camera basis of the last marched frame, for the one-frame rotation the
      advance pass applies to stale escape directions. */
  private prevBasis: Float32Array | null = null;
  /** 16-bit stamp the march writes into gRay so the advance pass can tell
      this frame's pixels from stale ones. Never 0 (the cleared value). */
  private frameStamp = 0;
  private debrisCullBGL!: GPUBindGroupLayout;
  private debrisCullBG!: GPUBindGroup;
  private debrisCullFinalizeBGL!: GPUBindGroupLayout;
  private debrisCullFinalizeBG!: GPUBindGroup;
  private pDebrisCull: GPUComputePipeline | null = null;
  private pDebrisExpandMicro: GPUComputePipeline | null = null;
  private pDebrisExpandLarge: GPUComputePipeline | null = null;
  private debrisExpandLargeBG!: GPUBindGroup;
  private debrisExpandBGL!: GPUBindGroupLayout;
  private debrisExpandBG!: GPUBindGroup;
  private pDebrisCullFinalize: GPUComputePipeline | null = null;
  private microRecordsBuf: GPUBuffer | null = null;
  private microCountBuf: GPUBuffer | null = null;
  private largeRecordsBuf: GPUBuffer | null = null;
  private largeCountBuf: GPUBuffer | null = null;
  private clusterInfoBuf: GPUBuffer | null = null;
  private debrisPopulationCapacity = 1;
  private debrisArgsLarge: GPUBuffer | null = null;
  private debrisArgsMicro: GPUBuffer | null = null;
  private taaBG: GPUBindGroup[] = [];
  private brightBG: GPUBindGroup[] = [];
  private halationDownBGs: GPUBindGroup[] = [];
  private halationUpBGs: GPUBindGroup[] = [];
  private compBG: GPUBindGroup[] = [];

  // frame state
  private simW = 8; private simH = 8;
  private resScale = 0.62;
  private autoScale = 0.62;
  private qualityGovernor = new AutoScaleGovernor(this.autoScale);
  private warmupUntil = 0;
  private rawLastT = 0;
  private lastQualitySubmitted = false;
  private tDisk = 0;
  // rigid material rotation, integrated per-frame and wrapped — never derived
  // as tDisk*omPivot (see materialPhases in shade.ts for why)
  // Material C follows the slower signed angular drift induced by the NPGS
  // spiral-inflow coordinate, not A's direct Keplerian pattern rotation.
  private debrisPhase = 0;
  // previous-frame camera pose, for the motion-adaptive TAA blend weight.
  // Both fw AND right are tracked: near the pitch clamp a yaw orbit is mostly
  // ROLL about the view axis, which leaves fw unchanged — right catches it.
  private prevPos = [0, 0, 0];
  private prevFw = [0, 0, 1];
  private prevRt = [1, 0, 0];
  private lastT = 0;
  private nextT: number | undefined;
  private accumN = 0;
  private readIdx = 0;
  private jitterSeq = 0;
  private histValid = false;
  /** The resolved image was copied into the targets of a new render scale
      and has not been blended into yet. */
  private accumCarried = false;
  private skyDirty = true;
  private skyPendingAt = -1;
  private geoDirty = true;
  private shadeDirty = true;
  private presentDirty = true;
  private bloomStale = true;
  private lastPoseKey = '';
  private prev: SimParams;
  private stage = new Float32Array(64); // uniform staging scratch
  private pipelineTotal = 0;
  private pipelineDone = 0;
  private firstFramePresented = false;
  /* Capture mode: the live loop keeps running, but the simulation clock and
     camera only advance through explicit one-shot steps, the render scale is
     forced to native, and TAA idle accumulation is used as the supersampler.
     The capture methods below drive frames via captureTick. */
  private captureActive = false;
  private captureStepDt: number | null = null;
  private capturePriorScale = 1;
  private captureTick: (() => void) | null = null;
  /** Nonzero while capturing at an explicit resolution: the swapchain is
      retargeted to these dimensions (the live view may exceed the visible
      viewport — on iOS the page never gets the full screen, but a capture
      can still render it). */
  private captureTargetW = 0;
  private captureTargetH = 0;
  /* A WebGPU canvas is only a readable image source inside the task that
     submitted its frame — after present, the current texture is cleared. So
     every capture output goes through an in-frame blit to this 2D staging
     canvas, which retains its bitmap indefinitely for PNG encode / the
     video encoder to read at leisure. */
  private captureBlitCanvas: HTMLCanvasElement | null = null;
  private captureBlitResolve: (() => void) | null = null;
  private captureBlitReject: ((e: Error) => void) | null = null;
  // stats. `frames` is monotonic — it doubles as the per-pixel refresh
  // phase counter, and resetting it ever (an old stats-window bug) left
  // pixels stale for doubled intervals twice a second.
  private frames = 0; private statT0 = 0;
  /* Honest pacing: fps and p95 count GPU COMPLETIONS, not rAF submissions.
     The submit loop can outrun a saturated GPU (Safari queues unboundedly),
     which once showed "40 fps" while the image visibly updated at ~5 Hz —
     the queue was seconds deep. framesInFlight caps that depth at 2, which
     simultaneously bounds input-to-photon latency to about two GPU frames. */
  private framesInFlight = 0;
  private completedFrames = 0;
  private completionDts: number[] = [];
  private lastCompletionT = 0;
  /* Auto-quality evidence windows: completion timestamps and in-flight-skip
     timestamps over the last ~1.2 s. These are the controller's only frame
     signals — see auto-quality.ts for why rAF statistics were retired. */
  private perfCompletions: number[] = [];
  private perfSkips: number[] = [];

  constructor(canvas: HTMLCanvasElement, params: SimParams) {
    this.canvas = canvas;
    this.params = { ...params };
    this.prev = { ...params };
    this.skyN = SKY_N;
    this.camera.fov = params.fov;
    this.resScale = params.quality > 0
      ? Math.min(100, params.quality) / 100
      : this.autoScale;
  }

  async start() {
    const gen = ++this.startGen;
    cancelAnimationFrame(this.raf); // device-loss recovery must not stack loops
    this.ready = false;
    this.firstFramePresented = false;
    this.pipelineTotal = 0;
    this.pipelineDone = 0;
    this.framesInFlight = 0;
    this.completedFrames = 0;
    this.completionDts.length = 0;
    this.lastCompletionT = 0;
    this.perfCompletions.length = 0;
    this.perfSkips.length = 0;
    this.onProgress?.(0.02);
    // A recovered device may have the same canvas dimensions, but resources
    // created by the lost device are never reusable by the replacement.
    this.destroySimTargets();
    // Async pipeline promises from a lost device can resolve after recovery.
    // Clear every handle up front; guarded assignments below accept only the
    // pipelines compiled for this start generation and device.
    this.pSky = this.pSkyMip = this.pMarchBase = null;
    this.lazyPipelines.clear(); this.pendingPipelines.clear(); this.failedPipelines.clear();
    this.pTaa = this.pBright = this.pHalationDown = this.pHalationUp = null;
    this.pResample = null;
    this.pDebris = this.pDebrisMicro = this.pComposite = null;
    if (!navigator.gpu) {
      this.onError?.(missingWebGpuMessage());
      return;
    }
    let adapter: GPUAdapter | null = null;
    let adapterError = '';
    try {
      adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    } catch (error) {
      adapterError = errorDetail(error);
    }
    if (this.disposed || gen !== this.startGen) return;
    if (!adapter) {
      this.onError?.('WebGPU adapter unavailable — the browser reports no compatible GPU.'
        + (adapterError ? `\n\nAdapter request failed: ${adapterError}` : ''));
      return;
    }
    const requiredFeatures: GPUFeatureName[] = [];
    if (adapter.features.has('timestamp-query')) requiredFeatures.push('timestamp-query');
    // The march binds five storage textures (ray field, bucket prefixes and
    // info, the medium, scattering points); the WebGPU default per-stage
    // limit is four, so request the adapter's real limit.
    const storageTextureLimit = Math.min(
      8, adapter.limits.maxStorageTexturesPerShaderStage);
    const requiredLimits: Record<string, number> = storageTextureLimit > 4
      ? { maxStorageTexturesPerShaderStage: storageTextureLimit }
      : {};
    requiredLimits.maxSampledTexturesPerShaderStage = Math.min(
      24, adapter.limits.maxSampledTexturesPerShaderStage);
    requiredLimits.maxStorageBufferBindingSize = Math.min(
      512 * 1024 * 1024, adapter.limits.maxStorageBufferBindingSize);
    // Dawn may zero-initialize a large 3D cache texture through an internal
    // staging buffer. Request the supported buffer limit without allocating
    // such a buffer ourselves; storage bindings retain their separate cap.
    requiredLimits.maxBufferSize = adapter.limits.maxBufferSize;
    // Six rgba16float targets let one rock pass write all three depth
    // layers; the default budget of 32 bytes per sample holds only four.
    const rockLayersAtOnce = adapter.limits.maxColorAttachmentBytesPerSample >= 48
      && adapter.limits.maxColorAttachments >= 6;
    if (rockLayersAtOnce) requiredLimits.maxColorAttachmentBytesPerSample = 48;
    let device: GPUDevice;
    try {
      device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
    } catch (error) {
      if (!this.disposed && gen === this.startGen) {
        this.onError?.(`WebGPU device creation failed.\n\n${errorDetail(error)}`);
      }
      return;
    }
    if (this.disposed || gen !== this.startGen) { device.destroy(); return; }
    this.onProgress?.(0.12);
    this.device = device;
    this.rockLayersAtOnce = rockLayersAtOnce;
    this.repairQueue = new RepairQueue(device);
    this.debrisDepthLayers = new DebrisDepth(device);
    this.stableStarField = new StableStarField(device);
    this.starCatalog = new StarCatalog(device);
    this.temporalMaterial = new TemporalMaterial(device, (error) => {
      if (gen !== this.startGen || this.disposed) return;
      this.validationErrors.push(String(error));
      this.onError?.(`World reprojection shader failed: ${error}`);
    });
    this.gpuProfiler = device.features.has('timestamp-query') ? new GpuProfiler(device) : null;
    device.addEventListener('uncapturederror', (event) => {
      const message = event.error.message;
      if (this.validationErrors.includes(message)) return;
      this.validationErrors.push(message);
      if (this.validationErrors.length > 100) this.validationErrors.shift();
      console.error('WebGPU validation:', message);
    });
    this.skyN = SKY_N;
    device.lost.then((info) => {
      if (this.device !== device) return;
      this.ready = false;
      if (!this.disposed && info.reason !== 'destroyed') { this.device = null; void this.start(); }
    });
    const ctx = this.canvas.getContext('webgpu');
    if (!ctx) {
      device.destroy();
      this.device = null;
      this.onError?.('WebGPU canvas initialization failed — this browser exposed WebGPU but did not provide a canvas context.');
      return;
    }
    this.ctx = ctx;
    try {
      this.fmt = navigator.gpu.getPreferredCanvasFormat();
      ctx.configure({ device, format: this.fmt, alphaMode: 'opaque' });
      this.createLayoutsAndPipelines(device, gen);
      this.createStaticResources(device);
      this.onProgress?.(0.2 + 0.7 * (this.pipelineDone / Math.max(1, this.pipelineTotal)));
      await (this.nebulaBakeChain = this.bakeNebulaAtlas(device, gen));
      this.resize();
    } catch (error) {
      device.destroy();
      this.device = null;
      this.onError?.(`WebGPU renderer initialization failed.\n\n${errorDetail(error)}`);
      return;
    }
    this.skyDirty = this.geoDirty = this.shadeDirty = this.presentDirty = true;
    // Pipeline compilation is already excluded at frame entry. Keep only a
    // short first-fill grace period; direct interaction may bypass it.
    const readyAt = performance.now();
    this.warmupUntil = readyAt + 650;
    this.resetQualityEvidence(readyAt);
    this.ready = true;
    this.onReady?.();
    const loop = (t: number) => {
      if (this.disposed || this.startGen !== gen) return;
      this.raf = requestAnimationFrame(loop);
      this.frame(t);
    };
    this.raf = requestAnimationFrame(loop);
  }

  dispose() {
    this.validationFrameReject?.(new Error('Renderer disposed.'));
    this.validationFrameListener = null; this.validationFrameReject = null;
    this.disposed = true;
    this.startGen++;
    cancelAnimationFrame(this.raf);
    this.camera.detach();
    this.gpuProfiler?.dispose();
    this.repairQueue?.dispose();
    this.temporalMaterial?.dispose();
    this.stableStarField?.dispose();
    this.stableStarField = null;
    this.starCatalog?.dispose();
    this.starCatalog = null;
    this.debrisDepthLayers?.dispose();
    try { this.device?.destroy(); } catch { /* ignore */ }
  }

  /** True while a still or clip capture owns the render loop. */
  get capturing(): boolean {
    return this.captureActive;
  }

  /** The size a capture at scale 1 renders: the canvas as it is laid out on
      the page, in device pixels, so a capture has the framing on screen.
      (The live canvas stops at 2 device pixels per CSS pixel; a capture
      renders up to 3.) Captures used to take the size of the device screen,
      which gave a square window a wide picture of a different framing and
      squeezed the canvas on the page while it rendered. */
  captureBaseSize(): { w: number; h: number } {
    const dpr = Math.min(devicePixelRatio || 1, 3);
    return {
      w: Math.max(2, Math.round(this.canvas.clientWidth * dpr)),
      h: Math.max(2, Math.round(this.canvas.clientHeight * dpr)),
    };
  }

  /** Clamp a requested capture resolution to what this device can render:
      per-axis texture limit and a total-pixel budget that keeps the HDR
      target set (~40 bytes/pixel across the graph) within reason. */
  planCaptureTarget(
    w: number, h: number, evenDims = false,
  ): { w: number; h: number } {
    const maxDim = this.device?.limits.maxTextureDimension2D ?? 8192;
    const maxPixels = 33_554_432;
    const fit = Math.min(1, maxDim / w, maxDim / h, Math.sqrt(maxPixels / (w * h)));
    let cw = Math.max(2, Math.round(w * fit));
    let ch = Math.max(2, Math.round(h * fit));
    if (evenDims) { cw &= ~1; ch &= ~1; }
    return { w: cw, h: ch };
  }

  /** Render the current view at native resolution with the full 64-sample
      idle supersampler and return a PNG. The camera and simulation clock
      hold still for the duration; live state is restored afterward. */
  async captureStill(
    opts: { samples?: number; targetW?: number; targetH?: number },
    onProgress?: (done: number, total: number) => void,
    signal?: AbortSignal,
  ): Promise<Blob> {
    const samples = Math.min(ACCUM_MAX, Math.max(2, Math.round(opts.samples ?? ACCUM_MAX)));
    this.captureBegin(false, opts.targetW ?? 0, opts.targetH ?? 0);
    try {
      await this.waitCapture(() => {
        onProgress?.(Math.min(this.accumN, samples), samples);
        return this.accumN >= samples;
      }, signal);
      return await this.snapshotPng(signal);
    } finally {
      this.captureEnd();
    }
  }

  /** Render a clip from the current state at native resolution. The
      simulation clock — and auto-orbit, when enabled — advances exactly
      1/fps per frame; each frame accumulates `samples` jittered sub-frames
      before being encoded. Returns an MP4 with H.264 or HEVC, or a WebM
      where the device cannot encode either at this size. */
  async captureVideo(
    opts: {
      seconds?: number; fps?: number; samples?: number;
      targetW?: number; targetH?: number;
    },
    onProgress?: (done: number, total: number, phase: 'render' | 'encode') => void,
    signal?: AbortSignal,
  ): Promise<{ blob: Blob; extension: string }> {
    const fps = Math.min(60, Math.max(10, Math.round(opts.fps ?? 30)));
    const seconds = Math.min(30, Math.max(1, opts.seconds ?? 5));
    const samples = Math.min(ACCUM_MAX, Math.max(2, Math.round(opts.samples ?? 8)));
    const frameCount = Math.round(seconds * fps);
    if (typeof VideoEncoder === 'undefined') {
      throw new Error(
        'Recording needs WebCodecs video encoding, which this browser does not expose.');
    }
    // The encoder stack loads lazily: nothing on the startup path pays for it.
    const {
      Output, Mp4OutputFormat, WebMOutputFormat, BufferTarget, CanvasSource,
      getFirstEncodableVideoCodec,
    } = await import('mediabunny');
    // Clips crop the staging canvas to even dimensions: 4:2:0 H.264/HEVC
    // cannot encode odd sizes (an iPhone canvas is often odd-width), and
    // Safari has no VP9/AV1 encoder to fall back to.
    this.captureBegin(true, opts.targetW ?? 0, opts.targetH ?? 0);
    let output: InstanceType<typeof Output> | null = null;
    try {
      const staging = this.captureBlitCanvas;
      if (!staging) throw new Error('Capture staging canvas was released.');
      const width = staging.width, height = staging.height;
      // The extension has to say what is inside. A .mp4 is expected to hold
      // H.264 or HEVC: QuickTime, Finder and most editors open nothing else
      // in it, and above the size those two encode (4096x2304 for H.264
      // here) the first codec MP4 can carry is VP9, which gave an .mp4 that
      // would not play. Such a clip is written as WebM instead; MP4 with
      // another codec is the last resort.
      const mp4 = new Mp4OutputFormat();
      let format: InstanceType<typeof Mp4OutputFormat>
        | InstanceType<typeof WebMOutputFormat> = mp4;
      let extension = 'mp4';
      let codec = await getFirstEncodableVideoCodec(
        mp4.getSupportedVideoCodecs().filter((c) => c === 'avc' || c === 'hevc'),
        { width, height });
      if (!codec) {
        const webm = new WebMOutputFormat();
        codec = await getFirstEncodableVideoCodec(
          webm.getSupportedVideoCodecs(), { width, height });
        if (codec) {
          format = webm;
          extension = 'webm';
        } else {
          codec = await getFirstEncodableVideoCodec(
            mp4.getSupportedVideoCodecs(), { width, height });
        }
      }
      if (!codec) {
        throw new Error(
          `No supported video codec at ${width}x${height} on this device.`);
      }
      const target = new BufferTarget();
      output = new Output({ format, target });
      // A plain numeric bitrate, deliberately: passing a mediabunny Quality
      // makes it try a bitrateMode:'quantizer' encoder config first, and
      // Safari's WebIDL throws a bare TypeError on the enum value it does
      // not know (found by probing a real Safari 26). ~0.12 bits/px/frame.
      const bitrate = Math.min(40_000_000,
        Math.max(4_000_000, Math.round(0.12 * width * height * fps)));
      const source = new CanvasSource(staging, { codec, bitrate });
      output.addVideoTrack(source, { frameRate: fps });
      await output.start();
      for (let i = 0; i < frameCount; i++) {
        if (i > 0) this.captureStepDt = 1 / fps;
        // The step is consumed by exactly one frame (which resets the
        // accumulator), so waiting for its consumption AND a full sample
        // count can never read the previous frame's converged state.
        await this.waitCapture(
          () => this.captureStepDt === null && this.accumN >= samples,
          signal,
        );
        await this.requestPresentedBlit(signal);
        onProgress?.(i + 1, frameCount, 'render');
        await source.add(i / fps, 1 / fps);
      }
      onProgress?.(frameCount, frameCount, 'encode');
      await output.finalize();
      const buffer = target.buffer;
      if (!buffer) throw new Error('The encoder produced no output.');
      return {
        blob: new Blob([buffer], {
          type: extension === 'mp4' ? 'video/mp4' : 'video/webm',
        }),
        extension,
      };
    } catch (error) {
      try { await output?.cancel(); } catch { /* already finalized/failed */ }
      throw error;
    } finally {
      this.captureEnd();
    }
  }

  private captureBegin(evenDims = false, targetW = 0, targetH = 0): void {
    if (this.captureActive) throw new Error('A capture is already in progress.');
    if (!this.ready || !this.device) throw new Error('The renderer is not ready to capture.');
    this.captureActive = true;
    this.captureStepDt = null;
    if (targetW > 0 && targetH > 0) {
      const t = this.planCaptureTarget(targetW, targetH, evenDims);
      this.captureTargetW = t.w;
      this.captureTargetH = t.h;
    } else {
      this.captureTargetW = 0;
      this.captureTargetH = 0;
    }
    this.capturePriorScale = this.resScale;
    this.resScale = 1;
    // Retarget the swapchain first so the sim targets and the staging canvas
    // both derive from the capture resolution.
    this.resizeCanvas();
    this.resizeSim();
    const flat = document.createElement('canvas');
    flat.width = Math.max(2, evenDims ? this.canvas.width & ~1 : this.canvas.width);
    flat.height = Math.max(2, evenDims ? this.canvas.height & ~1 : this.canvas.height);
    if (!flat.getContext('2d')) throw new Error('2D staging canvas unavailable for capture.');
    this.captureBlitCanvas = flat;
    this.histValid = false;
    this.accumN = 0;
    this.jitterSeq = 0;
    this.geoDirty = this.shadeDirty = this.presentDirty = true;
  }

  private captureEnd(): void {
    if (!this.captureActive) return;
    this.captureActive = false;
    this.captureStepDt = null;
    this.captureTick = null;
    this.captureBlitReject?.(new Error('Capture ended before the frame was read.'));
    this.captureBlitResolve = null;
    this.captureBlitReject = null;
    this.captureBlitCanvas = null;
    this.resScale = this.capturePriorScale;
    this.captureTargetW = 0;
    this.captureTargetH = 0;
    if (!this.disposed && this.ready && this.device) {
      // Always run the full resize: an explicit capture target retargeted
      // the swapchain, so the canvas attributes must return to client size.
      this.resize();
      this.resetQualityEvidence();
    }
    this.histValid = false;
    this.accumN = 0;
    this.geoDirty = this.shadeDirty = this.presentDirty = true;
  }

  /** Resolve on the frame after `cond` holds; the condition runs once per
      rAF against the state the previous frame presented. */
  private waitCapture(cond: () => boolean, signal?: AbortSignal): Promise<void> {
    return new Promise((resolve, reject) => {
      const gen = this.startGen;
      const check = () => {
        if (signal?.aborted) {
          this.captureTick = null;
          reject(new DOMException('Capture canceled.', 'AbortError'));
          return;
        }
        if (this.disposed || this.startGen !== gen) {
          this.captureTick = null;
          reject(new Error('The renderer restarted during capture.'));
          return;
        }
        if (cond()) {
          this.captureTick = null;
          resolve();
        }
      };
      this.captureTick = check;
      check();
    });
  }

  /** Ask the next frame to blit its presented image into the staging
      canvas. presentDirty forces one more submission even when the
      accumulator has gone quiescent. */
  private requestPresentedBlit(signal?: AbortSignal): Promise<void> {
    return new Promise<void>((resolve, reject) => {
      if (signal?.aborted) {
        reject(new DOMException('Capture canceled.', 'AbortError'));
        return;
      }
      this.presentDirty = true;
      this.captureBlitResolve = resolve;
      this.captureBlitReject = reject;
    });
  }

  private async snapshotPng(signal?: AbortSignal): Promise<Blob> {
    await this.requestPresentedBlit(signal);
    const flat = this.captureBlitCanvas;
    if (!flat) throw new Error('Capture staging canvas was released.');
    return await new Promise<Blob>((resolve, reject) => flat.toBlob(
      (b) => (b ? resolve(b) : reject(new Error('PNG encoding failed.'))),
      'image/png',
    ));
  }

  /** Validation: the renderer state the regression tools record with every capture. */
  validationReport() {
    return {
      source: import.meta.env.VITE_SOURCE_REVISION,
      ready: this.firstFramePresented && !this.disposed,
      validationMode: this.validationMode,
      width: this.simW,
      height: this.simH,
      dpr: devicePixelRatio,
      camera: this.camera.getState(),
      time: this.tDisk,
      frame: this.frames,
      frameStamp: this.frameStamp,
      accumulation: this.accumN,
      pending: this.pendingPipelines.size > 0,
      activePipeline: this.activeMarchKey,
      capabilities: this.device ? Array.from(this.device.features) : [],
      stableStars: this.stableStarField?.report(),
      starCatalog: this.starCatalog?.report(),
      approximateValidation: this.validationAllowApproximate,
      gpu: this.gpuProfiler?.report(),
      errors: [...this.validationErrors],
    };
  }

  /** Validation: the next `count` presented frames (2 to 48) as PNG data URLs. */
  validationBurstFrames(
    count = 24,
  ): Promise<{ frame: number; time: number; pose: CameraState; png: string }[]> {
    if (this.validationFrameListener || this.captureActive) {
      return Promise.reject(new Error('Capture already active.'));
    }
    const total = Math.max(2, Math.min(48, Math.round(count)));
    return new Promise((resolve, reject) => {
      const frames: {
        frame: number; time: number; pose: CameraState; canvas: HTMLCanvasElement;
      }[] = [];
      this.validationFrameReject = reject;
      this.validationFrameListener = () => {
        const canvas = document.createElement('canvas');
        canvas.width = this.canvas.width;
        canvas.height = this.canvas.height;
        canvas.getContext('2d')!.drawImage(this.canvas, 0, 0);
        frames.push({ frame: this.frames, time: this.tDisk, pose: this.camera.getState(), canvas });
        if (frames.length === total) {
          this.validationFrameListener = null;
          this.validationFrameReject = null;
          resolve(frames.map((entry) => ({
            frame: entry.frame,
            time: entry.time,
            pose: entry.pose,
            png: entry.canvas.toDataURL('image/png'),
          })));
        }
      };
      this.presentDirty = true;
    });
  }

  /** Validation: one frame per pose, `delta` seconds of disk time apart,
      returned as PNGs. */
  validationSequence(poses: CameraState[], delta = 1 / 60) {
    if (poses.length < 2 || poses.length > 48) throw new Error('Sequence length must be 2..48');
    this.validationMode = 'parked';
    this.validationDelta = delta;
    this.validationPoseSequence = poses.map((pose) => ({ ...pose }));
    return this.validationBurstFrames(poses.length).finally(() => {
      this.validationDelta = 0;
      this.validationPoseSequence = null;
      this.validationMode = 'off';
    });
  }

  /** Validation: render one frame per pose without reading any back (for
      timing), then resolve with the report. */
  validationBenchmark(poses: CameraState[], delta = 1 / 60) {
    if (poses.length < 2 || poses.length > 240 || this.validationFrameListener || this.captureActive) {
      throw new Error('Invalid or overlapping benchmark');
    }
    this.validationMode = 'parked';
    this.validationDelta = delta;
    this.validationPoseSequence = poses.map((pose) => ({ ...pose }));
    let remaining = poses.length;
    return new Promise<ReturnType<BlackHoleRenderer['validationReport']>>((resolve, reject) => {
      this.validationFrameReject = reject;
      this.validationFrameListener = () => {
        if (--remaining > 0) return;
        this.validationFrameListener = null;
        this.validationFrameReject = null;
        this.validationDelta = 0;
        this.validationPoseSequence = null;
        this.validationMode = 'off';
        resolve(this.validationReport());
      };
      this.presentDirty = true;
    });
  }

  /** Validation: read the escape-direction field back (the composite's, or
      the march's raw one) and count valid, fresh, never-traced and gated
      pixels and the pixels per sky region. */
  async validationRays(includeWords = false, raw = false) {
    const device = this.device, texture = raw ? this.simTargets?.gRay : this.simTargets?.gRayFinal;
    if (!device || !texture) throw new Error('Renderer not ready.');
    const stamp = this.frameStamp;
    const pitch = Math.ceil(texture.width * 8 / 256) * 256;
    const buffer = device.createBuffer({
      size: pitch * texture.height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture },
      { buffer, bytesPerRow: pitch, rowsPerImage: texture.height },
      [texture.width, texture.height],
    );
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(buffer.getMappedRange());
    let valid = 0, never = 0, gated = 0, fresh = 0;
    const regions = new Array<number>(8).fill(0);
    for (let y = 0; y < texture.height; y++) {
      for (let x = 0; x < texture.width; x++) {
        const word = words[y * (pitch / 4) + x * 2 + 1]!;
        if (word & 4) valid++;
        if ((word >>> 16) === stamp) fresh++;
        if (!(word >>> 16)) never++;
        if ((word >>> 3) & 31) gated++;
        regions[(word >>> 8) & 7]++;
      }
    }
    const copy = includeWords ? words.slice() : undefined;
    buffer.unmap();
    buffer.destroy();
    return {
      width: texture.width,
      height: texture.height,
      valid,
      never,
      gated,
      fresh,
      regions,
      words: copy,
      rowStride: pitch / 4,
    };
  }

  /** Validation: read the scattering points back and count non-finite,
      never-written, material and ambiguous ones. With a rectangle (in
      internal pixels) it also describes the points inside it: how many of
      each anchor class, how far the geometry anchors are from unit length
      (they are directions), and how rough the field is (the mean step
      between horizontal neighbours of one class, in units of the point's
      own length). A history that has come apart shows as roughness. */
  async validationPoints(rect?: [number, number, number, number]) {
    const device = this.device, texture = this.simTargets?.materialPoint;
    if (!device || !texture) throw new Error('Renderer not ready');
    const pitch = Math.ceil(texture.width * 16 / 256) * 256;
    const buffer = device.createBuffer({
      size: pitch * texture.height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer(
      { texture },
      { buffer, bytesPerRow: pitch, rowsPerImage: texture.height },
      [texture.width, texture.height],
    );
    device.queue.submit([enc.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(buffer.getMappedRange());
    let nonfinite = 0, never = 0, material = 0, ambiguous = 0, maxRadius = 0;
    // The first few non-finite points: x, y and anchor class.
    const nonfiniteAt: number[][] = [];
    for (let y = 0; y < texture.height; y++) {
      for (let x = 0; x < texture.width; x++) {
        // .w: anchor class + 1 (0 = never written), plus the sky LOD fraction.
        const index = y * pitch / 4 + x * 4, kind = data[index + 3];
        if (!Number.isFinite(data[index] + data[index + 1] + data[index + 2] + kind)) {
          nonfinite++;
          if (nonfiniteAt.length < 8) nonfiniteAt.push([x, y, Math.floor(kind) - 1]);
        }
        if (kind === 0) never++;
        if ((Math.floor(kind) - 1) & 16) material++;
        if ((Math.floor(kind) - 1) & 64) ambiguous++;
        maxRadius = Math.max(maxRadius, Math.hypot(data[index], data[index + 1], data[index + 2]));
      }
    }
    let region: {
      classes: Record<string, number>; unitError: number; roughness: Record<string, number>;
    } | undefined;
    if (rect) {
      const x0 = Math.max(0, Math.floor(rect[0])), y0 = Math.max(0, Math.floor(rect[1]));
      const x1 = Math.min(texture.width - 1, Math.ceil(rect[2]));
      const y1 = Math.min(texture.height, Math.ceil(rect[3]));
      const classes: Record<string, number> = {};
      const step: Record<string, number> = {}, pairs: Record<string, number> = {};
      let unit = 0, directions = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const index = y * pitch / 4 + x * 4;
          const kind = Math.floor(data[index + 3]!) - 1;
          const length = Math.hypot(data[index]!, data[index + 1]!, data[index + 2]!);
          classes[kind] = (classes[kind] ?? 0) + 1;
          if (kind >= 0 && (kind & 32)) { unit += Math.abs(length - 1); directions++; }
          if (kind < 0 || Math.floor(data[index + 7]!) - 1 !== kind) continue;
          const d = Math.hypot(data[index + 4]! - data[index]!, data[index + 5]! - data[index + 1]!,
            data[index + 6]! - data[index + 2]!);
          step[kind] = (step[kind] ?? 0) + d / Math.max(length, 1e-6);
          pairs[kind] = (pairs[kind] ?? 0) + 1;
        }
      }
      const roughness: Record<string, number> = {};
      for (const kind of Object.keys(step)) roughness[kind] = step[kind]! / pairs[kind]!;
      region = { classes, unitError: directions ? unit / directions : 0, roughness };
    }
    buffer.unmap();
    buffer.destroy();
    return {
      width: texture.width,
      height: texture.height,
      nonfinite,
      never,
      material,
      ambiguous,
      maxRadius,
      // Present only when there is something to say, so that a recording
      // of a healthy frame keeps the shape the references have.
      ...(nonfiniteAt.length ? { nonfiniteAt } : {}),
      ...(region ? { region } : {}),
    };
  }

  /** Validation: overwrite last frame's scattering point at one internal
      pixel with NaN, keeping its anchor class, as a degenerate ray would
      leave it. The test for the reprojection's guard: without one, the
      pixels that read this point become NaN themselves and take their medium
      from a meaningless place, frame after frame. Returns the class. */
  async validationPoisonPoint(x: number, y: number) {
    const device = this.device, texture = this.simTargets?.materialPointPrev;
    if (!device || !texture) throw new Error('Renderer not ready');
    const buffer = device.createBuffer({
      size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer(
      { texture, origin: [x, y] }, { buffer, bytesPerRow: 256, rowsPerImage: 1 }, [1, 1]);
    device.queue.submit([enc.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const kind = new Float32Array(buffer.getMappedRange())[3]!;
    buffer.unmap();
    buffer.destroy();
    device.queue.writeTexture(
      { texture, origin: [x, y] }, new Float32Array([NaN, NaN, NaN, kind]), {}, [1, 1]);
    return Math.floor(kind) - 1;
  }

  /** Validation: the health of the values the temporal path keeps from frame
      to frame. Reads back last frame's medium (what the next reprojection
      samples) and the resolved image, and counts texels that are not finite
      or implausibly bright, with the box they occupy. One bad texel in the
      medium history is carried and spread by every later frame. */
  async validationMedium(bright = 64) {
    const device = this.device, targets = this.simTargets;
    if (!device || !targets) throw new Error('Renderer not ready');
    const half = (h: number) => {
      const exponent = (h >> 10) & 31, mantissa = h & 1023, sign = h & 0x8000 ? -1 : 1;
      if (exponent === 0) return sign * mantissa * 2 ** -24;
      if (exponent === 31) return mantissa ? NaN : sign * Infinity;
      return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
    };
    const read = async (texture: GPUTexture) => {
      const pitch = Math.ceil(texture.width * 8 / 256) * 256;
      const buffer = device.createBuffer({
        size: pitch * texture.height,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const enc = device.createCommandEncoder();
      enc.copyTextureToBuffer(
        { texture },
        { buffer, bytesPerRow: pitch, rowsPerImage: texture.height },
        [texture.width, texture.height],
      );
      device.queue.submit([enc.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const data = new Uint16Array(buffer.getMappedRange());
      let nonfinite = 0, tooBright = 0, peak = 0;
      const box = [texture.width, texture.height, -1, -1];
      for (let y = 0; y < texture.height; y++) {
        for (let x = 0; x < texture.width; x++) {
          const index = y * pitch / 2 + x * 4;
          const r = half(data[index]!), g = half(data[index + 1]!), b = half(data[index + 2]!);
          const a = half(data[index + 3]!);
          const finite = Number.isFinite(r + g + b + a);
          const top = Math.max(Math.abs(r), Math.abs(g), Math.abs(b));
          if (finite) peak = Math.max(peak, top);
          if (finite && top <= bright) continue;
          if (finite) tooBright++; else nonfinite++;
          box[0] = Math.min(box[0]!, x); box[1] = Math.min(box[1]!, y);
          box[2] = Math.max(box[2]!, x); box[3] = Math.max(box[3]!, y);
        }
      }
      buffer.unmap();
      buffer.destroy();
      return { nonfinite, tooBright, peak, box: box[2]! < 0 ? null : box };
    };
    return {
      width: this.simW,
      height: this.simH,
      frame: this.frames,
      medium: await read(targets.materialFrontPrev),
      image: await read(targets.accum[this.readIdx]!),
    };
  }

  validationDebris(visible: boolean) {
    this.validationHideDebris = !visible;
    this.shadeDirty = true;
  }
  /** Fixed rock record order: every member keeps its own slot and the draws
      cover the whole budget, so rasterization order is reproducible. */
  validationRockOrder(ordered: boolean) {
    this.validationOrderedRocks = ordered;
    this.shadeDirty = true;
  }

  validationApproximate(allow: boolean) {
    this.validationAllowApproximate = allow;
    this.geoDirty = this.shadeDirty = this.presentDirty = true;
    this.histValid = false;
    this.gpuProfiler?.reset();
  }

  /** Validation: the rock draw arguments as the GPU last wrote them. */
  async validationRockCounts() {
    const device = this.device;
    if (!device || !this.debrisArgsLarge) throw new Error('Renderer not ready');
    const buffer = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.debrisArgsLarge, 0, buffer, 0, 64);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const words = Array.from(new Uint32Array(buffer.getMappedRange()));
    buffer.unmap();
    buffer.destroy();
    return {
      largeVertices: words[0],
      microVertices: words[4],
      large: words[1],
      micro: words[5],
      population: this.rockPopulation(),
      capacity: this.debrisPopulationCapacity,
      bytes: (this.microRecordsBuf?.size ?? 0) + (this.largeRecordsBuf?.size ?? 0),
      indirectBuffers: this.debrisArgsLarge === this.debrisArgsMicro ? 1 : 2,
    };
  }

  /** Validation: read the whole medium and the three rock layers back and
      count the pixels that break the layer invariants: front to back, the
      medium prefixes only grow toward the whole medium, and covered layers
      do not get nearer. */
  async validationBuckets() {
    const device = this.device, targets = this.simTargets;
    if (!device || !targets) throw new Error('Renderer not ready');
    const textures = [
      targets.inlineFront, targets.bucketPrefix, targets.bucketColor, targets.bucketDistance,
    ];
    const pitch = Math.ceil(targets.inlineFront.width * 8 / 256) * 256;
    const height = targets.inlineFront.height, width = targets.inlineFront.width;
    const buffers = textures.map((texture) => device.createBuffer({
      size: pitch * height * texture.depthOrArrayLayers,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    }));
    const enc = device.createCommandEncoder();
    textures.forEach((texture, i) => enc.copyTextureToBuffer(
      { texture },
      { buffer: buffers[i], bytesPerRow: pitch, rowsPerImage: height },
      [width, height, texture.depthOrArrayLayers],
    ));
    device.queue.submit([enc.finish()]);
    await Promise.all(buffers.map((buffer) => buffer.mapAsync(GPUMapMode.READ)));
    const values = buffers.map((buffer) => new Uint16Array(buffer.getMappedRange()));
    // IEEE half to number.
    const half = (bits: number) => {
      const sign = bits & 32768 ? -1 : 1, exponent = (bits >> 10) & 31, mantissa = bits & 1023;
      return sign * (exponent === 31
        ? (mantissa ? NaN : Infinity)
        : exponent === 0 ? mantissa * 2 ** -24 : (1 + mantissa / 1024) * 2 ** (exponent - 15));
    };
    const get = (i: number, x: number, y: number, z = 0) => {
      const offset = (z * height + y) * pitch / 2 + x * 4;
      return [0, 1, 2, 3].map((channel) => half(values[i][offset + channel]));
    };
    let nonfinite = 0, transmissionOrder = 0, radianceOrder = 0, depthOrder = 0;
    const covered = [0, 0, 0];
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const total = get(0, x, y);
        let previous = [0, 0, 0, 1], lastDepth = 0;
        if (!total.every(Number.isFinite)) nonfinite++;
        for (let z = 0; z < 3; z++) {
          const prefix = get(1, x, y, z), color = get(2, x, y, z), dist = get(3, x, y, z);
          if (![...prefix, ...color, ...dist].every(Number.isFinite)) nonfinite++;
          if (prefix[3] > previous[3] + .002 || prefix[3] < Math.abs(total[3]) - .002
            || prefix[3] < 0 || prefix[3] > 1.002) transmissionOrder++;
          if (prefix.slice(0, 3).some((value, k) => value < previous[k] - .002
            || value > total[k] + Math.max(.002, Math.abs(total[k]) * .002))) radianceOrder++;
          if (color[3] > .002 && dist[1] > .002) {
            covered[z]++;
            const depth = dist[0] / dist[1];
            if (depth < lastDepth - .1) depthOrder++;
            lastDepth = depth;
          }
          previous = prefix;
        }
      }
    }
    buffers.forEach((buffer) => {
      buffer.unmap();
      buffer.destroy();
    });
    return {
      active: true,
      width,
      height,
      nonfinite,
      transmissionOrder,
      radianceOrder,
      depthOrder,
      covered,
    };
  }

  validationHistoryCounts() { return this.temporalMaterial?.counts(); }
  validationOrderedRepairs() { return this.repairQueue?.orderedAudit(); }

  validationResetTiming() { this.gpuProfiler?.reset(); }
  validationStarCatalog() { return this.starCatalog?.audit(); }

  /** Validation: the integrated-starlight photometry fixture (star-filter-validation.ts). */
  async validationStarFilter() {
    if (!this.device) throw new Error('Renderer not ready');
    return (await import('./star-filter-validation')).validateStarFilter(this.device);
  }

  /** Validation: hold the camera at `pose` and the disk at `time`, and render
      in `mode` from a cleared history. */
  validationPin(pose?: CameraState, time = 0, mode: 'off' | 'exact' | 'parked' | 'moving' = 'exact') {
    this.validationMode = mode;
    this.validationDelta = 0;
    this.validationPoseSequence = null;
    if (pose) this.camera.setState(pose);
    this.tDisk = time;
    const omega = deriveSceneUniformState(this.params).pivotOmega;
    this.debrisPhase = -Math.SQRT1_2 * Math.pow(this.params.diskOut / 25, 1.5) * omega * time
      % (2 * Math.PI);
    this.geoDirty = this.shadeDirty = this.presentDirty = true;
    this.histValid = false;
    this.accumN = 0;
    this.jitterSeq = 0;
    this.gpuProfiler?.reset();
  }

  async validationPng(): Promise<string> {
    if (this.captureActive || this.captureBlitResolve) throw new Error('A capture is already active.');
    const flat = document.createElement('canvas');
    flat.width = this.canvas.width;
    flat.height = this.canvas.height;
    this.captureBlitCanvas = flat;
    try {
      await this.requestPresentedBlit();
      return flat.toDataURL('image/png');
    } finally {
      this.captureBlitCanvas = null;
    }
  }

  setParams(p: SimParams) {
    const a = this.prev;
    let resetHistory = false;
    const transportChanged = p.diskFlare !== a.diskFlare || p.smokeOpacity !== a.smokeOpacity
      || p.smokeThickness !== a.smokeThickness || p.rockPopulation !== a.rockPopulation;
    if (transportChanged || p.windowStarlight !== a.windowStarlight
      || p.starFilterWidth !== a.starFilterWidth) {
      // The medium and rock knobs change what the march integrates: retrace
      // and cut the history (a population change also resizes the rock
      // buffers on the next frame). Window starlight only changes the
      // composite.
      this.presentDirty = true;
      if (transportChanged) { this.geoDirty = this.shadeDirty = true; resetHistory = true; }
      this.gpuProfiler?.reset();
      this.resetQualityEvidence();
    }
    const bloomModeChanged = (p.bloom > 0.004) !== (a.bloom > 0.004);
    const discreteCostModelChanged = bloomModeChanged;
    const continuousCostEvidenceChanged = p.spin !== a.spin
      || p.diskOut !== a.diskOut || p.diskH !== a.diskH || p.fov !== a.fov;
    this.params = { ...p };
    if (p.nebCount !== a.nebCount) {
      // Re-roll and re-bake the atlas; the chained promise serializes
      // rapid slider detents and each roll is a brand-new random sky.
      const device = this.device;
      if (device && this.ready) {
        const gen = this.startGen;
        this.nebulaBakeChain = this.nebulaBakeChain
          .then(() => this.bakeNebulaAtlas(device, gen));
      }
    }
    if (p.galBright !== a.galBright || p.galTilt !== a.galTilt
      || p.nebDens !== a.nebDens || p.nebSize !== a.nebSize) {
      // continuous sliders: debounce the (expensive) cubemap rebake. History
      // resets when the bake actually fires (frame()'s debounce branch), NOT
      // here: an eager per-pointermove reset re-traced and presented raw
      // aliased frames every drag tick for an image that had not changed yet.
      this.skyPendingAt = performance.now();
    }
    if (p.starDens !== a.starDens) {
      // Stars are reconstructed in the native-resolution final composite.
      // Density changes are immediate and must not rebake the diffuse HDR sky.
      this.presentDirty = true;
    }
    if (p.spin !== a.spin || p.charge !== a.charge || p.extension !== a.extension
      || p.diskOut !== a.diskOut || p.diskH !== a.diskH || p.fov !== a.fov) {
      // geometry/spacetime: the history shows a different world — a hard
      // history cut is correct here
      this.geoDirty = true;
      resetHistory = true;
    }
    if (p.topoHorizon !== a.topoHorizon || p.topoErgo !== a.topoErgo || p.topoGrid !== a.topoGrid
      || p.topoEdge !== a.topoEdge || p.ringGlow !== a.ringGlow || p.ringWidth !== a.ringWidth
      || p.ctcTint !== a.ctcTint) {
      this.shadeDirty = true;
    }
    if (p.diskTemp !== a.diskTemp || p.diskBright !== a.diskBright || p.beaming !== a.beaming
      || p.redshift !== a.redshift || p.playing !== a.playing || p.diskSpeed !== a.diskSpeed
      || p.diskHaze !== a.diskHaze) {
      // appearance-only: keep the accumulated history and let the clamped
      // EMA converge to the new look in a few frames. Resetting here popped
      // a converged 64-sample still to a raw aliased frame on every slider
      // tick (regression vs the baseline behavior).
      this.shadeDirty = true;
    }
    if (p.taa !== a.taa) {
      // Turning temporal integration off must also turn off sub-pixel trace
      // jitter; otherwise the raw sample sequence shimmers more, not less.
      // Rebuild once at the centered sample and cut incompatible history in
      // both directions so the toggle is a trustworthy visual diagnostic.
      this.geoDirty = true;
      this.shadeDirty = true;
      this.presentDirty = true;
      this.histValid = false;
      this.accumN = 0;
      this.jitterSeq = 0;
    }
    if (p.bloom !== a.bloom || p.exposure !== a.exposure) {
      this.presentDirty = true;
    }
    if (p.fpsCap !== a.fpsCap) {
      // The preceding accepted interval was paced for another cap.
      this.nextT = undefined;
      this.resetQualityEvidence();
    }
    if (p.quality !== a.quality) {
      if (p.quality > 0) {
        this.resScale = Math.min(100, p.quality) / 100;
      } else {
        // Entering Auto starts from what the user was just seeing instead of
        // snapping back to a stale scale from an earlier Auto session.
        if (a.quality > 0) this.autoScale = this.resScale;
        this.resScale = this.autoScale;
      }
      this.resetQualityEvidence();
      this.resizeSim();
    }
    if (discreteCostModelChanged || continuousCostEvidenceChanged) {
      // Any cost-changing parameter (discrete mode flips and pointer-drag
      // sliders alike) invalidates the pending completion evidence: the
      // controller must re-measure the new regime before acting on it.
      this.resetQualityEvidence();
    }
    if (resetHistory) { this.histValid = false; this.accumN = 0; }
    this.camera.fov = p.fov;
    this.prev = { ...p };
  }

  resize() {
    if (!this.device) return;
    if (this.captureActive) {
      // A clip's encoder is configured for fixed dimensions and a still must
      // snapshot the size it converged at. captureEnd() always runs a full
      // resize, so a mid-capture window change is simply deferred.
      return;
    }
    const canvasChanged = this.resizeCanvas();
    const simChanged = this.resizeSim();
    if (canvasChanged || simChanged) {
      this.resetQualityEvidence();
    }
  }

  /** Canvas-resolution state: swapchain size. */
  private resizeCanvas(): boolean {
    const d = this.device;
    if (!d) return false;
    if (this.captureActive && this.captureTargetW > 0) {
      const changed = this.canvas.width !== this.captureTargetW
        || this.canvas.height !== this.captureTargetH;
      if (changed) {
        this.canvas.width = this.captureTargetW;
        this.canvas.height = this.captureTargetH;
        this.presentDirty = true;
      }
      return changed;
    }
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const maxDim = d.limits.maxTextureDimension2D;
    const W = Math.min(maxDim, Math.max(2, Math.round(this.canvas.clientWidth * dpr)));
    const H = Math.min(maxDim, Math.max(2, Math.round(this.canvas.clientHeight * dpr)));
    // setting canvas dimensions clears the drawing buffer even when unchanged
    const changed = this.canvas.width !== W || this.canvas.height !== H;
    if (this.canvas.width !== W) this.canvas.width = W;
    if (this.canvas.height !== H) this.canvas.height = H;
    if (changed) this.presentDirty = true;
    return changed;
  }

  /** Internal-resolution targets — the only thing auto-quality steps touch.
      With `carryImage` the resolved image is resampled into the new targets:
      every other history is rebuilt by an exact frame, but the temporal
      resolve goes on blending. Without it, each step of the automatic scale
      showed one unblended frame, in which every moving rock and ring edge
      snapped sharp and then melted back over the following frames. */
  private resizeSim(carryImage = false): boolean {
    const d = this.device;
    if (!d) return false;
    const W = this.canvas.width, H = this.canvas.height;
    const w = Math.max(8, Math.round(W * this.resScale));
    const h = Math.max(8, Math.round(H * this.resScale));
    if (this.simTargets && this.simW === w && this.simH === h) return false;
    this.gpuProfiler?.reset();
    const carried = carryImage && this.histValid && this.pResample && this.simTargets
      ? this.simTargets.accum[this.readIdx]! : null;
    this.simW = w; this.simH = h;
    const [[bw0, bh0], [bw1, bh1], [bw2, bh2], [bw3, bh3]] = halationSizes(w, h);
    this.destroySimTargets(carried);
    // COPY_SRC stays on the render-graph targets: a canvas screenshot is not
    // an HDR or topology oracle, so any faithful readback (diagnostics, still
    // capture) must copy the pre-TAA targets directly. The flag costs nothing
    // until a copy is encoded.
    const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING
      | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    const mk = (sw: number, sh: number, format: GPUTextureFormat, layers = 1) =>
      d.createTexture({ size: [sw, sh, layers], format, usage });
    const mkRender = (sw: number, sh: number, format: GPUTextureFormat, layers = 1) =>
      d.createTexture({
        size: [sw, sh, layers],
        format,
        usage: usage | GPUTextureUsage.RENDER_ATTACHMENT,
      });
    const mkQueue = (capacity: number, size: number) => {
      const buffer = d.createBuffer({
        size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT
          | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      // Capacity is immutable across mid-command count resets.
      d.queue.writeBuffer(buffer, WORK_QUEUE_CAPACITY_OFFSET, new Uint32Array([capacity]));
      return buffer;
    };
    this.simTargets = {
      bucketPrefix: mk(w, h, 'rgba16float', 3),
      bucketInfo: mk(w, h, 'rg32uint', 3),
      bucketColor: mkRender(w, h, 'rgba16float', 3),
      bucketDistance: mkRender(w, h, 'rgba16float', 3),
      bucketSpanPrev: mk(w, h, 'rg32uint'),
      bucketPrefixWarp: mk(w, h, 'rgba16float', 3),
      gRay: mk(w, h, 'rg32uint'),
      gRayPrev: d.createTexture({
        size: [w, h],
        format: 'rg32uint',
        usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
      }),
      gRayFinal: d.createTexture({
        size: [w, h],
        format: 'rg32uint',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING
          | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
      }),
      workQueue: mkQueue(1, workQueueBytes(1)),
      // The current HDR image, written by the bucket compose from the
      // march's medium layers and the three rock depth buckets.
      cur: mkRender(w, h, 'rgba16float'),
      // The march's medium (radiance and negated transmittance), which the
      // temporal reprojection warps. Full resolution: the half-resolution
      // attempt destroyed the ring silhouette and smoke texture and was
      // rejected outright.
      inlineFront: mk(w, h, 'rgba16float'),
      materialPoint: mk(w, h, 'rgba32float'),
      materialPointPrev: mk(w, h, 'rgba32float'),
      materialFrontPrev: mk(w, h, 'rgba16float'),
      materialPointWarp: mk(w, h, 'rgba32float'),
      materialFrontWarp: mk(w, h, 'rgba16float'),
      debrisDepth: d.createTexture({
        size: [w, h],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      }),
      accum: [0, 1].map(() => mk(w, h, 'rgba16float')),
      // Chroma-preserving highlight halation. L0 is quarter resolution;
      // lower levels use floor-halves, while each recursive up target matches
      // the higher-frequency level it combines with.
      bloomL0: mk(bw0, bh0, 'rgba16float'),
      bloomL1: mk(bw1, bh1, 'rgba16float'),
      bloomL2: mk(bw2, bh2, 'rgba16float'),
      bloomL3: mk(bw3, bh3, 'rgba16float'),
      bloomUp2: mk(bw2, bh2, 'rgba16float'),
      bloomUp1: mk(bw1, bh1, 'rgba16float'),
      bloomUp0: mk(bw0, bh0, 'rgba16float'),
    };
    this.curView = this.simTargets.cur.createView();
    this.debrisDepthView = this.simTargets.debrisDepth.createView();
    this.buildBindGroups(d);
    this.accumN = 0;
    this.histValid = false;
    this.accumCarried = false;
    if (carried) {
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pResample!);
      pass.setBindGroup(0, d.createBindGroup({ layout: this.filtBGL, entries: [
        { binding: 0, resource: carried.createView() }, { binding: 1, resource: this.samp },
        { binding: 2, resource: this.simTargets.accum[this.readIdx]!.createView() },
      ] }));
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
      pass.end();
      d.queue.submit([enc.finish()]);
      carried.destroy();
      this.accumCarried = true;
    }
    this.geoDirty = this.shadeDirty = this.presentDirty = true;
    this.bloomStale = true;
    return true;
  }

  /** `keep` is left alive for the caller to read and destroy. */
  private destroySimTargets(keep: GPUTexture | null = null): void {
    const t = this.simTargets;
    if (!t) return;
    try {
      [t.bucketColor, t.bucketDistance, t.bucketSpanPrev, t.bucketPrefixWarp,
        t.materialPoint, t.materialPointPrev, t.materialFrontPrev,
        t.materialPointWarp, t.materialFrontWarp,
        t.bucketPrefix, t.bucketInfo, t.gRay, t.gRayPrev, t.gRayFinal,
        t.cur, t.inlineFront,
        t.debrisDepth,
        ...t.accum,
        t.bloomL0, t.bloomL1, t.bloomL2, t.bloomL3,
        t.bloomUp2, t.bloomUp1, t.bloomUp0].forEach((x) => { if (x !== keep) x.destroy(); });
      t.workQueue.destroy();
    } catch { /* a lost device already owns no usable storage */ }
    this.simTargets = null;
  }

  /** The lens map is fixed on screen while only the orbit angle changes:
      the spacetime is axisymmetric, so parked frames and orbits at constant
      height and distance leave every pixel's geodesic where it was. Fast
      orbit drags are excluded: there the material sweeps through the lens
      map too quickly for reprojection alone. */
  private lensMapFixed(camera: CameraState) {
    const previous = this.historyCamera;
    return this.histValid && previous !== null
      && previous.pitch === camera.pitch && previous.dist === camera.dist
      && previous.lookYaw === camera.lookYaw && previous.lookPitch === camera.lookPitch
      && Math.abs(camera.yaw - previous.yaw) <= LENS_FIXED_MAX_YAW_STEP;
  }

  /** How the camera moved since the last rendered frame, for the render-scale
      governor: 'idle' (parked or a slow orbit, the idle-refresh regime),
      'slow' (an orbit that still keeps the lens map fixed) or 'free'
      (anything that moves the lens map on screen). */
  private cameraStepKind(camera: CameraState): 'idle' | 'slow' | 'free' {
    const previous = this.historyCamera;
    if (!previous) return 'idle';
    if (previous.pitch !== camera.pitch || previous.dist !== camera.dist
      || previous.lookYaw !== camera.lookYaw || previous.lookPitch !== camera.lookPitch) {
      return 'free';
    }
    const step = Math.abs(camera.yaw - previous.yaw);
    if (step <= IDLE_REFRESH_MAX_YAW_STEP) return 'idle';
    return step <= LENS_FIXED_MAX_YAW_STEP ? 'slow' : 'free';
  }

  /** Per-pixel refresh needs temporal history; exact frames (TAA off,
      captures) march with the base variant. */
  private pixelInterleaveEnabled() {
    return (this.params.taa || this.validationAllowApproximate) && !this.captureActive;
  }
  /** The temporal march variant (TAA: per-pixel refresh, repairs), compiled
      on first use. Until it is ready, frames march exact with the base
      variant; when it becomes ready while wanted, the history restarts. */
  private temporalMarch(): GPUComputePipeline | null {
    const key = 'temporal';
    const ready = this.lazyPipelines.get(key);
    if (ready) return ready;
    const device = this.device;
    if (device && !this.pendingPipelines.has(key) && !this.failedPipelines.has(key)) {
      this.pendingPipelines.add(key);
      const gen = this.startGen;
      void device.createComputePipelineAsync({
        label: `${key} march`,
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.inlineBGL] }),
        compute: { module: device.createShaderModule({ code: INLINE_VOLUME_W }), entryPoint: 'main',
          constants: { MATERIAL_MARCH: 1, TEMPORAL_REFRESH: 1 } },
      }).then(pipeline => {
        if (gen !== this.startGen) return;
        this.lazyPipelines.set(key, pipeline); this.pendingPipelines.delete(key);
        if (this.pixelInterleaveEnabled()) {
          this.histValid = false; this.accumN = 0;
          this.geoDirty = this.shadeDirty = this.presentDirty = true;
          this.gpuProfiler?.reset();
        }
      }, error => {
        if (gen !== this.startGen) return;
        this.pendingPipelines.delete(key); this.failedPipelines.add(key);
        this.validationErrors.push(String(error));
        this.onError?.(`March shader could not compile: ${error}`);
      });
    }
    return null;
  }

  /** The stable star field's march (wgsl/stable-star-field.ts), compiled
      lazily: the reference build, or with `reuse` the reprojection, which
      also binds the star field's own group. Null until it is ready. */
  private stableStarPipeline(reuse: boolean): GPUComputePipeline | null {
    const key = 'stars' + (reuse ? '/reuse' : '/reference');
    const ready = this.lazyPipelines.get(key);
    if (ready) return ready;
    const d = this.device;
    if (d && !this.pendingPipelines.has(key) && !this.failedPipelines.has(key)) {
      this.pendingPipelines.add(key);
      const gen = this.startGen;
      const code = withStableStarField(INLINE_VOLUME_W, reuse);
      void d.createComputePipelineAsync({
        label: key,
        layout: d.createPipelineLayout({
          bindGroupLayouts: [this.inlineBGL, ...(reuse ? [this.stableStarField!.layout] : [])],
        }),
        compute: {
          module: d.createShaderModule({ code }),
          entryPoint: 'main',
          constants: { MATERIAL_MARCH: 0 },
        },
      }).then((pipeline) => {
        if (gen !== this.startGen) return;
        this.lazyPipelines.set(key, pipeline);
        this.pendingPipelines.delete(key);
        this.geoDirty = this.shadeDirty = true;
      }, (error) => {
        if (gen !== this.startGen) return;
        this.pendingPipelines.delete(key);
        this.failedPipelines.add(key);
        this.validationErrors.push(String(error));
        this.onError?.('Stable stars: ' + error);
      });
    }
    return null;
  }

  private rockPopulation() { return this.params.rockPopulation; }

  /** Reallocate the per-cluster and per-member rock buffers when the rock
      population changed, and rebind them. */
  private resizeRockBuffers() {
    const d = this.device;
    if (!d) return;
    const count = this.rockPopulation();
    if (count === this.debrisPopulationCapacity) return;
    this.debrisPopulationCapacity = count;
    this.clusterInfoBuf?.destroy();
    this.microRecordsBuf?.destroy();
    this.largeRecordsBuf?.destroy();
    const storage = (size: number) => d.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.clusterInfoBuf = storage(DEBRIS_CLUSTER_COUNT * count * 16);
    this.microRecordsBuf = storage(MICRO_MEMBER_BUDGET * count * 48);
    this.largeRecordsBuf = storage(LARGE_MEMBER_BUDGET_TOTAL * count * 48);
    if (this.simTargets) this.buildBindGroups(d);
  }

  private createLayoutsAndPipelines(d: GPUDevice, gen: number) {
    const V = GPUShaderStage;
    const mod = (code: string) => d.createShaderModule({ code });
    this.skyBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V.COMPUTE, storageTexture: {
        access: 'write-only', format: 'rgba16float', viewDimension: '2d-array',
      } },
      { binding: 2, visibility: V.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 3, visibility: V.COMPUTE, sampler: { type: 'filtering' } },
      { binding: 4, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
    ] });
    this.skyMipBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, texture: { sampleType: 'float', viewDimension: 'cube' } },
      { binding: 1, visibility: V.COMPUTE, sampler: { type: 'filtering' } },
      { binding: 2, visibility: V.COMPUTE, storageTexture: {
        access: 'write-only', format: 'rgba16float', viewDimension: '2d-array',
      } },
    ] });
    const geoStorage = (b: number, format: GPUTextureFormat,
      viewDimension: GPUTextureViewDimension = '2d'): GPUBindGroupLayoutEntry =>
      ({
        binding: b,
        visibility: V.COMPUTE,
        storageTexture: { access: 'write-only', format, viewDimension },
      });
    this.inlineBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V.COMPUTE, buffer: { type: 'read-only-storage' } },
      geoStorage(2, 'rgba16float', '2d-array'),
      geoStorage(3, 'rg32uint', '2d-array'),
      geoStorage(4, 'rg32uint'),
      { binding: 6, visibility: V.COMPUTE,
        texture: { sampleType: 'float', viewDimension: 'cube' } },
      { binding: 7, visibility: V.COMPUTE, sampler: { type: 'filtering' } },
      { binding: 8, visibility: V.COMPUTE,
        texture: { sampleType: 'float', viewDimension: '3d' } },
      { binding: 9, visibility: V.COMPUTE, sampler: { type: 'filtering' } },
      { binding: 11, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 14, visibility: V.COMPUTE,
        texture: { sampleType: 'float', viewDimension: '3d' } },
      { binding: 15, visibility: V.COMPUTE,
        texture: { sampleType: 'float', viewDimension: '3d' } },
      { binding: 16, visibility: V.COMPUTE,
        texture: { sampleType: 'float', viewDimension: '3d' } },
      geoStorage(17, 'rgba16float'),
      { binding: 19, visibility: V.COMPUTE, texture: { sampleType: 'uint' } },
      ...[20, 21, 22, 23].map(binding => ({
        binding,
        visibility: V.COMPUTE,
        texture: { sampleType: 'float' as const, viewDimension: '3d' as const },
      })),
      geoStorage(24, 'rgba32float'),
      { binding: 25, visibility: V.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
      { binding: 27, visibility: V.COMPUTE, texture: { sampleType: 'uint' } },
      ...[31, 32].map((binding) => ({
        binding,
        visibility: V.COMPUTE,
        texture: { sampleType: 'float' as const, viewDimension: '2d-array' as const },
      })),
      {
        binding: 33,
        visibility: V.COMPUTE,
        texture: { sampleType: 'uint', viewDimension: '2d-array' },
      },
    ] });
    this.rayAdvanceBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V.COMPUTE, texture: { sampleType: 'uint' } },
      { binding: 2, visibility: V.COMPUTE, texture: { sampleType: 'uint' } },
      geoStorage(3, 'rg32uint'),
    ] });
    const tex3 =(binding: number): GPUBindGroupLayoutEntry => ({
      binding, visibility: V.COMPUTE,
      texture: { sampleType: 'float', viewDimension: '3d' },
    });
    const store3 = (binding: number, format: GPUTextureFormat): GPUBindGroupLayoutEntry => ({
      binding, visibility: V.COMPUTE,
      storageTexture: { access: 'write-only', format, viewDimension: '3d' },
    });
    this.nebNoiseBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      store3(1, 'rgba16float'),
    ] });
    this.nebBlurBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      tex3(1),
      store3(2, 'rgba16float'),
    ] });
    this.nebDensityBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      tex3(1),
      store3(2, 'rgba16float'),
      { binding: 3, visibility: V.COMPUTE, buffer: { type: 'storage' } },
    ] });
    this.nebPercentileBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'storage' } },
      { binding: 1, visibility: V.COMPUTE, buffer: { type: 'storage' } },
    ] });
    this.nebLightBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      tex3(1),
      { binding: 2, visibility: V.COMPUTE, buffer: { type: 'read-only-storage' } },
      store3(3, 'r32float'),
    ] });
    this.nebIntegrateBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      tex3(1),
      { binding: 2, visibility: V.COMPUTE, sampler: { type: 'filtering' } },
      tex3(3),
      { binding: 4, visibility: V.COMPUTE,
        texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
      { binding: 5, visibility: V.COMPUTE,
        texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
      { binding: 6, visibility: V.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 7, visibility: V.COMPUTE,
        storageTexture: { access: 'write-only', format: 'rgba16float' } },
    ] });
    this.nebComposeBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V.COMPUTE,
        texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 2, visibility: V.COMPUTE, sampler: { type: 'filtering' } },
      { binding: 3, visibility: V.COMPUTE,
        storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
    ] });
    this.taaBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
      { binding: 2, visibility: V.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
      geoStorage(3, 'rgba16float'),
    ] });
    this.filtBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, texture: { sampleType: 'float' } },
      { binding: 1, visibility: V.COMPUTE, sampler: { type: 'filtering' } },
      geoStorage(2, 'rgba16float'),
    ] });
    this.halationUpBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, texture: { sampleType: 'float' } },
      { binding: 1, visibility: V.COMPUTE, texture: { sampleType: 'float' } },
      { binding: 2, visibility: V.COMPUTE, sampler: { type: 'filtering' } },
      geoStorage(3, 'rgba16float'),
    ] });
    this.debrisBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.VERTEX | V.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V.VERTEX,
        texture: { sampleType: 'float', viewDimension: '3d' } },
      { binding: 2, visibility: V.VERTEX, sampler: { type: 'filtering' } },
      { binding: 4, visibility: V.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 5, visibility: V.VERTEX, buffer: { type: 'read-only-storage' } },
      {
        binding: 6,
        visibility: V.FRAGMENT,
        texture: { sampleType: 'uint', viewDimension: '2d-array' },
      },
    ] });
    this.debrisCullBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V.COMPUTE,
        texture: { sampleType: 'float', viewDimension: '3d' } },
      { binding: 2, visibility: V.COMPUTE, sampler: { type: 'filtering' } },
      { binding: 3, visibility: V.COMPUTE, buffer: { type: 'storage' } },
    ] });
    this.debrisCullFinalizeBGL = d.createBindGroupLayout({ entries: [
      { binding: 1, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'storage' } },
      { binding: 2, visibility: V.COMPUTE, buffer: { type: 'storage' } },
      { binding: 3, visibility: V.COMPUTE, buffer: { type: 'storage' } },
    ] });
    this.debrisExpandBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: V.COMPUTE, buffer: { type: 'storage' } },
      { binding: 3, visibility: V.COMPUTE, buffer: { type: 'storage' } },
    ] });
    this.compBGL = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 1, visibility: V.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 2, visibility: V.FRAGMENT, texture: { sampleType: 'uint' } },
      { binding: 3, visibility: V.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 4, visibility: V.FRAGMENT, buffer: { type: 'uniform' } },
      {
        binding: 5,
        visibility: V.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: 'cube-array' },
      },
      { binding: 6, visibility: V.FRAGMENT, sampler: { type: 'filtering' } },
    ] });
    const lay = (bgl: GPUBindGroupLayout) => d.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const current = () => !this.disposed && this.startGen === gen && this.device === d;
    const compileDone = () => {
      this.pipelineDone++;
      if (!current()) return;
      // All cp() calls are scheduled synchronously before any resolution can
      // fire, so pipelineTotal is final by the first report and the fraction
      // can only grow.
      this.onProgress?.(
        0.2 + 0.7 * (this.pipelineDone / Math.max(1, this.pipelineTotal)));
    };
    const cp = (bgl: GPUBindGroupLayout, code: string,
      assign: (p: GPUComputePipeline) => void,
      constants?: Record<string, GPUPipelineConstantValue>) => {
      this.pipelineTotal++;
      return d.createComputePipelineAsync({
        layout: lay(bgl),
        compute: { module: mod(code), entryPoint: 'main', ...(constants ? { constants } : {}) },
      })
        .then((p) => { if (current()) assign(p); compileDone(); },
          (e) => { if (current()) this.onError?.('Shader compile failed: ' + e); compileDone(); });
    };
    void cp(this.skyBGL, SKY_W, (p) => { this.pSky = p; });
    void cp(this.skyMipBGL, SKY_MIP_W, (p) => { this.pSkyMip = p; });
    void cp(this.rayAdvanceBGL, RAY_ADVANCE_W, (p) => { this.pRayAdvance = p; });
    this.nebulaPipesReady = [
      cp(this.nebNoiseBGL, NEBULA_NOISE_W, (p) => { this.pNebNoise = p; }),
      cp(this.nebBlurBGL, NEBULA_BLUR_W, (p) => { this.pNebBlur = p; }),
      cp(this.nebDensityBGL, NEBULA_DENSITY_W, (p) => { this.pNebDensity = p; }),
      cp(this.nebPercentileBGL, NEBULA_PERCENTILE_W, (p) => { this.pNebPercentile = p; }),
      cp(this.nebLightBGL, NEBULA_LIGHT_W, (p) => { this.pNebLight = p; }),
      cp(this.nebIntegrateBGL, NEBULA_INTEGRATE_W, (p) => { this.pNebIntegrate = p; }),
      cp(this.nebComposeBGL, NEBULA_COMPOSE_W, (p) => { this.pNebCompose = p; }),
    ];
    // The base march compiles with the startup set; the temporal variant
    // compiles on first use.
    void cp(this.inlineBGL, INLINE_VOLUME_W,
      (p) => { this.pMarchBase = p; },
      { MATERIAL_MARCH: 1, TEMPORAL_REFRESH: 0 });
    void cp(this.debrisCullBGL, DEBRIS_CULL_W,
      (p) => { this.pDebrisCull = p; });
    void cp(this.debrisExpandBGL, DEBRIS_EXPAND_MICRO_W,
      (p) => { this.pDebrisExpandMicro = p; });
    void cp(this.debrisExpandBGL, DEBRIS_EXPAND_LARGE_W,
      (p) => { this.pDebrisExpandLarge = p; });
    void cp(this.debrisCullFinalizeBGL, DEBRIS_CULL_FINALIZE_W,
      (p) => { this.pDebrisCullFinalize = p; });
    void cp(this.taaBGL, TAA_W, (p) => { this.pTaa = p; });
    void cp(this.filtBGL, BRIGHT_W, (p) => { this.pBright = p; });
    void cp(this.filtBGL, HALATION_DOWN_W, (p) => { this.pHalationDown = p; });
    void cp(this.filtBGL, RESAMPLE_W, (p) => { this.pResample = p; });
    void cp(this.halationUpBGL, HALATION_UP_W, (p) => { this.pHalationUp = p; });
    const debrisMod = mod(DEBRIS_W);
    // The pair of targets of one depth layer.
    const layerTargets: GPUColorTargetState[] = [{
      // Premultiplied radiance + coverage, accumulated front-compatible
      // "over" per depth bucket. The bucket compose interleaves the
      // buckets with the medium, so the pass never touches the HDR scene.
      format: 'rgba16float',
      blend: {
        color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      },
    }, {
      // Coverage-weighted distance sums; the integrator divides x by y.
      format: 'rgba16float',
      blend: {
        color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      },
    }];
    const makeDebrisPipeline = (micro: boolean) => d.createRenderPipeline({
      layout: lay(this.debrisBGL),
      vertex: {
        module: debrisMod,
        entryPoint: 'vs',
        constants: { MICRO_DEBRIS: micro ? 1 : 0 },
      },
      fragment: {
        module: debrisMod,
        entryPoint: 'fs',
        constants: {
          MICRO_DEBRIS: micro ? 1 : 0,
          LAYERS_AT_ONCE: this.rockLayersAtOnce ? 1 : 0,
        },
        targets: this.rockLayersAtOnce
          ? [...layerTargets, ...layerTargets, ...layerTargets] : layerTargets,
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: {
        format: 'depth24plus',
        // Fractional micro-coverage is an antialiased particulate layer, not
        // an opaque depth occluder. Large faceted rocks still write depth.
        depthWriteEnabled: !micro,
        depthCompare: 'less',
      },
    });
    this.pDebris = makeDebrisPipeline(false);
    this.pDebrisMicro = makeDebrisPipeline(true);
    const compMod = mod(COMPOSITE_W);
    this.pComposite = d.createRenderPipeline({
      layout: lay(this.compBGL),
      vertex: { module: compMod, entryPoint: 'vs' },
      fragment: { module: compMod, entryPoint: 'fs', targets: [{ format: this.fmt }] },
      primitive: { topology: 'triangle-list' },
    });
  }

  private createStaticResources(d: GPUDevice) {
    this.samp = d.createSampler({
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge',
    });
    this.diskNoiseSamp = d.createSampler({
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
      addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat',
    });
    this.astronomicalSkySamp = d.createSampler({
      magFilter: 'linear', minFilter: 'linear',
      addressModeU: 'repeat', addressModeV: 'clamp-to-edge',
    });
    const ub = (size: number) => d.createBuffer({
      size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.inlineGeoU = ub(256);
    this.inlineU = ub(96);
    this.rayAdvanceU = ub(48);
    this.skyU = ub(80);
    this.skyCentersU = ub(16 + MAX_NEBULAE * 16);
    this.taaU = ub(16);
    this.compU = ub(80);
    this.debrisU = ub(160);
    this.debrisPopulationCapacity = 1;
    this.clusterInfoBuf = d.createBuffer({
      size: DEBRIS_CLUSTER_COUNT * 16,
      usage: GPUBufferUsage.STORAGE,
    });
    const mkDrawArgs = () => d.createBuffer({
      size: 64,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT
        | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.debrisArgsLarge = mkDrawArgs();
    this.debrisArgsMicro = this.debrisArgsLarge;
    this.repairQueue!.setIndirectBuffer(this.debrisArgsLarge);
    this.microRecordsBuf = d.createBuffer({
      size: MICRO_MEMBER_BUDGET * 48,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.microCountBuf = d.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.largeRecordsBuf = d.createBuffer({
      size: LARGE_MEMBER_BUDGET_TOTAL * 48,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.largeCountBuf = d.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.skyTex = d.createTexture({
      size: [this.skyN, this.skyN, 6], format: 'rgba16float',
      mipLevelCount: skyMipLevelCount(this.skyN),
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.skyCubeView = this.skyTex.createView({ dimension: 'cube' });
    this.skyMipBGs = this.createSkyMipBindGroups(d, this.skyTex);
    // The deep-sky atlas is synthesized on the GPU at startup (nebula-bake);
    // it starts zeroed (fully transparent) and the bake fills it before the
    // first frame submits, so the sky bind group never needs rebinding.
    this.astronomicalSkyTex = d.createTexture({
      size: [NEBULA_ATLAS_W, NEBULA_ATLAS_H], format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.astronomicalSkyView = this.astronomicalSkyTex.createView();
    const noiseMips = makeDiskNoiseMips();
    this.diskNoiseTex = d.createTexture({
      size: [noiseMips[0].size, noiseMips[0].size, noiseMips[0].size],
      dimension: '3d', format: 'rgba8unorm', mipLevelCount: noiseMips.length,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    for (let level = 0; level < noiseMips.length; level++) {
      const { size, data } = noiseMips[level];
      const rowBytes = size * 4;
      const rowPitch = Math.max(256, Math.ceil(rowBytes / 256) * 256);
      let upload = data;
      if (rowPitch !== rowBytes) {
        upload = new Uint8Array(rowPitch * size * size);
        for (let z = 0; z < size; z++) for (let y = 0; y < size; y++) {
          const src = (z * size + y) * rowBytes;
          upload.set(data.subarray(src, src + rowBytes), (z * size + y) * rowPitch);
        }
      }
      d.queue.writeTexture(
        { texture: this.diskNoiseTex, mipLevel: level }, upload,
        { bytesPerRow: rowPitch, rowsPerImage: size },
        { width: size, height: size, depthOrArrayLayers: size },
      );
    }
    this.diskNoiseView = this.diskNoiseTex.createView({ dimension: '3d' });
    // One-shot GPU bake of the NPGS octave stack for material C's granular
    // path (see wgsl/noise-bake.ts). Three tileable rgba16float 3D textures:
    // primary octave pair in rg, alternate-seed pair in ba for the rescaled
    // high-octave reuse.
    this.bakeNoiseTex = NOISE_BAKE_SIZES.map((size) => d.createTexture({
      size: [size, size, size],
      dimension: '3d',
      format: 'rgba16float',
      mipLevelCount: skyMipLevelCount(size),
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    }));
    this.bakeNoiseViews = this.bakeNoiseTex.map(
      (tex) => tex.createView({ dimension: '3d' }),
    );
    {
      const bakeBGL = d.createBindGroupLayout({ entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: {
          access: 'write-only', format: 'rgba16float', viewDimension: '3d',
        } },
      ] });
      const bakePipe = d.createComputePipeline({
        layout: d.createPipelineLayout({ bindGroupLayouts: [bakeBGL] }),
        compute: { module: d.createShaderModule({ code: NOISE_BAKE_W }), entryPoint: 'main' },
      });
      // Per texture: cells per period for its two octaves (all integers by
      // construction) and lattice seeds. Primary seeds are zero so the baked
      // pattern reproduces the procedural lattice family; alternates
      // decorrelate the rescaled fetches.
      const bakeSpecs: ReadonlyArray<readonly [number, number]> = [
        [9, 27], [27, 81], [27, 81],
      ];
      const enc = d.createCommandEncoder();
      const mips = new VolumeMips(d);
      this.bakeNoiseMoments = [];
      this.bakeNoiseTex.forEach((_tex, i) => {
        const size = NOISE_BAKE_SIZES[i]!;
        const uni = d.createBuffer({
          size: 32,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        d.queue.writeBuffer(uni, 0, new Float32Array([
          bakeSpecs[i]![0], bakeSpecs[i]![1], 0, size,
          0, 0, 17.13 + i, 41.7 + i,
        ]));
        const bg = d.createBindGroup({ layout: bakeBGL, entries: [
          { binding: 0, resource: { buffer: uni } },
          {
            binding: 1,
            resource: this.bakeNoiseTex[i]!.createView({
              dimension: '3d',
              baseMipLevel: 0,
              mipLevelCount: 1,
            }),
          },
        ] });
        const cp = enc.beginComputePass();
        cp.setPipeline(bakePipe);
        cp.setBindGroup(0, bg);
        cp.dispatchWorkgroups(size / 4, size / 4, size / 4);
        cp.end();
        mips.generate(enc, this.bakeNoiseTex[i]!);
        this.bakeNoiseMoments.push(mips.crustMoments(enc, this.bakeNoiseTex[i]!, true));
      });
      this.crustMomentsTex = mips.crustMoments(enc, this.diskNoiseTex);
      d.queue.submit([enc.finish()]);
    }
    this.skyBG = this.createSkyBakeBindGroup(d, this.skyTex);
  }

  /** Synthesize the deep-sky nebula atlas on the GPU (the inline
      replacement for the retired 419 KB PNG asset and its fetch). The
      startup bake queues before the first frame, so the first sky bake
      already samples a finished atlas; count changes re-enter here and a
      fresh random roll produces a new sky each time. All intermediates
      are destroyed on completion; only astronomicalSkyTex persists. */
  private async bakeNebulaAtlas(d: GPUDevice, gen: number): Promise<void> {
    await Promise.all(this.nebulaPipesReady);
    if (this.disposed || gen !== this.startGen || this.device !== d) return;
    if (!this.pNebNoise || !this.pNebBlur || !this.pNebDensity
      || !this.pNebPercentile || !this.pNebLight || !this.pNebIntegrate
      || !this.pNebCompose) return; // a compile failure was already surfaced
    // Development builds take a fixed nebula seed from ?validationSeed= so
    // that regression captures see the same sky every run.
    const fixtureSeed = import.meta.env.DEV
      ? new URL(location.href).searchParams.get('validationSeed')
      : null;
    const seed = fixtureSeed !== null && Number.isFinite(Number(fixtureSeed))
      ? Number(fixtureSeed)
      : undefined;
    const specs = generateNebulaSpecs(this.params.nebCount, seed);
    // Anchors feed the sky bake's nearest-cloud gnomonic rescale.
    const centers = new ArrayBuffer(16 + MAX_NEBULAE * 16);
    new Uint32Array(centers, 0, 1)[0] = specs.length;
    const centerF = new Float32Array(centers, 16);
    specs.forEach((spec, i) => {
      centerF.set(nebulaDirection(spec.targetRa, spec.targetDec), i * 4);
      centerF[i * 4 + 3] = (spec.angularRadius * Math.PI) / 180;
    });
    d.queue.writeBuffer(this.skyCentersU, 0, centers);
    const V = NEBULA_VOL;
    const vol = (format: GPUTextureFormat) => d.createTexture({
      size: [V, V, V], dimension: '3d', format,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const volA = vol('rgba16float');
    const volB = vol('rgba16float');
    const lightA = vol('r32float');
    const lightB = vol('r32float');
    const patchArray = d.createTexture({
      size: [NEBULA_PATCH, NEBULA_PATCH, Math.max(1, specs.length)],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const histBuf = d.createBuffer({
      size: NEBULA_HIST_BINS * 4, usage: GPUBufferUsage.STORAGE,
    });
    const scaleBuf = d.createBuffer({
      size: 16, usage: GPUBufferUsage.STORAGE,
    });
    const uni = d.createBuffer({
      size: 512, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const volSamp = d.createSampler({
      magFilter: 'linear', minFilter: 'linear',
      addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat',
    });
    // One submission per dispatch so the shared uniform can be rewritten
    // between stages (writeBuffer applies in queue order between submits).
    const run = (pipeline: GPUComputePipeline, entries: GPUBindGroupEntry[],
      x: number, y: number, z: number, data?: ArrayBufferView) => {
      if (data) d.queue.writeBuffer(uni, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, d.createBindGroup({
        layout: pipeline.getBindGroupLayout(0), entries,
      }));
      pass.dispatchWorkgroups(x, y, z);
      pass.end();
      d.queue.submit([enc.finish()]);
    };
    // Mixed f32/u32 uniform blocks assembled over one ArrayBuffer.
    const mixed = (words: number,
      fill: (fv: Float32Array, uv: Uint32Array) => void): Uint8Array => {
      const buf = new ArrayBuffer(words * 4);
      fill(new Float32Array(buf), new Uint32Array(buf));
      return new Uint8Array(buf);
    };
    const g3 = Math.ceil(V / 4);
    const uB = { binding: 0, resource: { buffer: uni } };
    for (let i = 0; i < specs.length; i++) {
      const spec = specs[i];
      const plan = nebulaBlurPlan(spec);
      run(this.pNebNoise, [uB, { binding: 1, resource: volA.createView() }],
        g3, g3, g3, new Uint32Array([spec.seed, 0, 0, 0]));
      // Separable wrap blurs x, y, z through the ping-pong pair (A->B->A->B).
      const pp = [volA, volB];
      for (let axis = 0; axis < 3; axis++) {
        const src = pp[axis % 2], dst = pp[1 - (axis % 2)];
        const { sigma, radius } = plan.axes[axis];
        run(this.pNebBlur, [
          uB,
          { binding: 1, resource: src.createView() },
          { binding: 2, resource: dst.createView() },
        ], g3, g3, g3, mixed(8, (fv, uv) => {
          fv.set(sigma, 0);
          uv[3] = axis;
          uv.set(radius, 4);
        }));
      }
      // Fields end in volB; density (+dust) lands in volA.rg.
      run(this.pNebDensity, [
        uB,
        { binding: 1, resource: volB.createView() },
        { binding: 2, resource: volA.createView() },
        { binding: 3, resource: { buffer: histBuf } },
      ], g3, g3, g3, mixed(4, (fv, uv) => {
        fv.set(plan.invStd, 0);
        uv[3] = spec.variant;
      }));
      run(this.pNebPercentile, [
        { binding: 0, resource: { buffer: histBuf } },
        { binding: 1, resource: { buffer: scaleBuf } },
      ], 1, 1, 1);
      // Two distant area lights; axes/opacities per variant (the script's
      // axis_visibility calls). axis: 0 = x, 1 = y.
      const lights: [number, number, number, GPUTexture][] = spec.variant === 1
        ? [[0, 0, 1.55, lightA], [0, 1, 1.35, lightB]]
        : spec.variant === 2
          ? [[1, 0, 1.45, lightA], [1, 1, 1.20, lightB]]
          : [[0, 0, 1.55, lightA], [1, 1, 1.20, lightB]];
      for (const [axis, reverse, opacity, target] of lights) {
        run(this.pNebLight, [
          uB,
          { binding: 1, resource: volA.createView() },
          { binding: 2, resource: { buffer: scaleBuf } },
          { binding: 3, resource: target.createView() },
        ], Math.ceil(V / 8), Math.ceil(V / 8), 1, mixed(8, (fv, uv) => {
          uv[0] = axis; uv[1] = reverse;
          fv[4] = opacity;
        }));
      }
      run(this.pNebIntegrate, [
        uB,
        { binding: 1, resource: volA.createView() },
        { binding: 2, resource: volSamp },
        { binding: 3, resource: volB.createView() },
        { binding: 4, resource: lightA.createView() },
        { binding: 5, resource: lightB.createView() },
        { binding: 6, resource: { buffer: scaleBuf } },
        { binding: 7, resource: patchArray.createView({
          dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1,
        }) },
      ], Math.ceil(NEBULA_PATCH / 8), Math.ceil(NEBULA_PATCH / 8), 1,
      mixed(16, (fv, uv) => {
        fv.set(spec.lineColor, 0); fv[3] = spec.exposure;
        fv.set(spec.hotColor, 4); fv[7] = spec.opacity;
        fv.set(spec.dustColor, 8); uv[11] = spec.variant;
        fv[12] = plan.invStd[0];
      }));
    }
    const composeData = new ArrayBuffer(16 + MAX_NEBULAE * 48);
    new Uint32Array(composeData, 0, 1)[0] = specs.length;
    const frameF = new Float32Array(composeData, 16);
    specs.forEach((spec, i) => {
      const frame = nebulaFrame(spec);
      frameF.set([...frame.center, frame.tanExtent], i * 12);
      frameF.set([...frame.east, 0], i * 12 + 4);
      frameF.set([...frame.north, 0], i * 12 + 8);
    });
    run(this.pNebCompose, [
      uB,
      { binding: 1, resource: patchArray.createView({ dimension: '2d-array' }) },
      { binding: 2, resource: volSamp },
      { binding: 3, resource: this.astronomicalSkyView },
    ], Math.ceil(NEBULA_ATLAS_W / 8), Math.ceil(NEBULA_ATLAS_H / 8), 1,
    new Uint8Array(composeData));
    // The new atlas must reach the displayed image even while parked.
    this.skyDirty = true;
    this.histValid = false;
    this.presentDirty = true;
    // All work is queued; the textures may be destroyed once the GPU is
    // done with them. onSubmittedWorkDone orders after every submit above.
    void d.queue.onSubmittedWorkDone().then(() => {
      volA.destroy(); volB.destroy(); lightA.destroy(); lightB.destroy();
      patchArray.destroy();
      histBuf.destroy(); scaleBuf.destroy(); uni.destroy();
    });
  }

  private createSkyBakeBindGroup(d: GPUDevice, texture: GPUTexture): GPUBindGroup {
    return d.createBindGroup({ layout: this.skyBGL, entries: [
      { binding: 0, resource: { buffer: this.skyU } },
      { binding: 1, resource: texture.createView({
        dimension: '2d-array', baseMipLevel: 0, mipLevelCount: 1,
      }) },
      { binding: 2, resource: this.astronomicalSkyView },
      { binding: 3, resource: this.astronomicalSkySamp },
      { binding: 4, resource: { buffer: this.skyCentersU } },
    ] });
  }

  private createSkyMipBindGroups(d: GPUDevice, texture: GPUTexture): GPUBindGroup[] {
    const result: GPUBindGroup[] = [];
    for (let level = 1; level < texture.mipLevelCount; level++) {
      result.push(d.createBindGroup({ layout: this.skyMipBGL, entries: [
        { binding: 0, resource: texture.createView({
          dimension: 'cube', baseMipLevel: level - 1, mipLevelCount: 1,
        }) },
        { binding: 1, resource: this.samp },
        { binding: 2, resource: texture.createView({
          dimension: '2d-array', baseMipLevel: level, mipLevelCount: 1,
        }) },
      ] }));
    }
    return result;
  }

  private buildBindGroups(d: GPUDevice) {
    const t = this.simTargets!;
    const inlineFrontV = t.inlineFront.createView();
    const rasterEntries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this.debrisU } },
      { binding: 1, resource: this.diskNoiseView },
      { binding: 2, resource: this.diskNoiseSamp },
      { binding: 4, resource: { buffer: this.microRecordsBuf! } },
      { binding: 5, resource: { buffer: this.largeRecordsBuf! } },
      { binding: 6, resource: t.bucketSpanPrev.createView({ dimension: '2d-array' }) },
    ];
    this.debrisDepthLayers!.bind({
      colors: t.bucketColor,
      distances: t.bucketDistance,
      prefix: t.bucketPrefix,
      total: t.inlineFront,
      ray: t.gRayFinal,
      metadata: t.bucketInfo,
      output: t.cur,
    }, this.debrisBGL, rasterEntries, this.skyCubeView, this.samp);
    this.debrisCullBG = d.createBindGroup({ layout: this.debrisCullBGL, entries: [
      { binding: 0, resource: { buffer: this.debrisU } },
      { binding: 1, resource: this.diskNoiseView },
      { binding: 2, resource: this.diskNoiseSamp },
      { binding: 3, resource: { buffer: this.clusterInfoBuf! } },
    ] });
    this.debrisCullFinalizeBG = d.createBindGroup({
      layout: this.debrisCullFinalizeBGL,
      entries: [
        { binding: 0, resource: { buffer: this.debrisArgsLarge! } },
        { binding: 1, resource: { buffer: this.debrisU } },
        { binding: 2, resource: { buffer: this.largeCountBuf! } },
        { binding: 3, resource: { buffer: this.microCountBuf! } },
      ],
    });
    this.debrisExpandBG = d.createBindGroup({ layout: this.debrisExpandBGL, entries: [
      { binding: 0, resource: { buffer: this.debrisU } },
      { binding: 1, resource: { buffer: this.clusterInfoBuf! } },
      { binding: 2, resource: { buffer: this.microRecordsBuf! } },
      { binding: 3, resource: { buffer: this.microCountBuf! } },
    ] });
    this.debrisExpandLargeBG = d.createBindGroup({
      layout: this.debrisExpandBGL,
      entries: [
        { binding: 0, resource: { buffer: this.debrisU } },
        { binding: 1, resource: { buffer: this.clusterInfoBuf! } },
        { binding: 2, resource: { buffer: this.largeRecordsBuf! } },
        { binding: 3, resource: { buffer: this.largeCountBuf! } },
      ],
    });
    const bucketPrefixV = t.bucketPrefix.createView({ dimension: '2d-array' });
    const bucketInfoV = t.bucketInfo.createView({ dimension: '2d-array' });
    const rayV = t.gRay.createView();
    const rayPrevV = t.gRayPrev.createView();
    const rayFinalV = t.gRayFinal.createView();
    const accV = t.accum.map((x) => x.createView());
    const bloomL0V = t.bloomL0.createView();
    const bloomL1V = t.bloomL1.createView();
    const bloomL2V = t.bloomL2.createView();
    const bloomL3V = t.bloomL3.createView();
    const bloomUp2V = t.bloomUp2.createView();
    const bloomUp1V = t.bloomUp1.createView();
    const bloomUp0V = t.bloomUp0.createView();
    const inlineEntries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this.inlineGeoU } },
      { binding: 1, resource: { buffer: t.workQueue } },
      { binding: 2, resource: bucketPrefixV }, { binding: 3, resource: bucketInfoV },
      { binding: 4, resource: rayV },
      { binding: 6, resource: this.skyCubeView },
      { binding: 7, resource: this.samp },
      { binding: 8, resource: this.diskNoiseView },
      { binding: 9, resource: this.diskNoiseSamp },
      { binding: 11, resource: { buffer: this.inlineU } },
      { binding: 14, resource: this.bakeNoiseViews[0]! },
      { binding: 15, resource: this.bakeNoiseViews[1]! },
      { binding: 16, resource: this.bakeNoiseViews[2]! },
      { binding: 17, resource: inlineFrontV },
      { binding: 19, resource: rayPrevV },
      { binding: 20, resource: this.crustMomentsTex.createView({ dimension: '3d' }) },
      ...this.bakeNoiseMoments.map((tex, i) => ({
        binding: 21 + i,
        resource: tex.createView({ dimension: '3d' }),
      })),
      { binding: 24, resource: t.materialPoint.createView() },
      { binding: 25, resource: t.materialPointPrev.createView() },
      // Only the stable star field's reprojection reads binding 27, and it
      // swaps in the raw march field (stable-star-field.ts).
      { binding: 27, resource: rayFinalV },
      { binding: 31, resource: t.bucketColor.createView({ dimension: '2d-array' }) },
      { binding: 32, resource: t.bucketDistance.createView({ dimension: '2d-array' }) },
      { binding: 33, resource: t.bucketSpanPrev.createView({ dimension: '2d-array' }) },
    ];
    // The repair and star groups derive from these entries; drop them so
    // the next frame rebuilds them for the new targets.
    this.inlineEntries = inlineEntries;
    this.repairGroup = null;
    this.repairBoundQueue = null;
    this.inlineBG = d.createBindGroup({ layout: this.inlineBGL, entries: inlineEntries });
    this.rayAdvanceBG = d.createBindGroup({ layout: this.rayAdvanceBGL, entries: [
      { binding: 0, resource: { buffer: this.rayAdvanceU } },
      { binding: 1, resource: rayV },
      { binding: 2, resource: rayPrevV },
      { binding: 3, resource: rayFinalV },
    ] });
    // temporal resolve, indexed by the accum being written this frame
    this.taaBG = [0, 1].map((i) => d.createBindGroup({ layout: this.taaBGL, entries: [
      { binding: 0, resource: { buffer: this.taaU } },
      { binding: 1, resource: this.curView },
      { binding: 2, resource: accV[1 - i] },
      { binding: 3, resource: accV[i] },
    ] }));
    this.brightBG = [0, 1].map((i) => d.createBindGroup({ layout: this.filtBGL, entries: [
      { binding: 0, resource: accV[i] }, { binding: 1, resource: this.samp },
      { binding: 2, resource: bloomL0V },
    ] }));
    const downBG = (inV: GPUTextureView, outV: GPUTextureView) =>
      d.createBindGroup({ layout: this.filtBGL, entries: [
        { binding: 0, resource: inV }, { binding: 1, resource: this.samp },
        { binding: 2, resource: outV },
      ] });
    this.halationDownBGs = [
      downBG(bloomL0V, bloomL1V),
      downBG(bloomL1V, bloomL2V),
      downBG(bloomL2V, bloomL3V),
    ];
    const upBG = (lowV: GPUTextureView, highV: GPUTextureView, outV: GPUTextureView) =>
      d.createBindGroup({ layout: this.halationUpBGL, entries: [
        { binding: 0, resource: lowV }, { binding: 1, resource: highV },
        { binding: 2, resource: this.samp }, { binding: 3, resource: outV },
      ] });
    this.halationUpBGs = [
      upBG(bloomL3V, bloomL2V, bloomUp2V),
      upBG(bloomUp2V, bloomL1V, bloomUp1V),
      upBG(bloomUp1V, bloomL0V, bloomUp0V),
    ];
    this.compBG = [0, 1].map((i) => d.createBindGroup({ layout: this.compBGL, entries: [
      { binding: 0, resource: accV[i] }, { binding: 1, resource: bloomUp0V },
      { binding: 2, resource: rayFinalV },
      { binding: 3, resource: this.samp },
      { binding: 4, resource: { buffer: this.compU } },
      { binding: 5, resource: this.starCatalog!.view },
      { binding: 6, resource: this.starCatalog!.sampler },
    ] }));
  }

  /** Rebase the auto-scale controller: cooldowns restart and the evidence
      windows empty, because pending measurements describe a cost regime
      (scale, targets, cap or parameters) that no longer exists. */
  private resetQualityEvidence(now = performance.now()): void {
    this.gpuProfiler?.reset();
    this.qualityGovernor.reset(now);
    this.perfCompletions.length = 0;
    this.perfSkips.length = 0;
    this.completionDts.length = 0;
    this.lastCompletionT = 0;
  }

  private frame(t: number) {
    if (this.disposed || !this.ready || !this.device || document.hidden
      || !this.simTargets) return;
    // Capture waiters observe the state left by the PREVIOUS frame (its
    // submission is already presented by the time this callback runs).
    this.captureTick?.();
    const rawDelta = this.rawLastT ? t - this.rawLastT : 0;
    this.rawLastT = t;
    const P = this.params;
    // Capture accumulates through the TAA idle path even if the user has TAA
    // off: the supersampled still IS the temporal accumulator's output.
    const taa = P.taa || this.captureActive;
    // One-shot capture clock step. Only a frame that renders takes it (see
    // below the early returns).
    const captureStep = this.captureActive ? this.captureStepDt : null;
    // diskSpeed 0 renders pixel-identically — don't treat it as animation
    const animating = P.playing && P.diskSpeed > 0
      && (!this.captureActive || captureStep !== null);
    // These are only a readiness snapshot. Auto quality may rebuild every
    // target and bind group later in this same frame, so target-dependent
    // handles must not be retained across the governor/resize boundary.
    // Per-pixel refresh runs whenever history may be used and the temporal
    // variant has compiled. Every other frame marches exact with the base
    // variant.
    const temporalMarch = this.pixelInterleaveEnabled() ? this.temporalMarch() : null;
    const pixelActive = temporalMarch !== null;
    const materialPipeline = temporalMarch ?? this.pMarchBase;
    this.activeMarchKey = pixelActive ? 'temporal' : 'base';
    const starReference = this.stableStarPipeline(false), starReuse = this.stableStarPipeline(true);
    const pipelinesReady = !!(this.pSky && this.pSkyMip && this.pMarchBase
      && this.inlineBG
      && this.pTaa && this.pBright && this.pHalationDown && this.pHalationUp
      && this.pDebris && this.pDebrisMicro && this.pComposite
      && (!pixelActive || !!this.temporalMaterial?.pipeline));
    // Raw rAF cadence is sampled before the app cap and before render early
    // returns. Cheap/skipped callbacks are the only safe evidence that the
    // physical display cadence became slower.
    this.qualityGovernor.observeRaf(rawDelta,
      !pipelinesReady || !this.lastQualitySubmitted);
    if (!pipelinesReady) {
      this.lastQualitySubmitted = false;
      return; // async pipelines still compiling
    }
    if (this.framesInFlight >= 2) {
      // The GPU is behind: submitting anyway would only deepen the present
      // queue, adding latency the pointer feels immediately while the fps
      // counter kept smiling. Skip; lastT is untouched, so the eventual
      // accepted frame integrates the full elapsed simulation time. The
      // skip stream doubles as the controller's GPU-bound signature.
      this.lastQualitySubmitted = false;
      const nowSkip = performance.now();
      this.perfSkips.push(nowSkip);
      while (this.perfSkips.length && nowSkip - this.perfSkips[0]! > PERF_WINDOW_MS) {
        this.perfSkips.shift();
      }
      this.emitStats(nowSkip);
      return;
    }
    const cap = this.captureActive ? 0 : P.fpsCap;
    if (cap && cap < 240) {
      if (this.nextT === undefined) this.nextT = t;
      if (t < this.nextT - 0.5) {
        this.lastQualitySubmitted = false;
        return;
      }
      const interval = 1000 / cap;
      this.nextT = Math.max(this.nextT + interval, t - interval);
    }
    // This frame renders, so it takes the capture clock step. Taking it
    // before the returns above lost the step whenever two frames were still
    // in flight, which at capture resolution is most of the time: the clock
    // stood still, the accumulator was not reset, and the waiting clip
    // encoded the previous image again. A 2 s clip at 60 fps held 33 time
    // steps in its 120 frames, with up to 29 repeats in a row.
    if (this.captureActive) this.captureStepDt = null;
    if (!this.lastT) this.lastT = t;
    const dt = Math.min(0.1, (t - this.lastT) / 1000);
    this.lastT = t;

    if (this.skyPendingAt >= 0 && t - this.skyPendingAt > SKY_DEBOUNCE_MS) {
      this.skyDirty = true;
      this.histValid = false;
      this.skyPendingAt = -1;
    }

    const simDt = this.validationMode !== 'off'
      ? this.validationDelta
      : this.captureActive ? (captureStep ?? 0) : dt;
    this.camera.update(simDt, P.autoOrbit);
    const sequencePose = this.validationPoseSequence?.shift();
    if (sequencePose) this.camera.setState(sequencePose);
    const poseKey = this.camera.poseKey();
    const poseChanged = poseKey !== this.lastPoseKey || this.validationMode === 'moving';
    this.lastPoseKey = poseKey;
    // The march always retraces the current basis, so any pose change is a
    // geometry change.
    if (poseChanged) this.geoDirty = true;
    const scene = deriveSceneUniformState(P);
    const {
      tanHalfFov: tanHF,
      diskInner: diskIn,
      diskOuter: diskOut,
      spin,
      pivotOmega,
    } = scene;
    if (animating) {
      const dTd = simDt * P.diskSpeed * 4.5;
      // The turbulence epoch seed repeats after 65536 eight-unit lifetimes.
      // Wrapping at that exact period is image-identical and prevents f32
      // material-age precision from decaying during very long sessions.
      this.tDisk = (this.tDisk + dTd) % DISK_EPOCH_PERIOD;
      const debrisRateScale = Math.SQRT1_2 * Math.pow(diskOut / 25, 1.5);
      this.debrisPhase = (this.debrisPhase
        - debrisRateScale * pivotOmega * dTd) % (2 * Math.PI);
      this.shadeDirty = true;
    }
    if (this.validationMode !== 'off') this.shadeDirty = true;
    // Structural CameraState view avoids allocating a snapshot object on the
    // hot frame path; anything that must outlive the frame takes a copy.
    const cameraState: CameraState = this.camera;
    const { pos, basis: B } = cameraBasisForState(cameraState);
    const rt = [B[0], B[1], B[2]], fw = [B[6], B[7], B[8]];

    // ——— accumulation / dirty resolution ———
    // Every trace is sub-pixel jittered; the temporal resolve blends it into
    // the clamped history (TAA). alpha is higher in motion (fresher history
    // matters more than depth), lower when only the disk animates.
    let runGeo = this.geoDirty;
    // Same-pixel history has no motion vectors, so the blend weight adapts to
    // how far the image actually moved THIS frame. A fixed high alpha (0.55)
    // retained ~62% RMS of the frame-global sub-pixel jitter as coherent edge
    // shimmer during slow orbits — the exact artifact class the trace-dither
    // lesson bans — while a fixed low alpha smears fast-moving lensed
    // features. Slow motion keeps enough history to converge the jitter;
    // ≥3 px/frame goes mostly current-frame.
    const dposM = Math.hypot(pos[0] - this.prevPos[0], pos[1] - this.prevPos[1], pos[2] - this.prevPos[2]);
    const dangF = Math.acos(Math.min(1, Math.max(-1,
      fw[0] * this.prevFw[0] + fw[1] * this.prevFw[1] + fw[2] * this.prevFw[2])));
    const dangR = Math.acos(Math.min(1, Math.max(-1,
      rt[0] * this.prevRt[0] + rt[1] * this.prevRt[1] + rt[2] * this.prevRt[2])));
    this.prevPos = pos; this.prevFw = [fw[0], fw[1], fw[2]]; this.prevRt = [rt[0], rt[1], rt[2]];
    // pan/translation angles project through the focal length (÷tanHF); pure
    // roll moves an edge pixel by its raw angle × the screen half-height. The
    // right-vector angle folds both — under pan it matches dangF (and the
    // ÷tanHF term dominates), under roll it is the whole signal.
    const motionPx = Math.max(this.validationMode === 'moving' ? 2 : 0,
      (dangF + dposM / Math.max(this.camera.dist, 3)) / Math.max(tanHF, 0.1),
      dangR) * (this.simH * 0.5);
    const previousDistance = this.historyCamera?.dist ?? cameraState.dist;
    const zoomPixels = Math.abs(Math.log(cameraState.dist / Math.max(previousDistance, 1e-6)))
      * this.simH * 0.5;
    const zoomResponse = !this.captureActive
      ? Math.min(1, zoomPixels * ZOOM_RESPONSE) : 0;
    let alpha = poseChanged ? 0.16 + 0.39 * Math.min(1, motionPx / 3) : 0.20;
    alpha += (1 - alpha) * zoomResponse;
    // The weight of an ordinary frame, before any history reset overrides it.
    const blendAlpha = alpha;
    let clampK = 1;
    const realChange = this.geoDirty || this.shadeDirty || this.skyDirty;
    if (realChange) {
      this.accumN = 0;
      // Capture frames are exact, including the video step frame that
      // advances material time: left on the interactive path it would march
      // one eighth of the pixels and alpha-blend into the PREVIOUS
      // encoded frame's history, leaving interleave-structured ghosting that the
      // per-frame accumulation only dilutes to ~1/samples. A full-weight
      // full-frame base sample makes each encoded frame independent.
      if (this.captureActive) { alpha = 1; clampK = 0; }
      // Material-only animation (shadeDirty alone) re-marches the frame too;
      // runGeo only drives the accumulation bookkeeping. Camera, spacetime
      // and disk-shape changes set geoDirty; paused idle supersampling below
      // sets runGeo itself.
    } else if (taa && !animating && this.accumN < ACCUM_MAX) {
      // idle + paused: progressively supersample with jittered geodesic frames
      if (this.accumN === 0) this.accumN = 1; // current image counts as the first sample
      runGeo = true;
      alpha = 1 / (this.accumN + 1);
      clampK = 0;
    }
    let runShade = runGeo || this.shadeDirty || this.skyDirty;
    // Workload taxonomy: every submitted march frame costs the same — a
    // material-only "shade" frame re-marches the whole frame (runGeo only
    // steers accumulation bookkeeping). A separate shade-only class used to
    // be timing-INELIGIBLE, which starved the governor in
    // the always-animating default state: stableMs never accrued, upward
    // probes never fired, and auto scale stayed wherever the last gesture
    // (or load thrash) crashed it even with fps pinned at the cap. One
    // class, full evidence; idle remains for accumulation/no-submit frames.
    let workload: QualityWorkload = clampK === 0
      ? 'idle'
      : runShade
      ? 'full-trace'
      : 'idle';
    // "Interactive" must mean the USER is driving: pointer/wheel activity,
    // or a pose JUMP (preset flight, reset — many px/frame). Auto-orbit
    // drift also changes the pose every frame, but at ~0.3-0.6 px/frame; if
    // it counts as interaction the governor treats the default idle state
    // as a never-ending gesture and every upward path stays blocked — auto
    // scale then sits wherever startup left it, forever, at a pinned cap.
    const qualityInteractive = this.camera.isUserActive(t)
      || (poseChanged && runGeo && motionPx > 2);
    // Evidence windows only describe a continuous march stream; idle and
    // accumulation frames have alien costs (exact full-quadrature) and gaps.
    if (workload !== 'full-trace') {
      this.perfCompletions.length = 0;
      this.perfSkips.length = 0;
    }
    while (this.perfCompletions.length && t - this.perfCompletions[0]! > PERF_WINDOW_MS) {
      this.perfCompletions.shift();
    }
    while (this.perfSkips.length && t - this.perfSkips[0]! > PERF_WINDOW_MS) {
      this.perfSkips.shift();
    }
    const completedCount = this.perfCompletions.length;
    let completedFps = 0;
    let gpuFrameMs = 0;
    if (completedCount >= 2) {
      const span = t - this.perfCompletions[0]!;
      if (span > 50) completedFps = ((completedCount - 1) * 1000) / span;
      // Cost from the most recent completions only: after an opportunistic
      // upscale the window still holds cheap old-scale intervals, and a
      // whole-window median would under-measure the new cost and land the
      // corrective step high.
      const intervals: number[] = [];
      for (let i = Math.max(1, completedCount - 10); i < completedCount; i++) {
        intervals.push(this.perfCompletions[i]! - this.perfCompletions[i - 1]!);
      }
      intervals.sort((a, b) => a - b);
      gpuFrameMs = intervals[intervals.length >> 1] ?? 0;
    }
    const cameraStep = this.cameraStepKind(cameraState);
    const qualityDecision = this.qualityGovernor.tick({
      now: t,
      scale: this.resScale,
      fpsCap: P.fpsCap,
      enabled: P.quality === 0 && !this.captureActive,
      // Startup allocation is ignored, but a real gesture should still get
      // immediate deadline protection during this short grace window.
      allowChanges: t > this.warmupUntil || qualityInteractive,
      streaming: workload === 'full-trace',
      interactive: qualityInteractive,
      calm: cameraStep === 'idle',
      heavy: cameraStep === 'free',
      completedFps,
      completedCount,
      gpuFrameMs,
      gpuBudgetMs: this.gpuProfiler
        ? (poseChanged ? MOVING_GPU_BUDGET_MS : PARKED_GPU_BUDGET_MS) : undefined,
      timestampMs: this.gpuProfiler?.budgetSample(poseChanged, this.resScale),
      skipsPerSec: this.perfSkips.length / (PERF_WINDOW_MS / 1000),
    });
    if (qualityDecision.changed) {
      this.autoScale = qualityDecision.scale;
      this.resScale = qualityDecision.scale;
      // Pending completion/skip evidence measured the outgoing scale.
      this.perfCompletions.length = 0;
      this.perfSkips.length = 0;
      if (this.resizeSim(true)) {
        // The new targets are empty; this frame turns exact (clampK 0) and
        // marches every pixel, so a resize needs no separate bootstrap trace.
        // Only the resolved image is carried over (see resizeSim).
        runGeo = true;
        runShade = true;
        workload = 'full-trace';
        alpha = 1;
        clampK = 0;
      }
    }
    // A carried image is used by the frame of the scale step or not at all,
    // and never by a paused still, which accumulates from a clean frame.
    const carriedImage = this.accumCarried && realChange && taa && !this.captureActive
      && this.validationMode === 'off';
    this.accumCarried = false;
    // Resolve the complete target-dependent frame graph only after the
    // governor's possible resize. resizeSim() destroys the old generation and
    // synchronously rebuilds these fields; retaining pre-resize locals here
    // submitted destroyed bind groups, then marked the fresh cache/history
    // clean. That was the persistent black frame on post-gesture recovery.
    this.resizeRockBuffers();
    const frameTargets = this.simTargets;
    if (!frameTargets || !this.inlineBG) {
      // Refuse to encode an incomplete target generation. Preserve the dirty
      // state established by resizeSim() so device recovery can retry it.
      this.lastQualitySubmitted = false;
      return;
    }
    if (!runShade && !this.presentDirty) {
      this.lastQualitySubmitted = false;
      // A deliberate pause is not a GPU completion interval. The next
      // rendered frame starts a fresh pacing sample after idle.
      this.lastCompletionT = 0;
      this.emitStats(t);
      return;
    }

    // after an auto/manual resize or from a prior frame: the accum
    // ping-pong is freshly zeroed, so this frame must copy, not blend
    if (!this.histValid) { alpha = 1; clampK = 0; }

    const dev = this.device, queue = dev.queue;
    // Spatial quality may scale, but ray classification must not: tying this
    // budget to render scale made difficult photon-ring rays turn black when
    // auto-quality stepped down. Loops still exit as soon as a ray resolves.
    const steps = 480;

    const enc = dev.createCommandEncoder();
    this.temporalMaterial?.resetCounters();
    this.gpuProfiler?.begin(poseChanged, this.resScale, clampK !== 0 && !this.captureActive);
    const tsw = (name: string) => this.gpuProfiler?.stamp(name);
    // Integrated window starlight: resolved stars plus the combined light of
    // the unresolved ones, whenever there are stars at all.
    const windowStarLod = P.starDens > 0.001;
    if (!windowStarLod) this.zoomStarReferencePose = null;
    if (windowStarLod) this.starCatalog!.update(enc, P.starDens, tsw);
    const bloomOn = P.bloom > 0.004;

    if (this.skyDirty) {
      const m = mat3RotXY(P.galTilt * Math.PI / 180, 0.6);
      queue.writeBuffer(this.skyU, 0, new Float32Array([
        m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0,
        // pxA is a sub-texel-width analytic footprint for catalog stars. Its
        // area-normalized kernel keeps flux stable while allowing 4K to
        // resolve a materially narrower angular core than the 1K fallback.
        // Diffuse galaxy/nebula structure intentionally has no resolution-
        // keyed micro-noise: tried once, it read as residue on glass.
        0, P.galBright, 1.25 * (Math.PI / 2) / this.skyN,
        P.nebDens, P.nebSize,
        // The GPU-baked atlas is the only sky source; there is no asset to
        // fail loading, so no fallback flag survives here.
        0, 0, 0,
      ]));
      const sp = enc.beginComputePass({ timestampWrites: tsw('sky') });
      sp.setPipeline(this.pSky!); sp.setBindGroup(0, this.skyBG);
      sp.dispatchWorkgroups(Math.ceil(this.skyN / 8), Math.ceil(this.skyN / 8), 6);
      sp.setPipeline(this.pSkyMip!);
      let mipEdge = this.skyN;
      for (const mipBG of this.skyMipBGs) {
        mipEdge = Math.max(1, Math.floor(mipEdge / 2));
        sp.setBindGroup(0, mipBG);
        sp.dispatchWorkgroups(Math.ceil(mipEdge / 8), Math.ceil(mipEdge / 8), 6);
      }
      sp.end();
    }

    if (runGeo) {
      // Accumulation bookkeeping belongs to every marched frame.
      if (clampK === 0) this.accumN++;
      else this.accumN = 1;
    }

    let imageChanged = false;
    if (runShade) {
      const writeIdx = 1 - this.readIdx;
      // Held in a local: the staging array is reused for every uniform
      // block below.
      const cameraLapse = cameraLapseAt(scene, pos);
      // Jittered rays plus clamped history give the inline path true
      // temporal antialiasing — without them the photon-ring silhouette
      // stair-steps raw.
      let inlineJitter: readonly [number, number] = [0, 0];
      if (taa && this.histValid && !(zoomResponse >= 1)) {
        // Idle accumulation walks the long Halton sequence for proper
        // stratification; interactive frames cycle the short one.
        const seq = clampK === 0
          ? this.accumN + 1
          : (this.jitterSeq = (this.jitterSeq & 15) + 1);
        inlineJitter = [halton(seq, 2) - 0.5, halton(seq, 3) - 0.5];
      }
      {
        // Rock prepass: rasterize three depth buckets (premultiplied radiance
        // + coverage, coverage-weighted distance) before the march, which
        // records the medium in front of each bucket's mean distance along
        // the bent ray; the bucket compose then lets smoke veil the rocks in
        // front of it and rocks occlude the smoke and stars behind them.
        this.stage.set([
          pos[0], pos[1], pos[2], tanHF,
          B[0], B[1], B[2], this.simW / this.simH,
          B[3], B[4], B[5], 0.025,
          B[6], B[7], B[8], 12.5,
          // disk.w carries the camera lapse for relative reflected-light
          // redshift on debris; the smoke applies the same convention.
          diskIn, diskOut, P.diskH, cameraLapse,
          this.tDisk, this.debrisPhase, spin, pivotOmega,
          this.simW, this.simH, P.diskBright, P.diskTemp,
          // Debris rasterizes with the same sub-pixel jitter as the rays so
          // rock edges integrate under the temporal resolve too. jitter.z
          // carries the charge squared for the Kerr-Newman orbital rate.
          inlineJitter[0], inlineJitter[1], scene.charge * scene.charge, 0,
        ], 0);
        // extra: x the cluster count, y the depth layer (-1 here; each
        // layer's copy sets its own, see DebrisDepth), z and w unused.
        // quality: x the minimum projected rock half size, y = 1 the hashed
        // mesh/silhouette crossfade, w = 1 the fixed record order (validation).
        this.stage.set([
          DEBRIS_CLUSTER_COUNT * this.rockPopulation(), -1, 0, 0,
          MIN_ROCK_HALF_SIZE, 1, 0, this.validationOrderedRocks ? 1 : 0,
        ], 32);
        queue.writeBuffer(this.debrisU, 0, this.stage, 0, 40);
        this.debrisDepthLayers!.writeRasterUniforms(this.stage);
        // Grade all clusters once, expand the live ones into one record per
        // rock, and draw the records indirectly - the raster's per-vertex
        // gate and field fetch work disappears (wgsl/debris-cull.ts). With
        // the fixed record order every member owns a slot, so slots of culled
        // members must read as empty.
        if (this.validationOrderedRocks) {
          enc.clearBuffer(this.microRecordsBuf!);
          enc.clearBuffer(this.largeRecordsBuf!);
        }
        queue.writeBuffer(this.microCountBuf!, 0, new Uint32Array([0]));
        queue.writeBuffer(this.largeCountBuf!, 0, new Uint32Array([0]));
        if (this.pDebrisCull && this.pDebrisExpandMicro
          && this.pDebrisExpandLarge && this.pDebrisCullFinalize) {
          const cullPass = enc.beginComputePass({ timestampWrites: tsw('cull') });
          cullPass.setPipeline(this.pDebrisCull);
          cullPass.setBindGroup(0, this.debrisCullBG);
          cullPass.dispatchWorkgroups(Math.ceil(DEBRIS_CLUSTER_COUNT * this.rockPopulation() / 64));
          cullPass.setPipeline(this.pDebrisExpandMicro);
          cullPass.setBindGroup(0, this.debrisExpandBG);
          // Up to 8 × 786432 micro members: past 65535 groups the dispatch
          // goes two-dimensional (the shader folds y back in).
          const microGroups = Math.ceil(MICRO_MEMBER_BUDGET * this.rockPopulation() / 64);
          cullPass.dispatchWorkgroups(Math.min(microGroups, 65535), Math.ceil(microGroups / 65535));
          cullPass.setPipeline(this.pDebrisExpandLarge);
          cullPass.setBindGroup(0, this.debrisExpandLargeBG);
          cullPass.dispatchWorkgroups(
            Math.ceil(LARGE_MEMBER_BUDGET_TOTAL * this.rockPopulation() / 64));
          cullPass.setPipeline(this.pDebrisCullFinalize);
          cullPass.setBindGroup(0, this.debrisCullFinalizeBG);
          cullPass.dispatchWorkgroups(1);
          cullPass.end();
        }
        // Three depth layers: near, within the disk, far. All in one pass
        // where the device allows six targets (the fragment shader routes
        // each fragment to its layer's pair), else one pass per layer.
        const layers = this.debrisDepthLayers!;
        const rockPass = (name: string, buckets: number[]) => {
          const debrisPass = enc.beginRenderPass({
            timestampWrites: tsw(name),
            colorAttachments: buckets.flatMap((bucket) => [
              layers.colorViews[bucket], layers.distanceViews[bucket],
            ]).map((view) => ({
              view,
              clearValue: { r: 0, g: 0, b: 0, a: 0 },
              loadOp: 'clear' as const,
              storeOp: 'store' as const,
            })),
            depthStencilAttachment: {
              view: this.debrisDepthView,
              depthLoadOp: 'clear',
              depthClearValue: 1,
              depthStoreOp: 'discard',
            },
          });
          debrisPass.setPipeline(this.pDebris!);
          debrisPass.setBindGroup(0, layers.renderGroups[buckets[0]]);
          if (!this.validationHideDebris) debrisPass.drawIndirect(this.debrisArgsLarge!, 0);
          debrisPass.setPipeline(this.pDebrisMicro!);
          if (!this.validationHideDebris) debrisPass.drawIndirect(this.debrisArgsMicro!, 16);
          debrisPass.end();
        };
        if (this.rockLayersAtOnce) {
          rockPass('debris', [0, 1, 2]);
        } else {
          for (let bucket = 0; bucket < 3; bucket++) rockPass('debris-' + bucket, [bucket]);
        }
      }
      // Per-pixel refresh: the temporal variant re-marches a share of the
      // pixels each frame (more while zooming) and reprojects the rest from
      // history; exact frames march every pixel.
      // Truly parked only: pose unchanged this frame.
      const parked = !poseChanged && motionPx < 0.25;
      // While the lens map is fixed on screen, pixels in strongly stretched
      // regions (photon ring, window edge) are carried by reprojection like
      // any other instead of being re-traced every frame; a reprojection
      // that does not fit is still rejected and repaired.
      const lensFixed = this.lensMapFixed(cameraState);
      const criticalStretch = lensFixed ? LENS_FIXED_RAY_STRETCH : CRITICAL_RAY_STRETCH;
      let dispatchW = this.simW, dispatchH = this.simH;
      const refreshCount = Math.ceil(
        (parked ? PARKED_REFRESH_EIGHTHS : MOVING_REFRESH_EIGHTHS) * (1 - zoomResponse)
        + 8 * zoomResponse);
      // The dispatch covers only the refreshed pixels: refreshCount of every
      // 2x4 cell, remapped in the march's main().
      const sparsePixels = pixelActive && clampK !== 0 && this.validationMode !== 'exact';
      // Idle refresh: a quarter of that share while the lens map is fixed
      // (parked, or a slow orbit at constant height and distance). One cell
      // of every 2x2 block of 2x4 cells takes part per frame and the in-cell
      // phase advances every fourth frame, so a pixel is refreshed every 32
      // frames instead of every 8.
      const idleRefresh = sparsePixels && refreshCount === 1 && lensFixed
        && Math.abs(cameraState.yaw - (this.historyCamera?.yaw ?? cameraState.yaw))
          <= IDLE_REFRESH_MAX_YAW_STEP;
      const refreshPhase = idleRefresh ? (this.frames >> 2) & 7 : this.frames & 7;
      // The march's cellOfFour: which cell of each block (-1: every cell).
      const cellOfFour = idleRefresh ? [0, 3, 1, 2][this.frames & 3] : -1;
      if (sparsePixels) {
        const count = refreshCount;
        if (idleRefresh) {
          dispatchW = Math.ceil(this.simW / 4);
          dispatchH = Math.ceil(this.simH / 8);
        } else if (count === 1) {
          dispatchW = Math.ceil(this.simW / 2);
          dispatchH = Math.ceil(this.simH / 4);
        } else if (count === 2) {
          dispatchW = Math.ceil(this.simW / 2);
          dispatchH = Math.ceil(this.simH / 2);
        } else if (count === 4) {
          dispatchW = Math.ceil(this.simW / 2);
        } else if (count !== 8) {
          dispatchW = Math.ceil(this.simW / 2) * count;
          dispatchH = Math.ceil(this.simH / 4);
        }
      }
      let sp: GPUComputePassEncoder;
      // This frame's march uniforms, which the stable star field reuses.
      let frameGeometry: Float32Array | null = null, frameMaterial: Float32Array | null = null;
      {
        // Trace the current camera and integrate the animated medium inside
        // every Kerr chord — the volumetric march IS the production renderer.
        this.frameStamp = (this.frameStamp % 65535) + 1;
        const inlineGeometry = buildGeometryUniform(
          scene,
          P,
          cameraState,
          { pos, basis: B },
          diskTraceHeight(P),
          this.simW,
          this.simH,
          steps,
          0,
          inlineJitter,
          this.frameStamp,
        );
        this.repairQueue!.prepare({
          width: this.simW,
          height: this.simH,
          temporal: pixelActive,
          orderTile: REPAIR_TILE_SIZE,
        });
        if (this.repairBoundQueue !== this.repairQueue!.refineQueue || !this.repairGroup) {
          this.repairBoundQueue = this.repairQueue!.refineQueue;
          // The repairs write into the reprojected (warped) targets, which
          // are copied over the march's afterwards.
          this.repairGroup = this.repairQueue!.refineGroup(this.inlineBGL,
            this.inlineEntries.map((entry) => {
              if (entry.binding === 2) {
                return {
                  binding: 2,
                  resource: frameTargets.bucketPrefixWarp.createView({ dimension: '2d-array' }),
                };
              }
              if (entry.binding === 17) {
                return { binding: 17, resource: frameTargets.materialFrontWarp.createView() };
              }
              if (entry.binding === 24) {
                return { binding: 24, resource: frameTargets.materialPointWarp.createView() };
              }
              return entry;
            }));
        }
        frameGeometry = inlineGeometry;
        queue.writeBuffer(this.inlineGeoU, 0, inlineGeometry);
        const inlineUniform = [
          P.diskTemp, P.diskBright, this.tDisk, this.debrisPhase,
          P.beaming ? 1 : 0, P.redshift ? 1 : 0, cameraLapse,
          pivotOmega,
          P.diskHaze, 2 * tanHF / this.simH,
          poseChanged ? 0 : 1,
          // Exact frames (clampK 0: history reset, idle accumulation, and
          // every capture frame) march every pixel. Frames marched without
          // the temporal variant are always exact.
          clampK === 0 || !pixelActive || this.validationMode === 'exact' || zoomResponse >= 1 ? 1 : 0,
          NOISE_LOD_BIAS, CRUST_FILTER_STRENGTH,
          STABLE_SAMPLING_DISTANCE, STABLE_SAMPLING_WIDTH, NOISE_FILTER_DISTANCE, NOISE_FILTER_WIDTH,
          refreshCount, refreshPhase, MATERIAL_STEP_SCALE, cellOfFour,
        ];
        const materialData = new Float32Array(inlineUniform);
        frameMaterial = materialData;
        queue.writeBuffer(this.inlineU, 0, materialData);
        if (pixelActive) this.repairQueue!.refinementUniforms(inlineGeometry, materialData);
        sp = enc.beginComputePass({ timestampWrites: tsw('march') });
        sp.setPipeline(materialPipeline!);
        sp.setBindGroup(0, this.inlineBG);
      }
      sp.dispatchWorkgroups(Math.ceil(dispatchW / 8), Math.ceil(dispatchH / 8));
      sp.end();
      // Temporal frames: reproject the medium of the pixels the march did not
      // refresh, then re-trace exactly what cannot be carried that way: the
      // critical rays (region boundaries, strong lensing stretch) and the
      // pixels whose history does not fit.
      if (pixelActive) {
        const size = [this.simW, this.simH, 1] as const;
        {
          // ReprojectionUni (wgsl/material-reproject.ts), 144 bytes.
          const data = new ArrayBuffer(144);
          const uints = new Uint32Array(data), floats = new Float32Array(data);
          const previousCamera = this.historyCamera;
          const axial = !!previousCamera
            && previousCamera.pitch === cameraState.pitch
            && previousCamera.dist === cameraState.dist
            && previousCamera.lookYaw === cameraState.lookYaw
            && previousCamera.lookPitch === cameraState.lookPitch;
          // enabled: 1 reprojection, 2 class counters, 4 axial motion.
          uints.set([this.simW, this.simH, this.frameStamp, 3 | (axial ? 4 : 0)]);
          floats.set([
            poseChanged ? motionPx : 0, animating ? simDt * P.diskSpeed * 4.5 : 0,
            P.spin, P.charge * P.charge,
            P.diskOut, ADVECTION_SCALE, HISTORY_SEARCH_RADIUS, WORLD_REJECTION_TOLERANCE,
            lensFixed ? LENS_FIXED_TRANSMISSION_REJECTION : TRANSMISSION_REJECTION,
            // The stretch threshold as an angle between neighbouring rays.
            criticalStretch * 2 * tanHF / this.simH,
            this.histValid ? 1 : 0, DONOR_SUPPORT,
          ], 4);
          // rotate0..2: the rotation carrying last frame's camera axes onto
          // this frame's (identity without a previous basis).
          const old = this.prevBasis;
          for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 3; j++) {
              let value = old ? 0 : (i === j ? 1 : 0);
              if (old) for (let k = 0; k < 3; k++) value += B[3 * k + i] * old[3 * k + j];
              floats[16 + 4 * i + j] = value;
            }
          }
          floats.set(pos, 28);
          floats[31] = REPROJECTION_ITERATIONS;
          // refresh: the march's pattern this frame.
          floats.set([refreshCount, refreshPhase, cellOfFour], 32);
          this.temporalMaterial!.run(enc, {
            textures: {
              previousFront: frameTargets.materialFrontPrev,
              previousPoint: frameTargets.materialPointPrev,
              currentFront: frameTargets.inlineFront,
              currentPoint: frameTargets.materialPoint,
              currentPrefix: frameTargets.bucketPrefix,
              warpedFront: frameTargets.materialFrontWarp,
              warpedPoint: frameTargets.materialPointWarp,
              warpedPrefix: frameTargets.bucketPrefixWarp,
              currentRay: frameTargets.gRay,
              previousRay: frameTargets.gRayPrev,
            },
            queue: this.repairQueue!.refineQueue,
            sampler: this.samp,
            uniform: data,
            stamp: () => tsw('reprojection'),
          });
          // The sort pays for itself when there is much to repair; while
          // the lens map is fixed the queue is short and already grouped
          // by the reprojection's own 8x8 tiles.
          this.repairQueue!.refine(enc, materialPipeline!, this.repairGroup!, !lensFixed, tsw);
          // The reprojected medium, with the repairs written into it,
          // becomes this frame's medium.
          enc.copyTextureToTexture(
            { texture: frameTargets.bucketPrefixWarp },
            { texture: frameTargets.bucketPrefix },
            [this.simW, this.simH, 3],
          );
          enc.copyTextureToTexture(
            { texture: frameTargets.materialFrontWarp }, { texture: frameTargets.inlineFront }, size);
          enc.copyTextureToTexture(
            { texture: frameTargets.materialPointWarp }, { texture: frameTargets.materialPoint }, size);
        }
        enc.copyTextureToTexture(
          { texture: frameTargets.materialPoint }, { texture: frameTargets.materialPointPrev }, size);
        enc.copyTextureToTexture(
          { texture: frameTargets.inlineFront }, { texture: frameTargets.materialFrontPrev }, size);
      }
      // Bring every pixel of the escape-direction field to this frame. Pixels
      // the march wrote carry this frame's stamp and pass through; the others
      // (per-pixel refresh) take last frame's final field rotated by the
      // camera's one-frame rotation — exact for the unlensed sky and for an
      // orbit at fixed inclination, and the lensing residual is refreshed
      // when the pixel is next marched.
      const B0 = this.prevBasis;
      const advance = this.stage.subarray(0, 12);
      advance.fill(0);
      let rotate = 0;
      if (B0) {
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
          let s = 0;
          for (let k = 0; k < 3; k++) s += B[3 * k + i]! * B0[3 * k + j]!;
          advance[4 * i + j] = s;
          if (Math.abs(s - (i === j ? 1 : 0)) > 1e-7) rotate = 1;
        }
      }
      this.prevBasis = Float32Array.from(B);
      advance[3] = this.frameStamp;
      advance[7] = rotate;
      advance[11] = !taa || zoomResponse >= 1 ? 1 : 0;
      queue.writeBuffer(this.rayAdvanceU, 0, this.stage, 0, 12);
      // Stable star field (stable-star-field.ts): with TAA or a capture,
      // except during a full-refresh zoom with no stars to keep, map a
      // reference field traced for a centred camera onto this view. It
      // writes every pixel of the final field, so the advance pass is only
      // needed without it, or when it adopts the advanced field as its new
      // reference instead.
      const stableStars = !!(starReference && starReuse && frameGeometry && frameMaterial && taa
        && (zoomResponse < 1 || windowStarLod));
      const exactStars = !P.taa || this.captureActive || this.validationMode === 'exact';
      const adoptStars = stableStars && windowStarLod && zoomResponse >= 1 && !exactStars;
      if (stableStars && !adoptStars) {
        // Nothing to assemble.
      } else if (this.pRayAdvance) {
        const ap = enc.beginComputePass({ timestampWrites: tsw('advance') });
        ap.setPipeline(this.pRayAdvance);
        ap.setBindGroup(0, this.rayAdvanceBG);
        ap.dispatchWorkgroups(Math.ceil(this.simW / 8), Math.ceil(this.simH / 8));
        ap.end();
      } else {
        enc.copyTextureToTexture(
          { texture: frameTargets.gRay },
          { texture: frameTargets.gRayFinal },
          [this.simW, this.simH, 1],
        );
      }
      if (stableStars && starReference && starReuse && frameGeometry && frameMaterial) {
        const adopt = adoptStars;
        if (adopt) this.zoomStarReferencePose = { ...cameraState };
        const anchor = this.zoomStarReferencePose;
        if (anchor && (anchor.pitch !== cameraState.pitch || anchor.dist !== cameraState.dist)) {
          this.zoomStarReferencePose = null;
        }
        // The reference camera: this very pose on exact frames, else the
        // adopted zoom pose, else this pose turned to yaw 0 with no head-look.
        const canonical = exactStars
          ? { ...cameraState }
          : this.zoomStarReferencePose ?? { ...cameraState, yaw: 0, lookYaw: 0, lookPitch: 0 };
        const canonicalBasis = cameraBasisForState(canonical);
        const observer = buildStaticObserverFrame(canonicalBasis.pos, P.spin, {
          right: [canonicalBasis.basis[0], canonicalBasis.basis[1], canonicalBasis.basis[2]],
          up: [canonicalBasis.basis[3], canonicalBasis.basis[4], canonicalBasis.basis[5]],
          forward: [canonicalBasis.basis[6], canonicalBasis.basis[7], canonicalBasis.basis[8]],
        }, P.charge);
        const referenceGeometry = buildGeometryUniform(scene, P, canonical, canonicalBasis, .055,
          this.simW, this.simH, frameGeometry[24], 0, [0, 0], this.frameStamp);
        const key = [
          this.simW, this.simH, cameraState.pitch, cameraState.dist,
          canonical.yaw, canonical.lookYaw, canonical.lookPitch,
          P.spin, P.charge, P.extension, P.fov,
          frameGeometry[21], frameGeometry[22], frameGeometry[23], frameGeometry[24],
        ].join(':');
        this.stableStarField!.run(enc, {
          key,
          referenceGeometry,
          referenceAxes: [
            observer.contravariant.right,
            observer.contravariant.up,
            observer.contravariant.forward,
          ],
          geometry: frameGeometry,
          material: frameMaterial,
          yaw: cameraState.yaw - canonical.yaw,
          direct: exactStars || (cameraState.lookYaw === canonical.lookYaw
            && cameraState.lookPitch === canonical.lookPitch),
          adopt,
          target: frameTargets.gRayFinal,
          rawRay: frameTargets.gRay,
          layout: this.inlineBGL,
          entries: this.inlineEntries,
          build: starReference,
          reuse: starReuse,
          stamp: tsw,
        });
      }
      // The next march differences this field for its per-pixel gradient
      // (writeOut in inline-volume.ts).
      enc.copyTextureToTexture(
        { texture: frameTargets.gRayFinal },
        { texture: frameTargets.gRayPrev },
        [this.simW, this.simH, 1],
      );
      // Full-rate recompose: interleave this frame's three debris depth
      // buckets with the marched medium, so rocks never show refresh
      // staleness whatever the march amortization.
      this.debrisDepthLayers!.compose(enc, this.camera.dist, scene.rPlus, tsw('bucket-compose'));
      // The next frame's rock raster and march read this frame's depth span
      // of the medium (layer 0 of the bucket metadata).
      enc.copyTextureToTexture(
        { texture: frameTargets.bucketInfo },
        { texture: frameTargets.bucketSpanPrev },
        [this.simW, this.simH, 1],
      );
      // temporal resolve: clamp-blend the current frame into the history
      // with the motion-adaptive weight from above (every ray is jittered).
      // After a scale step the march of this frame is exact, but the resolve
      // blends into the carried image like any other frame.
      const resolveAlpha = !taa ? 1 : carriedImage ? blendAlpha : alpha;
      const resolveClamp = !taa ? 0 : carriedImage ? 1 : clampK;
      this.stage.set([resolveAlpha, resolveClamp], 0);
      queue.writeBuffer(this.taaU, 0, this.stage, 0, 2);
      const tp = enc.beginComputePass({ timestampWrites: tsw('taa') });
      tp.setPipeline(this.pTaa!);
      tp.setBindGroup(0, this.taaBG[writeIdx]);
      tp.dispatchWorkgroups(Math.ceil(this.simW / 8), Math.ceil(this.simH / 8));
      tp.end();
      this.readIdx = writeIdx;
      this.histValid = true;
      imageChanged = true;
    }

    if (bloomOn && (imageChanged || this.bloomStale)) {
      const sizes = halationSizes(this.simW, this.simH);
      const workgroups = sizes
        .map(([w, h]) => [Math.ceil(w / 8), Math.ceil(h / 8)] as const);
      const bp = enc.beginComputePass({ timestampWrites: tsw('bloom') });
      bp.setPipeline(this.pBright!); bp.setBindGroup(0, this.brightBG[this.readIdx]);
      bp.dispatchWorkgroups(...workgroups[0]);
      bp.setPipeline(this.pHalationDown!);
      for (let i = 0; i < 3; i++) {
        bp.setBindGroup(0, this.halationDownBGs[i]);
        bp.dispatchWorkgroups(...workgroups[i + 1]);
      }
      bp.setPipeline(this.pHalationUp!);
      for (let i = 0; i < 3; i++) {
        bp.setBindGroup(0, this.halationUpBGs[i]);
        bp.dispatchWorkgroups(...workgroups[2 - i]);
      }
      bp.end();
      this.bloomStale = false;
    }
    if (imageChanged && !bloomOn) this.bloomStale = true;

    // The march always traces the current camera, so the escape-direction
    // field is already in the current frame's yaw — only the galaxy tilt
    // rotates the catalog. The composite must NOT undo trace jitter either:
    // compensating stale pixels with the newest jitter re-offsets their
    // stars every frame, which reads as stars shivering in place. The march
    // removes its own jitter instead — each pixel with the jitter that
    // actually traced it, using its previous-frame direction gradient — so
    // gRay holds pixel-centre directions and this uniform stays zero.
    const starM = mat3RotXY(P.galTilt * Math.PI / 180, 0.6);
    this.stage.set([
      this.canvas.width, this.canvas.height, P.bloom, P.exposure,
      Math.max(0, 0.75 * (1 - this.resScale)) + (this.resScale < 1 ? 0.12 : 0),
      P.starDens,
      0,
      0,
      starM[0], starM[1], starM[2], windowStarLod?1:0,
      starM[3], starM[4], starM[5], P.windowStarlight,
      starM[6], starM[7], starM[8], P.starFilterWidth,
    ], 0);
    queue.writeBuffer(this.compU, 0, this.stage, 0, 20);
    const rp = enc.beginRenderPass({ timestampWrites: tsw('composite'),
      colorAttachments: [{
        view: this.ctx!.getCurrentTexture().createView(),
        loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store',
      }],
    });
    rp.setPipeline(this.pComposite!);
    rp.setBindGroup(0, this.compBG[this.readIdx]);
    rp.draw(3);
    rp.end();
    const readTiming = this.gpuProfiler?.resolveFrame(enc);
    queue.submit([enc.finish()]);
    readTiming?.();
    this.validationFrameListener?.();
    if (!this.firstFramePresented) {
      this.firstFramePresented = true;
      this.onProgress?.(1);
    }
    if (this.captureBlitResolve && this.captureBlitCanvas) {
      // Same-task snapshot: the swapchain texture this frame rendered is
      // still alive until this callback returns, and drawImage serializes
      // against the submitted GPU work.
      const flat = this.captureBlitCanvas;
      flat.getContext('2d')!.drawImage(this.canvas, 0, 0);
      const resolve = this.captureBlitResolve;
      this.captureBlitResolve = null;
      this.captureBlitReject = null;
      resolve();
    }
    // Completion-based pacing: fps/p95 count frames the GPU actually
    // finished, and the in-flight counter is what caps queue depth above.
    this.framesInFlight++;
    const completionGen = this.startGen;
    void queue.onSubmittedWorkDone().then(() => {
      if (this.startGen !== completionGen) return;
      this.framesInFlight = Math.max(0, this.framesInFlight - 1);
      const now = performance.now();
      if (this.lastCompletionT) this.completionDts.push(now - this.lastCompletionT);
      this.lastCompletionT = now;
      this.completedFrames++;
      this.perfCompletions.push(now);
    });
    this.lastQualitySubmitted = true;

    this.skyDirty = this.geoDirty = this.shadeDirty = this.presentDirty = false;
    this.historyCamera = this.camera.getState();
    this.frames++;
    this.emitStats(t);
  }

  private emitStats(t: number) {
    if (!this.statT0) this.statT0 = t;
    if (t - this.statT0 > 500) {
      const dtW = (t - this.statT0) / 1000;
      // p95 over COMPLETION intervals, not rAF intervals: a raf-side p95
      // stayed at vsync spacing while the GPU crawled through a deep queue.
      const sorted = this.completionDts.slice().sort((a, b) => a - b);
      const p95 = sorted.length
        ? sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.95) - 1)]!
        : 0;
      const gpu = this.gpuProfiler?.report();
      this.onStats?.({
        fps: Math.round(this.completedFrames / dtW),
        p95Ms: Math.round(p95),
        simW: this.simW, simH: this.simH,
        resScale: this.resScale,
        gpuFrameMs: gpu?.frameMs,
        // The march and both exact repair passes.
        gpuMarchMs: gpu
          ? Object.entries(gpu.passes).reduce((sum, [name, ms]) => sum
            + ((name === 'march' || name.endsWith('geodesic-refine') || name === 'history-repair')
              ? ms : 0), 0)
          : undefined,
      });
      this.completedFrames = 0; this.statT0 = t;
      this.completionDts.length = 0;
    }
  }
}
