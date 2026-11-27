// Regression cases: pinned poses, pose sequences and scene variations that
// together exercise every rendering path (exact frames, per-pixel refresh
// with history reprojection and repairs, zoom response, stable stars,
// integrated starlight, depth-layered rocks, capture-style exact frames).
//
// A case is { name, kind, params?, viewport?, ... }:
//   exact   pin(pose, 'exact'), capture `n` consecutive frames (default 3)
//   parked  pin(pose, 'parked'), capture `n` frames with frozen time
//   moving  pin(pose, 'moving'), capture `n` frames at the moving cadence
//   seq     pin(poses[0]) then play `poses`, one per frame, dt = 1/60 s
// `params` are scene parameters in the current vocabulary; capture.js also
// writes the pre-prune experiment keys so the same cases drive the checkpoint.

export const D = { yaw: -0.5, pitch: 0.082, dist: 13, lookYaw: 0, lookPitch: 0 };
const NEAR = { ...D, dist: 4.6, pitch: 0.3 };
const FAR = { ...D, dist: 60 };
const OBLIQUE = { ...D, pitch: 1.1, dist: 18 };
const EDGE = { ...D, pitch: 0 };
const BELOW = { ...D, pitch: -0.5, yaw: 1.2 };
const M87_VIEW = { yaw: 40 * Math.PI / 180, pitch: 72 * Math.PI / 180, dist: 26, lookYaw: 0, lookPitch: 0 };

/** seq(from, [steps, delta], ...): `distMul` multiplies, other keys add. */
export const seq = (from, ...segments) => {
  const poses = [{ ...from }];
  let p = { ...from };
  for (const [steps, delta] of segments) for (let i = 0; i < steps; i++) {
    p = { ...p };
    for (const k in delta) {
      if (k === 'distMul') p.dist *= delta[k]; else p[k] += delta[k];
    }
    poses.push({ ...p });
  }
  return poses;
};
const orbit = (from, n, dyaw = 0.004) => seq(from, [n - 1, { yaw: dyaw }]);
const zoom = (from) => seq(from, [8, { distMul: 0.955 }], [4, {}], [8, { distMul: 1.1 }], [3, {}]);

const M87 = {
  spin: 0.9, charge: 0, extension: false, diskOut: 16, diskH: 0.15, diskTemp: 9500,
  diskBright: 1.0, diskSpeed: 0.7, starDens: 1.0, galBright: 0.9, galTilt: 32,
  nebDens: 0.65, nebSize: 0.85, fov: 60, exposure: 1.0,
};

const scene = (prefix, params, pose = D, extra = []) => [
  { name: `${prefix}-exact`, kind: 'exact', pose, params },
  { name: `${prefix}-orbit`, kind: 'seq', poses: orbit(pose, 12), params },
  ...extra.map((c) => ({ ...c, name: `${prefix}-${c.name}`, params })),
];

export const CASES = [
  // ——— default scene, every motion class ———
  { name: 'default-exact', kind: 'exact', pose: D, deep: true },
  { name: 'default-orbit', kind: 'seq', poses: orbit(D, 24), deep: true },
  { name: 'default-zoom', kind: 'seq', poses: zoom(D) },
  { name: 'default-slowzoom', kind: 'seq', poses: seq(D, [15, { distMul: 0.998 }]) },
  { name: 'default-pan', kind: 'seq', poses: seq(D, [15, { lookYaw: 0.012, lookPitch: 0.004 }]) },
  { name: 'default-pitch', kind: 'seq', poses: seq(D, [15, { pitch: 0.02 }]) },
  { name: 'default-drift', kind: 'seq', poses: orbit(D, 16, 0.0006) },
  { name: 'default-still', kind: 'seq', poses: seq(D, [11, {}]) },
  { name: 'default-parked', kind: 'parked', pose: D, n: 12 },
  { name: 'default-moving', kind: 'moving', pose: D, n: 10 },
  { name: 'default-orbit-paused', kind: 'seq', poses: orbit(D, 12), params: { playing: false } },
  // ——— other poses ———
  { name: 'near-exact', kind: 'exact', pose: NEAR },
  { name: 'near-orbit', kind: 'seq', poses: orbit(NEAR, 12) },
  { name: 'far-exact', kind: 'exact', pose: FAR },
  { name: 'far-orbit', kind: 'seq', poses: orbit(FAR, 12) },
  { name: 'far-zoom', kind: 'seq', poses: seq(FAR, [10, { distMul: 0.97 }], [3, {}]) },
  { name: 'oblique-exact', kind: 'exact', pose: OBLIQUE },
  { name: 'oblique-orbit', kind: 'seq', poses: orbit(OBLIQUE, 12) },
  { name: 'edge-exact', kind: 'exact', pose: EDGE },
  { name: 'below-exact', kind: 'exact', pose: BELOW },
  { name: 'below-orbit', kind: 'seq', poses: orbit(BELOW, 8) },
  // ——— scene variations ———
  ...scene('charge', { spin: 0.5, charge: 0.6 }),
  ...scene('noext', { extension: false }, D, [{ name: 'zoom', kind: 'seq', poses: zoom(D) }]),
  ...scene('m87', M87, M87_VIEW),
  ...scene('thin', { diskH: 0 }),
  { name: 'thick-exact', kind: 'exact', pose: D, params: { diskH: 0.15 } },
  ...scene('taaoff', { taa: false }),
  ...scene('stars0', { starDens: 0 }, FAR),
  { name: 'stars2-exact', kind: 'exact', pose: FAR, params: { starDens: 2 } },
  { name: 'nobloom-exact', kind: 'exact', pose: D, params: { bloom: 0, exposure: 2 } },
  { name: 'notransfer-exact', kind: 'exact', pose: D, params: { beaming: false, redshift: false } },
  { name: 'haze0-exact', kind: 'exact', pose: D, params: { diskHaze: 0 } },
  { name: 'haze1-exact', kind: 'exact', pose: D, params: { diskHaze: 1 } },
  ...scene('misc', { diskOut: 25, fov: 40, galTilt: 60, nebDens: 0, diskTemp: 9000, diskSpeed: 2 }),
  // The shipped default: shells and time-machine tint off, ring glow on
  // (capture.js keeps the whole overlay on elsewhere), and the overlay
  // switched off altogether.
  ...scene('noshells', { topoHorizon: 0, topoErgo: 0, ctcTint: 0 }),
  ...scene('notopo', { topoHorizon: 0, topoErgo: 0, ringGlow: 0, ctcTint: 0 }),
  ...scene('q70', { quality: 70 }),
  // ——— kept aesthetic knobs ———
  ...scene('flare1', { diskFlare: 1 }),
  ...scene('flare2', { diskFlare: 2 }),
  ...scene('smoke', { smokeOpacity: 1.4, smokeThickness: 1.2 }),
  ...scene('smokemax', { smokeOpacity: 3, smokeThickness: 1.8 }),
  ...scene('rocks1', { rockPopulation: 1 }),
  ...scene('rocks8', { rockPopulation: 8 }),
  ...scene('starlight025', { windowStarlight: 0.25 }, FAR),
  ...scene('starlight4', { windowStarlight: 4 }, FAR),
  { name: 'starfilter05-exact', kind: 'exact', pose: FAR, params: { starFilterWidth: 0.5 } },
  { name: 'starfilter2-exact', kind: 'exact', pose: FAR, params: { starFilterWidth: 2 } },
  // ——— rocks hidden ———
  { name: 'norocks-exact', kind: 'exact', pose: D, hideDebris: true },
  { name: 'norocks-orbit', kind: 'seq', poses: orbit(D, 16), hideDebris: true },
  { name: 'norocks-zoom', kind: 'seq', poses: zoom(D), hideDebris: true },
  { name: 'norocks-far-orbit', kind: 'seq', poses: orbit(FAR, 12), hideDebris: true },
  // ——— production rock order (atomic slots): not repeatable run to run, so
  //     these are compared against the reference's own run-to-run noise ———
  { name: 'unordered-exact', kind: 'exact', pose: D, unordered: true },
  { name: 'unordered-orbit', kind: 'seq', poses: orbit(D, 12), unordered: true },
  { name: 'unordered-near-exact', kind: 'exact', pose: NEAR, unordered: true },
  { name: 'unordered-rocks8-exact', kind: 'exact', pose: D, unordered: true, params: { rockPopulation: 8 } },
  // ——— other viewports (resize, odd sizes) ———
  { name: 'odd-exact', kind: 'exact', pose: D, viewport: [641, 359] },
  { name: 'odd-orbit', kind: 'seq', poses: orbit(D, 8), viewport: [641, 359] },
  { name: 'hd-exact', kind: 'exact', pose: D, viewport: [1280, 720] },
  { name: 'hd-orbit', kind: 'seq', poses: orbit(D, 8), viewport: [1280, 720] },
];
