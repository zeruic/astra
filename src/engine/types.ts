export interface SimParams {
  /* No mass parameter: the tracer works in gravitational radii and the
     scene has no absolute-scale referent, so GR renders scale-free — mass
     was a dead knob (its old HUD readout retired with the Spacetime
     section). Preset masses live in prose (labels), not physics. */
  spin: number;
  /** Black-hole charge q = Q/M. Sub-extremality shares one budget with spin:
      a² + q² ≤ 0.98² (see physics.ts SPIN_CHARGE_CAP). Photons are neutral,
      so charge acts only through the Kerr-Newman metric: smaller horizons and
      shadow, an inner ergosurface that detaches from the ring, Δ = r²−2r+a²+q². */
  charge: number;
  /** Eternal Kerr-Newman maximal extension. Rays that would be captured are
      continued through both horizons: the shadow becomes a window onto the
      previous universe (through the white hole) and, near the spin axis,
      onto the antiverse through the ring. Conjectural by construction — a
      real inner horizon is destroyed by mass inflation. */
  extension: boolean;
  /** Topology overlay: opacity of the translucent horizon shells (outer and
      inner), 0 = off. Only rays that enter the hole cross them. */
  topoHorizon: number;
  /** opacity of the ergosurface shells (outer, seen from outside; inner,
      seen through the window), 0 = off */
  topoErgo: number;
  /** latitude/longitude grid-line boost on the shells (0 = plain glass) */
  topoGrid: number;
  /** grazing-incidence brightening of the shells (Fresnel-like limb) */
  topoEdge: number;
  /** ring-singularity glow strength (rays that pass close to the ring) */
  ringGlow: number;
  /** ring glow width in units of Σ = r² + a²cos²θ (smaller = thinner curve) */
  ringWidth: number;
  /** tint of the closed-timelike-curve torus at small negative r, 0 = off */
  ctcTint: number;
  diskOut: number;
  /** disk half-height per unit radius (h/r); 0 = razor-thin plane */
  diskH: number;
  diskTemp: number;
  diskBright: number;
  diskSpeed: number;
  /** Off-sheet haze retention around the debris sheet (1 = full smoke haze). */
  diskHaze: number;
  /** Flare envelope 1..2: widens the traced disk height above diskH
      (1 = no flare). Trace height is min(0.24, diskH * diskFlare * smokeThickness). */
  diskFlare: number;
  /** Smoke absorption multiplier 1..3 (1 = the original medium): deeper
      colour and more veiling of the window. */
  smokeOpacity: number;
  /** Vertical smoke extent multiplier 1..1.8 (1 = the original medium); the
      rock distribution is unchanged. */
  smokeThickness: number;
  /** Debris rock population multiplier, integer 1..8; buffers and cull work
      scale with it. */
  rockPopulation: number;
  playing: boolean;
  beaming: boolean;
  redshift: boolean;
  starDens: number;
  /** Strength 0.25..4 of the integrated starlight of unresolved stars in the
      window; resolved star brightness is unchanged. */
  windowStarlight: number;
  /** Filter width 0.5..2 for unresolved window starlight; resolved star
      sizes are unchanged. */
  starFilterWidth: number;
  galBright: number;
  galTilt: number;
  nebDens: number;
  nebSize: number;
  /** Baked nebula count 0..10; changing it re-rolls the random sky. */
  nebCount: number;
  /** 0 = auto, else internal render scale as a percent of native (1..100) */
  quality: number;
  /* Capture menu preferences. Captures render the canvas as laid out on the
     page, in device pixels times captureScale (clamped to device limits),
     supersampled per frame. */
  captureScale: number;
  photoSamples: number;
  clipSeconds: number;
  clipFps: number;
  clipSamples: number;
  fov: number;
  /** Temporal antialiasing/history integration; false also uses centered ray samples. */
  taa: boolean;
  bloom: number;
  exposure: number;
  fpsCap: number;
  autoOrbit: boolean;
}

export interface SimStats {
  gpuFrameMs?: number;
  gpuMarchMs?: number;
  /** Completed GPU frames per second — submissions are capped at two in
      flight, so this cannot exceed what the GPU actually finished. */
  fps: number;
  /** 95th-percentile frame interval in ms over the stats window — pacing
      spikes (refresh-cycle judder, GC, thermal dips) that a mean fps hides. */
  p95Ms: number;
  simW: number;
  simH: number;
  /** current internal resolution scale */
  resScale: number;
}

/** Diffuse HDR cubemap edge. Compact stars are reconstructed at native output
    resolution, so larger cubes only oversample the intentionally low-frequency
    galaxy/nebula field while multiplying memory and bake cost. */
export const SKY_N = 2048;
export const ACCUM_MAX = 64;
