/* Fixed tuning of the production renderer, kept in one place. These were
   live experiment knobs during the 2026 fidelity work (notes in
   docs/archive/fidelity-2026-09/); each value here is the one accepted. */

/* ——— material filtering (march uniform) ——— */
/** Noise mip LOD bias; negative keeps more fine structure. */
export const NOISE_LOD_BIAS = -1;
/** Strength of the crust coverage filter. */
export const CRUST_FILTER_STRENGTH = 1;
/** Distance (M) where stable distant sampling begins. */
export const STABLE_SAMPLING_DISTANCE = 24;
/** Transition width (M) of stable distant sampling. */
export const STABLE_SAMPLING_WIDTH = 16;
/** Distance (M) where noise footprint filtering begins. */
export const NOISE_FILTER_DISTANCE = 24;
/** Transition width (M) of noise footprint filtering. */
export const NOISE_FILTER_WIDTH = 12;
/** Multiplier on the volumetric material step. */
export const MATERIAL_STEP_SCALE = 1.25;

/* ——— per-pixel refresh and history ——— */
/** Eighths of the pixels re-marched per frame while parked. */
export const PARKED_REFRESH_EIGHTHS = 1;
/** Eighths of the pixels re-marched per frame while moving. */
export const MOVING_REFRESH_EIGHTHS = 1;
/** Zoom speed response: higher values reach a full refresh at slower zooms. */
export const ZOOM_RESPONSE = 1;
/** Stretch threshold above which a ray counts as critical and is retraced exactly. */
export const CRITICAL_RAY_STRETCH = 64;
/** The same threshold while the lens map is fixed on screen (parked, or
    orbiting at constant height and distance): effectively off. Stretched
    pixels then rely on reprojection and its rejection tests. Costs 0.36 dB
    in the window region for about 10 ms a frame at native 75%. */
export const LENS_FIXED_RAY_STRETCH = 1e30;
/** Largest orbit step per frame (radians) still treated as a fixed lens map.
    Auto-orbit is 0.0005 at 60 frames per second; at 0.02 the skipped
    repairs cost 0.8 dB in the window region instead of 0.4. */
export const LENS_FIXED_MAX_YAW_STEP = 0.005;
/** Largest orbit step per frame (radians) at which the idle refresh
    applies: 1/32 of the pixels re-marched per frame instead of 1/8 while the
    lens map is fixed. Auto-orbit is 0.0005 at 60 frames per second, so this
    holds down to 15; faster orbits lose more to the longer staleness. */
export const IDLE_REFRESH_MAX_YAW_STEP = 0.002;
/** Pixel tile edge used to group repair work spatially. */
export const REPAIR_TILE_SIZE = 16;
/** Strength of Keplerian advection of the history. */
export const ADVECTION_SCALE = 1;
/** History search radius (px) of the world-point reprojection. */
export const HISTORY_SEARCH_RADIUS = 4;
/** World-point rejection tolerance of the reprojection. */
export const WORLD_REJECTION_TOLERANCE = 0.04;
/** The same while the user moves the camera (a drag, a pinch, the wheel and
    the coast after them; the auto-scale governor's MOVING regime). Of the
    470,000 pixels a drag frame re-traced at 3024×1890 scale 0.4, 73% failed
    this test: the estimate of the point a pixel sees, moved with its
    neighbour, misses in the medium, whose representative depth jumps between
    neighbours; a wider or longer search did not help (343,000 to 300,000).
    Measured 2026-11-27, scale 0.33 on 3024×1890, a frame's GPU time at 0.04
    → 0.16: orbit 0.02 rad/frame 14.6 → 12.6 ms, 0.05 rad 18.4 → 14.7, orbit
    with pitch 23.3 → 21.2, pan 13.9 → 12.3; zoom re-traces every pixel
    either way. PSNR against converged stills (quality.mjs, 960×540): orbit
    −0.06 dB, fast orbit −0.48, pan −1.02, pitch −0.59. Idle frames keep the
    strict test. */
export const MOVING_WORLD_REJECTION_TOLERANCE = 0.16;
/** Transmission difference that rejects a history sample. */
export const TRANSMISSION_REJECTION = 0.15;
/** The same while the lens map is fixed on screen. Saves about 0.5 ms a
    frame at native 75% for 0.04 to 0.09 dB; under pan the looser test
    costs 0.25 dB, so other motions keep the strict one. */
export const LENS_FIXED_TRANSMISSION_REJECTION = 0.3;
/** Matching weight a history neighbourhood needs to be used. */
export const DONOR_SUPPORT = 0.75;
/** Iterations of the bilinear world-point solver. */
export const REPROJECTION_ITERATIONS = 1;

/* ——— debris ——— */
/** Minimum projected rock half-size (px). */
export const MIN_ROCK_HALF_SIZE = 0.85;
