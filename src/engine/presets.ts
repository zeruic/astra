import type { SimParams } from './types';

export interface Preset {
  id: string;
  label: string;
  sub: string;
  view: { yawDeg: number; pitchDeg: number; dist: number };
  p: Partial<SimParams>;
}

export const PRESETS: Preset[] = [
  /* Presets describe the physical scenario (spin, disk, environment) — the
     spacetime is always full Kerr. Mass is deliberately absent: the tracer
     is scale-free in r_g, so mass never changed a pixel (Gargantua is
     canonically 1e8 M☉, M87* 6.5e9 M☉ — prose facts, not parameters). */
  {
    id: 'eternal', label: 'Eternal', sub: 'maximal extension',
    view: { yawDeg: -29, pitchDeg: 4.7, dist: 13 },
    /* The Gargantua scene on the eternal, maximally extended Kerr solution:
       captured rays continue through both horizons, so the shadow is a
       window onto the previous universe (via the white hole) with the
       antiverse showing through the ring near the spin axis. Conjectural by
       construction — a real inner horizon is destroyed by mass inflation —
       which is why it is its own preset and the astrophysical ones keep a
       black shadow. Topology-overlay knobs are deliberately not pinned here
       so tuning them keeps the preset highlighted. */
    p: {
      spin: 0.98, charge: 0, extension: true,
      diskOut: 15, diskH: 0.055, diskTemp: 5600,
      diskBright: 1.15, diskSpeed: 0.55, beaming: true, redshift: true,
      starDens: 0.8, galBright: 0.75, galTilt: 14, nebDens: 1.4, nebSize: 2, nebCount: 3,
      fov: 55, bloom: 0.7, exposure: 1.05, playing: true,
    },
  },
  {
    id: 'garg', label: 'Gargantua', sub: 'Interstellar',
    view: { yawDeg: -29, pitchDeg: 4.7, dist: 13 },
    /* Faithfulness notes (film): near-extremal spin — Thorne's tidal-force
       constraint puts a/M at 1−1.3e-14; we pin the production tracer limit
       0.98 (the near-horizon layer turns coordinate-stiff beyond it). The
       near-equatorial camera and thin warm disk match the film. 5600 K is
       the film's artistic grade — a real 1e8 M☉ thin disk would peak in
       UV. One deliberate deviation: the film muted Doppler beaming so the
       disk reads symmetric; we keep beaming on (site-wide default) because
       the asymmetry IS the physics.  diskSpeed is a time-lapse rate, not a
       velocity: transfer effects use the exact Kerr orbital frequencies
       regardless (real-time ISCO period at 1e8 M☉ is ~2.6 h — invisible). */
    p: {
      spin: 0.98, charge: 0, extension: false,
      diskOut: 15, diskH: 0.055, diskTemp: 5600,
      diskBright: 1.15, diskSpeed: 0.55, beaming: true, redshift: true,
      starDens: 0.8, galBright: 0.75, galTilt: 14, nebDens: 1.4, nebSize: 2, nebCount: 3,
      fov: 55, bloom: 0.7, exposure: 1.05, playing: true,
    },
  },
  {
    id: 'm87', label: 'M87*', sub: 'EHT · 2019',
    /* Faithfulness notes (EHT I–VI, 2019): the jet axis sits ~17° off the
       line of sight, i.e. the flow is viewed nearly face-on — pitch 72°
       (not the old 24° edge-on view), which produces the ring-with-
       southern-crescent morphology of the April 2019 image, the crescent
       being forward-beamed clockwise motion. Spin is unconstrained by EHT
       2019 alone; jet-power arguments favor high prograde spin, 0.9 is the
       standard reference model. The emitting region is a geometrically
       thick RIAF: h/r 0.15 is our slider's practical ceiling (real flows
       reach ~0.3), with a compact outer edge — EHT emission is dominated
       by r ≲ 10 r_g, not a wide Novikov–Thorne sheet. 9500 K stands in
       for optically thin synchrotron plasma (Te ~ 1e10 K, colorless in
       blackbody terms) — hotter/bluer than Gargantua conveys the regime. */
    view: { yawDeg: 40, pitchDeg: 72, dist: 26 },
    p: {
      spin: 0.9, charge: 0, extension: false,
      diskOut: 16, diskH: 0.15, diskTemp: 9500,
      diskBright: 1.0, diskSpeed: 0.7, beaming: true, redshift: true,
      starDens: 1.0, galBright: 0.9, galTilt: 32, nebDens: 0.65, nebSize: 0.85, nebCount: 3,
      fov: 60, bloom: 0.7, exposure: 1.0, playing: true,
    },
  },
];

export function activePreset(s: SimParams): string | null {
  for (const pr of PRESETS) {
    let ok = true;
    for (const k in pr.p) {
      const key = k as keyof SimParams;
      const b = pr.p[key];
      const av = s[key];
      if (typeof b === 'number' ? Math.abs((av as number) - b) > 1e-9 : av !== b) { ok = false; break; }
    }
    if (ok) return pr.id;
  }
  return null;
}
