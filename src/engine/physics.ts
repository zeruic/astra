/* Analytic Kerr-Newman quantities + display formatting.
   All radii in gravitational radii r_g = GM/c²; M = 1, G = c = 1. Spin a and
   charge q = Q/M are dimensionless; neutral photons feel the charge only
   through Δ = r² − 2r + a² + q². Every q = 0 branch below reproduces the
   former pure-Kerr closed forms exactly, so the astrophysical presets keep
   their pixels. */

/** One sub-extremality budget for spin and charge: a² + q² ≤ 0.98². The
    0.98 spin cap is the fixed-step tracer's near-horizon stiffness limit;
    charge shrinks the same horizon gap, so it shares the cap. */
export const SPIN_CHARGE_CAP = 0.98 * 0.98;
export const maxChargeFor = (a: number) => Math.sqrt(Math.max(0, SPIN_CHARGE_CAP - a * a));
export const maxSpinFor = (q: number) => Math.sqrt(Math.max(0, SPIN_CHARGE_CAP - q * q));

export const horizon = (a: number, q = 0) => 1 + Math.sqrt(Math.max(1 - a * a - q * q, 0));
export const innerHorizon = (a: number, q = 0) => 1 - Math.sqrt(Math.max(1 - a * a - q * q, 0));
/** Outer ergosurface radius on the equator (its widest point). */
export const ergoEquator = (q = 0) => 1 + Math.sqrt(Math.max(1 - q * q, 0));

/** Prograde equatorial circular photon orbit. Kerr: the classical closed
    form. Kerr-Newman: Newton on r² − 3r + 2q² + 2a√(r − q²) = 0 seeded from
    the Kerr value (the root shrinks with charge; the iteration is monotone). */
export const photonOrbit = (a: number, q = 0) => {
  const kerr = a === 0 ? 3 : 2 * (1 + Math.cos((2 / 3) * Math.acos(-a)));
  if (q === 0) return kerr;
  let r = kerr;
  for (let i = 0; i < 40; i++) {
    const s = Math.sqrt(Math.max(r - q * q, 1e-12));
    const f = r * r - 3 * r + 2 * q * q + 2 * a * s;
    const df = 2 * r - 3 + a / s;
    const step = f / df;
    r -= step;
    if (Math.abs(step) < 1e-13) break;
  }
  return r;
};

/** Prograde equatorial circular orbit from the equatorial Kerr-Newman
    metric (θ = π/2, Σ = r²): Ω from the geodesic condition, then the
    four-velocity normalization. Generic construction, used as the authority
    for the ISCO search and to validate the closed forms the shaders use
    (Ω = s/(r² + a s), u^t = (r² + a s)/(r √(r² − 3r + 2q² + 2a s)),
    s = √(r − q²); both agree with this to 1e-15). */
export function circularOrbit(r: number, a: number, q = 0) {
  const q2 = q * q, a2 = a * a, r2 = r * r, r3 = r2 * r;
  const gtt = -(r2 - 2 * r + q2) / r2;
  const gtp = -a * (2 * r - q2) / r2;
  const gpp = r2 + a2 + a2 * (2 * r - q2) / r2;
  const dgtt = -2 * (r - q2) / r3;
  const dgtp = 2 * a * (r - q2) / r3;
  const dgpp = 2 * r - 2 * a2 * (r - q2) / r3;
  const omega = (-dgtp + Math.sqrt(Math.max(dgtp * dgtp - dgtt * dgpp, 0))) / dgpp;
  const norm = -(gtt + 2 * gtp * omega + gpp * omega * omega);
  const ut = norm > 0 ? 1 / Math.sqrt(norm) : Infinity;
  return {
    omega,
    ut,
    energy: -(gtt + gtp * omega) * ut,
    angularMomentum: (gtp + gpp * omega) * ut,
  };
}

/** Keplerian angular velocity of prograde equatorial circular orbits. */
export const keplerOmega = (r: number, a: number, q = 0) => {
  const s = Math.sqrt(Math.max(r - q * q, 1e-9));
  return s / (r * r + a * s);
};

/** Prograde ISCO. Kerr keeps the Bardeen-Press-Teukolsky closed form;
    Kerr-Newman locates the minimum of the circular-orbit energy by
    bisection on dE/dr between the photon orbit and 12 r_g (E rises inward of
    the ISCO toward the photon orbit and outward toward 1). */
export function isco(a: number, q = 0): number {
  if (q === 0) {
    const z1 = 1 + Math.cbrt(1 - a * a) * (Math.cbrt(1 + a) + Math.cbrt(1 - a));
    const z2 = Math.sqrt(3 * a * a + z1 * z1);
    return 3 + z2 - Math.sqrt((3 - z1) * (3 + z1 + 2 * z2));
  }
  const dE = (r: number) => {
    const h = 1e-5 * r;
    return (circularOrbit(r + h, a, q).energy - circularOrbit(r - h, a, q).energy) / (2 * h);
  };
  let lo = photonOrbit(a, q) * 1.02, hi = 12;
  for (let i = 0; i < 70; i++) {
    const mid = 0.5 * (lo + hi);
    if (dE(mid) > 0) hi = mid; else lo = mid;
  }
  return 0.5 * (lo + hi);
}

/** Inner edge consumed by the transfer: the physical prograde ISCO. */
export const materialInnerRadius = (a: number, q = 0) => isco(a, q);

/** Exterior termination surface for the fixed-step realtime tracers.
    In ingoing Kerr-Schild coordinates, tracing a received photon backward is
    coordinate-stiff near the past horizon.  Every escaping null geodesic has
    a radial turning point outside the smallest (prograde) photon orbit, so a
    surface strictly between that orbit and r+ is a topology-safe capture
    classifier.  Keeping ten percent of the photon-orbit gap as margin avoids
    evaluating an RK stage in the stiff near-horizon layer, including at the
    production spin/charge cap. With the maximal extension on, this is also
    the hand-off surface to the Mino-time interior integrator. */
export const realtimeCaptureRadius = (a: number, q = 0) => {
  const magnitude = Math.abs(a);
  const rPlus = horizon(magnitude, q);
  const minimumPhotonOrbit = photonOrbit(magnitude, q);
  return rPlus + 0.9 * (minimumPhotonOrbit - rPlus);
};

/** ISCO orbital period in seconds for mass M (solar masses) */
export const iscoPeriod = (rIn: number, a: number, M: number) =>
  2 * Math.PI * (Math.pow(rIn, 1.5) + a) * 4.9255e-6 * M;

/** r_g in km for mass M (solar masses) */
export const rgKm = (M: number) => 1.4767 * M;

const SUP: Record<string, string> = {
  '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
  '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹', '-': '⁻',
};
export const sup = (n: number | string) =>
  String(n).split('').map((c) => SUP[c] ?? c).join('');

export function sci(v: number, dig?: number): string {
  if (!isFinite(v)) return '—';
  const e = Math.floor(Math.log10(Math.abs(v)));
  if (e >= -1 && e < 4) return v.toFixed(dig === undefined ? (e >= 2 ? 0 : 1) : dig);
  const m = v / Math.pow(10, e);
  return m.toFixed(1) + '×10' + sup(e);
}

export function fmtLen(km: number): string {
  const AU = 1.496e8;
  if (km >= 0.05 * AU) return sci(km / AU) + ' AU';
  return sci(km) + ' km';
}

export function fmtTime(s: number): string {
  if (s < 120) return sci(s) + ' s';
  if (s < 7200) return (s / 60).toFixed(1) + ' min';
  if (s < 172800) return (s / 3600).toFixed(1) + ' h';
  return (s / 86400).toFixed(1) + ' d';
}
