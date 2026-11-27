#!/usr/bin/env node
/* Kerr-Newman maximal-extension ray prototype (binary64, Node, no deps).

   PURPOSE: de-risk the design before any shader work. Traces the exact
   production camera (static observer in ingoing Cartesian Kerr-Schild
   coordinates, same pinhole convention as geodesic.ts) but continues every
   ray through the outer horizon r+, the inner (Cauchy) horizon r-, the ring
   disk r=0 into the negative-r antiverse, radial turning points in the
   inner region, back out through white-hole regions into further universes.

   FORMULATION: Carter-separated null geodesics in Mino time lambda:
     dr/dl   = +-sqrt(R(r)),  R = P^2 - Delta*K,  P = E(r^2+a^2) - aL
     du/dl   = +-sqrt(U(u)),  u = cos(theta), U = (1-u^2)(Q + a^2E^2u^2) - L^2u^2
     d2r/dl2 = R'(r)/2,  d2u/dl2 = U'(u)/2   (polynomials: no horizon terms,
                                              no turning-point sign logic)
   Azimuth is carried in a horizon-regular chart phi~ = phi + c*a*r*(r),
   r*(r) = ln|(r-r+)/(r-r-)|/(r+ - r-), with the chart selector
   c in {+1,-1} (Kerr-star vs star-Kerr of O'Neill). Using dr/dl^2 = R the
   BL rate a*P/Delta + (dr/dl)*c*a/Delta rewrites, without any cancellation, as
     dphi~/dl = a*K/(P - c*dr/dl) + L/(1-u^2) - aE,
   whose denominator vanishes only where Delta*K = 0, i.e. only at a horizon
   crossed in the WRONG chart. A horizon at r+- is crossed regularly iff
   c = -sign(P(r+-))*sign(dr/dl) there; that requirement changes only at
   radial turning points (sign of dr/dl) and where P changes sign (region II
   only, at r_P = sqrt(aL/E - a^2)). The integrator therefore keeps c fixed
   inside every RK4 step (smooth right-hand side, genuine 4th order) and
   switches charts only at step boundaries, adding the exact conversion
   (c_new - c_old)*a*r*(r_boundary). Steps are shortened so that no single
   step contains both a turning point and a horizon crossing, and a step
   that would cross r_P is landed on r_P first. r*(+-inf) = 0, so the final
   phi~ is the sky azimuth in the terminal region.

   Charged (Kerr-Newman) neutral photons use the same separated form with
   Delta = r^2 - 2r + a^2 + q^2 (M = 1).

   Usage: node scripts/extension-prototype.mjs [--w=640 --h=360 --a=0.98 --q=0
            --yaw=-29 --pitch=4.7 --dist=13 --fov=55 --delta=0.05 --project=1
            --out=path/prefix --sweep=0]
*/
import { writeFileSync } from 'node:fs';
import { deflateSync } from 'node:zlib';

const argv = Object.fromEntries(process.argv.slice(2).map((s) => {
  const m = s.match(/^--([^=]+)(?:=(.*))?$/);
  return m ? [m[1], m[2] ?? '1'] : [s, '1'];
}));
const num = (k, d) => (argv[k] !== undefined ? Number(argv[k]) : d);
const W = num('w', 640), H = num('h', 360);
const a = num('a', 0.98), q = num('q', 0);
const yaw = num('yaw', -29) * Math.PI / 180, pitch = num('pitch', 4.7) * Math.PI / 180;
const dist = num('dist', 13), fov = num('fov', 55);
const DELTA = num('delta', 0.05);
const PROJECT = num('project', 1) !== 0;
const RFAR = num('rfar', 4000);
const MAXSTEPS = num('maxsteps', 40000);
const DISK_OUT = num('diskout', 15);
const OUT = argv.out ?? 'extension-preview';
const SWEEP = num('sweep', 0) !== 0;
const FAR = num('far', 0);
// Window rays stop the Mino integration at |r| >= CUT (level >= 1) and finish
// with TAILSTEPS RK4 steps in w = 1/|r| — the production tail. CUT >= RFAR
// disables the tail (leading-order remainder only, the reference behaviour).
const CUT = num('cut', 32);
const TAILSTEPS = num('tailsteps', 2);
// Adaptive Dormand-Prince 5(4) stepping with local error control instead of
// the displacement rule: --dopri=1 --tol=1e-7 (rtol = atol scale = tol).
const DOPRI = num('dopri', 0) !== 0;
const TOL = num('tol', 1e-7);

/* ---------------- spacetime constants (M = 1) ---------------- */
const a2 = a * a, q2 = q * q;
const disc = 1 - a2 - q2;
if (!(disc > 0)) throw new Error(`need a^2+q^2 < 1 (got ${a2 + q2})`);
const rPlus = 1 + Math.sqrt(disc), rMinus = 1 - Math.sqrt(disc);
const Delta = (r) => r * r - 2 * r + a2 + q2;
const rstar = (r) => (Math.log(Math.abs(r - rPlus)) - Math.log(Math.abs(r - rMinus))) / (rPlus - rMinus);
const isco = (s) => {
  const z1 = 1 + Math.cbrt(1 - s * s) * (Math.cbrt(1 + s) + Math.cbrt(1 - s));
  const z2 = Math.sqrt(3 * s * s + z1 * z1);
  return 3 + z2 - Math.sqrt((3 - z1) * (3 + z1 + 2 * z2));
};
const DISK_IN = isco(a);
const photonOrbit = a === 0 ? 3 : 2 * (1 + Math.cos((2 / 3) * Math.acos(-a)));
const R_CAP = rPlus + 0.9 * (photonOrbit - rPlus);   // production capture classifier

/* ---------------- Kerr-Schild camera frame (port of observer.ts) ---------------- */
const ksr = ([x, y, z]) => {
  const b = x * x + y * y + z * z - a2;
  return Math.sqrt(Math.max(0.5 * (b + Math.sqrt(b * b + 4 * a2 * z * z)), 1e-300));
};
const ksPhi = ([x, y], r) => Math.atan2(r * y - a * x, r * x + a * y);
const ksL = (X, r) => {
  const [x, y, z] = X; const Q = r * r + a2;
  return [1, (r * x + a * y) / Q, (r * y - a * x) / Q, z / r];
};
const ksF = ([, , z], r) => { const r2 = r * r; return (2 * r - q2) * r2 / (r2 * r2 + a2 * z * z); };
const metric = (X) => {
  const r = ksr(X), l = ksL(X, r), f = ksF(X, r), g = new Float64Array(16);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) g[i * 4 + j] = (i === j ? (i === 0 ? -1 : 1) : 0) + f * l[i] * l[j];
  return g;
};
const inverseMetric = (X) => {
  const r = ksr(X), l = ksL(X, r), f = ksF(X, r), g = new Float64Array(16);
  l[0] = -1;
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) g[i * 4 + j] = (i === j ? (i === 0 ? -1 : 1) : 0) - f * l[i] * l[j];
  return g;
};
const mdot = (g, u, v) => { let s = 0; for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) s += u[i] * g[i * 4 + j] * v[j]; return s; };
const apply = (g, v) => { const o = [0, 0, 0, 0]; for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) o[i] += g[i * 4 + j] * v[j]; return o; };
const norm3 = (v) => { const l = Math.hypot(...v); return v.map((c) => c / l); };
const cross3 = (p, r) => [p[1] * r[2] - p[2] * r[1], p[2] * r[0] - p[0] * r[2], p[0] * r[1] - p[1] * r[0]];

function cameraBasis() {
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const pos = [dist * cp * Math.cos(yaw), dist * cp * Math.sin(yaw), dist * sp];
  if (Math.abs(pos[2]) < 0.02) pos[2] = 0.02;
  const fwd = norm3([-pos[0], -pos[1], -pos[2]]);
  const right = norm3(cross3(fwd, [0, 0, 1]));
  const up = cross3(right, fwd);
  return { pos, right, up, fwd };
}
function staticFrame(pos, axes) {
  const g = metric(pos);
  if (!(-g[0] > 0)) throw new Error('camera inside ergoregion');
  const observer = [1 / Math.sqrt(-g[0]), 0, 0, 0];
  const gs = (seed, prev) => {
    const v = [0, ...seed];
    for (let pass = 0; pass < 2; pass++) {
      const s = mdot(g, observer, v); for (let i = 0; i < 4; i++) v[i] += s * observer[i];
      for (const b of prev) { const t = mdot(g, b, v); for (let i = 0; i < 4; i++) v[i] -= t * b[i]; }
    }
    const inv = 1 / Math.sqrt(mdot(g, v, v));
    for (let i = 0; i < 4; i++) v[i] *= inv;
    if (v[1] * seed[0] + v[2] * seed[1] + v[3] * seed[2] < 0) for (let i = 0; i < 4; i++) v[i] *= -1;
    return v;
  };
  const right = gs(axes.right, []);
  const up = gs(axes.up, [right]);
  let forward = gs(axes.fwd, [right, up]);
  const hand = cross3(right.slice(1), up.slice(1));
  if (hand[0] * forward[1] + hand[1] * forward[2] + hand[2] * forward[3] > 0) forward = forward.map((c) => -c);
  return { cov: { o: apply(g, observer), r: apply(g, right), u: apply(g, up), f: apply(g, forward) } };
}

/* ---------------- the extension tracer ---------------- */
const solveH = (v, acc, lim) => (acc < 1e-14 ? lim / Math.max(v, 1e-14) : (-v + Math.sqrt(v * v + 2 * acc * lim)) / acc);
const sgn = (x) => (x < 0 ? -1 : 1);

function trace(X, p, opt = {}) {
  const delta = opt.delta ?? DELTA, project = opt.project ?? PROJECT;
  const r0 = ksr(X), z = X[2];
  const u0 = z / r0, s2 = Math.max(1 - u0 * u0, 1e-300), s0 = Math.sqrt(s2);
  const E = -p[0], L = X[0] * p[2] - X[1] * p[1];
  const pth = (u0 / s0) * (X[0] * p[1] + X[1] * p[2]) - r0 * s0 * p[3];
  const Qc = pth * pth + u0 * u0 * (L * L / s2 - a2 * E * E);
  const K = Qc + (L - a * E) * (L - a * E);
  const P = (r) => E * (r * r + a2) - a * L;
  const Rf = (r) => { const pp = P(r); return pp * pp - Delta(r) * K; };
  const Rd2 = (r) => 2 * E * r * P(r) - (r - 1) * K;
  const cU2 = a2 * E * E - Qc - L * L;
  const Uf = (u) => (1 - u * u) * (Qc + a2 * E * E * u * u) - L * L * u * u;
  const Ud2 = (u) => cU2 * u - 2 * a2 * E * E * u * u * u;
  // horizon-regular azimuth rate for a FIXED chart c (smooth along the ray)
  const phiRate = (r, u, rpv, cc) => a * K / (P(r) - cc * rpv) + L / Math.max(1 - u * u, 1e-14) - a * E;
  // forward contravariant velocity → signs of dr/dl, du/dl
  const v = apply(inverseMetric(X), p);
  const r2 = r0 * r0, D = r2 * r2 + a2 * z * z;
  const rdot = r0 * (r2 * (X[0] * v[1] + X[1] * v[2]) + (r2 + a2) * z * v[3]) / D;
  const udot = (v[3] * r0 - z * rdot) / r2;
  const Sig0 = r2 + a2 * u0 * u0;
  const cons = {
    r: Math.abs(Math.abs(Sig0 * rdot) - Math.sqrt(Math.max(Rf(r0), 0))) / Math.max(Math.abs(Sig0 * rdot), 1e-9),
    u: Math.abs(Math.abs(Sig0 * udot) - Math.sqrt(Math.max(Uf(u0), 0))) / Math.max(Math.abs(Sig0 * udot), 1e-6),
  };
  let r = r0, u = u0;
  let rp = sgn(rdot) * Math.sqrt(Math.max(Rf(r0), 0));
  let up = sgn(udot) * Math.sqrt(Math.max(Uf(u0), 0));
  let pSign = sgn(P(r0));
  let c = -pSign * sgn(rp);
  let phi = ksPhi(X, r0) + (c - 1) * a * rstar(r0);
  const rP2 = a * L / E - a2;              // P = 0 at r = +sqrt(rP2) (region II only)
  const rP = rP2 > 0 ? Math.sqrt(rP2) : NaN;

  const res = {
    fate: 'LOST', level: 0, inward: 0, branch: 0, anti: 0, sigMin: Infinity,
    steps: 0, stepsInterior: 0, stepsExit: 0, stepsExit32: 0, ergoOuter: 0, ergoInner: 0, ctc: false,
    diskHits: [], dir: null, E, L, Qc, K, cons, driftR: 0, driftU: 0,
    winding: 0, pFlips: 0, pFlipGap: Infinity, turns: 0, retries: 0,
  };
  const deriv = (s) => [s[1], Rd2(s[0]), s[3], Ud2(s[2]), phiRate(s[0], s[2], s[1], c)];
  const rk4 = (s, h) => {
    const k1 = deriv(s);
    const s2 = s.map((x, i) => x + 0.5 * h * k1[i]); const k2 = deriv(s2);
    const s3 = s.map((x, i) => x + 0.5 * h * k2[i]); const k3 = deriv(s3);
    const s4 = s.map((x, i) => x + h * k3[i]); const k4 = deriv(s4);
    return s.map((x, i) => x + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
  };
  // Dormand-Prince 5(4): returns the 5th-order state and the scaled error norm.
  const dopri = (s, h) => {
    const ax = (base, coefs, ks) => base.map((x, i) => x + h * coefs.reduce((acc, cf, j) => acc + cf * ks[j][i], 0));
    const k1 = deriv(s);
    const k2 = deriv(ax(s, [1 / 5], [k1]));
    const k3 = deriv(ax(s, [3 / 40, 9 / 40], [k1, k2]));
    const k4 = deriv(ax(s, [44 / 45, -56 / 15, 32 / 9], [k1, k2, k3]));
    const k5 = deriv(ax(s, [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729], [k1, k2, k3, k4]));
    const k6 = deriv(ax(s, [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656], [k1, k2, k3, k4, k5]));
    const y5 = ax(s, [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84], [k1, k2, k3, k4, k5, k6]);
    const k7 = deriv(y5);
    const errV = ax(s.map(() => 0), [71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40], [k1, k2, k3, k4, k5, k6, k7]);
    const scale = [1, E, 1, E, 1];
    let err = 0;
    for (let i = 0; i < 5; i++) {
      const sc = tol * (scale[i] + Math.max(Math.abs(s[i]), Math.abs(y5[i])));
      err += (errV[i] / sc) ** 2;
    }
    return { y: y5, err: Math.sqrt(err / 5) };
  };
  const tol = opt.tol ?? TOL;
  const useDopri = opt.dopri ?? DOPRI;
  // production values (extension.ts): growth 2.5, safety 0.85, first step 0.01
  const growth = opt.growth ?? 2.5, safety = opt.safety ?? 0.85;
  let hAdapt = -(opt.h0 ?? 1e-2);
  const cut = opt.cut ?? CUT, tailSteps = opt.tailSteps ?? TAILSTEPS;
  for (;;) {
    if (res.steps++ > MAXSTEPS) { res.fate = 'LOST'; break; }
    if (Math.abs(r) >= cut && res.level >= 1 && cut < RFAR) {
      // production tail: (u, u', phi~) as functions of w = 1/|r| from w0 to 0,
      // d/dw = (forward rate)/sqrt(G), G(w) = w^4 R(sgn/w) → E^2 at w = 0
      const sgnR = r > 0 ? 1 : -1;
      const tailDeriv = (w, st) => {
        const rr = sgnR / Math.max(w, 1e-12);
        const pw = E * (1 + a2 * w * w) - a * L * w * w;
        const G = Math.max(pw * pw - (w * w - 2 * sgnR * w * w * w + (a2 + q2) * w ** 4) * K, 1e-14);
        const invG = 1 / Math.sqrt(G);
        const rpw = -sgnR * Math.sqrt(G) / (w * w);
        return [st[1] * invG, Ud2(st[0]) * invG, phiRate(rr, st[0], rpw, c) * invG];
      };
      let w = 1 / Math.abs(r); let st = [u, up, phi];
      const dw = -w / tailSteps;
      for (let k = 0; k < tailSteps; k++) {
        const k1 = tailDeriv(w, st);
        const k2 = tailDeriv(w + 0.5 * dw, st.map((x, i) => x + 0.5 * dw * k1[i]));
        const k3 = tailDeriv(w + 0.5 * dw, st.map((x, i) => x + 0.5 * dw * k2[i]));
        const k4 = tailDeriv(Math.max(w + dw, 1e-9), st.map((x, i) => x + dw * k3[i]));
        st = st.map((x, i) => x + dw / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
        w += dw;
      }
      const uf = Math.max(-1, Math.min(1, st[0])), sf = Math.sqrt(1 - uf * uf);
      res.fate = r > 0 ? 'UNI' : 'ANTI';
      res.dir = [sf * Math.cos(st[2]), sf * Math.sin(st[2]), uf];
      break;
    }
    if (r > RFAR || r < -RFAR) {
      // leading-order remainder to infinity: ds = int dr/sqrt(R) ~ 1/(E|r|);
      // backward flow (h < 0): the state moves against the forward rates
      const ds = 1 / (E * Math.abs(r));
      phi -= phiRate(r, u, rp, c) * ds; u -= up * ds;
      u = Math.max(-1, Math.min(1, u));
      res.fate = r > 0 ? (res.level === 0 ? 'OUR' : 'UNI') : 'ANTI';
      const st = Math.sqrt(1 - u * u);
      res.dir = [st * Math.cos(phi), st * Math.sin(phi), u];
      break;
    }
    const Sig = r * r + a2 * u * u;
    if (Sig < res.sigMin) res.sigMin = Sig;
    if (Sig < 1e-10) { res.fate = 'RING'; break; }
    if (Math.abs(r) < R_CAP) res.stepsInterior++;
    else if (res.level > 0) { res.stepsExit++; if (Math.abs(r) < 32) res.stepsExit32++; }
    // step control: bounded displacement per component
    const ar = Math.abs(r);
    // far-field steps may grow faster than the production exterior rule: the
    // polynomial RHS is smooth there and the ray is nearly straight
    const drLim = delta * Math.max(1, ar * (0.4 + ar / (ar + 3)) / 0.7 * (1 + (opt.far ?? FAR) * Math.max(0, ar - 8) / (ar + 8)));
    const hr = solveH(Math.abs(rp), Math.abs(Rd2(r)), drLim);
    const hu = solveH(Math.abs(up), Math.abs(Ud2(u)), delta * 0.6);
    const hp = 2 * delta / Math.max(Math.abs(phiRate(r, u, rp, c)), 1e-12);
    let h = -Math.min(hr, hu, hp);
    if (useDopri) {
      // error control picks the step; the displacement rule (10x coarser)
      // only caps it so event detection stays sane
      const hCap = -Math.min(hr, hu, hp) * 10;
      h = Math.max(hCap, Math.min(hAdapt, -1e-9));
    }
    let st, landed = false, errAcc = 0;
    for (let attempt = 0; attempt < 16; attempt++) {
      if (useDopri) {
        const out = dopri([r, rp, u, up, phi], h);
        st = out.y; errAcc = out.err;
        if (out.err > 1) { h *= Math.max(0.2, safety * Math.pow(out.err, -0.2)); res.retries++; continue; }
      } else {
        st = rk4([r, rp, u, up, phi], h);
      }
      const rn = st[0], rpn = st[1];
      const crossed = (r - rPlus) * (rn - rPlus) < 0 || (r - rMinus) * (rn - rMinus) < 0;
      // never let one step hold both a turning point and a horizon crossing:
      // the chart that is regular at the crossing is decided by the sign of
      // dr/dl there, which is only known once the turning point is behind us
      if (crossed && sgn(rpn) !== sgn(rp)) { h *= 0.5; res.retries++; continue; }
      // land on r_P when P would change sign inside the step
      if (!landed && P(rn) !== 0 && sgn(P(rn)) !== pSign && !Number.isNaN(rP)) {
        const frac = (rP - r) / (rn - r);
        if (Number.isFinite(frac) && frac > 1e-9 && frac < 1) { h *= frac; landed = true; res.retries++; continue; }
      }
      break;
    }
    if (useDopri) hAdapt = h * Math.min(growth, Math.max(0.2, safety * Math.pow(Math.max(errAcc, 1e-10), -0.2)));
    const [rn, rpn0, un, upn0] = st; let phiN = st[4]; let rpn = rpn0, upn = upn0;
    // events on this step
    if ((r - rPlus) * (rn - rPlus) < 0) { if (rn < r) res.inward++; else res.level++; }
    if ((r - rMinus) * (rn - rMinus) < 0 && rn < r && res.branch === 0) res.branch = sgn(P(rMinus));
    if (r * rn < 0) res.anti++;
    const G0 = Delta(r) - a2 * (1 - u * u), G1 = Delta(rn) - a2 * (1 - un * un);
    if (G0 * G1 < 0) { const rm = 0.5 * (r + rn); if (rm > rPlus) res.ergoOuter++; else if (rm < rMinus) res.ergoInner++; }
    if ((rn * rn + a2) ** 2 < Delta(rn) * a2 * (1 - un * un)) res.ctc = true;
    if (res.inward === 0 && u * un < 0) {
      const rc = r + (rn - r) * (u / (u - un));
      if (rc >= DISK_IN && rc <= DISK_OUT) res.diskHits.push(rc);
    }
    // chart switch at the step boundary: c must equal -sign(P)*sign(dr/dl)
    // before the next horizon crossing. Both inputs may have changed here.
    if (landed || (P(rn) !== 0 && sgn(P(rn)) !== pSign)) {
      pSign = -pSign; res.pFlips++;
      if (!Number.isNaN(rP)) res.pFlipGap = Math.min(res.pFlipGap, Math.abs(rP - rMinus), Math.abs(rP - rPlus));
    }
    if (sgn(rpn) !== sgn(rp)) res.turns++;
    const cNew = -pSign * sgn(rpn);
    if (cNew !== c) {
      const conv = (cNew - c) * a * rstar(rn);
      if (Number.isFinite(conv)) phiN += conv;
      c = cNew;
    }
    res.winding += Math.abs(phiN - phi);
    // drift monitor and optional projection onto the exact speed
    const RR = Rf(rn), UU = Uf(un);
    if (RR > 0) { res.driftR = Math.max(res.driftR, Math.abs(rpn * rpn - RR) / Math.max(RR, 1e-12)); if (project) rpn = sgn(rpn) * Math.sqrt(RR); }
    if (UU > 0) { res.driftU = Math.max(res.driftU, Math.abs(upn * upn - UU) / Math.max(UU, 1e-12)); if (project) upn = sgn(upn) * Math.sqrt(UU); }
    r = rn; rp = rpn; u = un; up = upn; phi = phiN;
  }
  return res;
}

/* ---------------- independent arbiter: Cartesian Kerr-Schild Hamiltonian ----------------
   A port of the production exterior tracer's equations (geodesic.ts
   derivAtRadius): no polar chart, no horizon tricks, valid outside r+ only.
   Fixed-step RK4 with tiny steps; the escape direction is the tangent at
   4000 r_g (remaining deflection ~1e-6). Used to decide which angular
   formulation is right for rays passing over the spin axis. */
function traceKS(X0, p0) {
  const E = -p0[0];
  const deriv = (x, p) => {
    const r = ksr(x), r2 = r * r, r3 = r * r2, D = r2 * r2 + a2 * x[2] * x[2] + 1e-30;
    const gr = [r3 * x[0] / D, r3 * x[1] / D, r * (r2 + a2) * x[2] / D];
    const f = (2 * r3 - q2 * r2) / D;
    const gD = [4 * r3 * gr[0], 4 * r3 * gr[1], 4 * r3 * gr[2] + 2 * a2 * x[2]];
    const gf = gr.map((g, i) => ((6 * r2 - 2 * q2 * r) / D) * g - f * gD[i] / D);
    const Q = r2 + a2;
    const k = [(r * x[0] + a * x[1]) / Q, (r * x[1] - a * x[0]) / Q, x[2] / r];
    const s = E + k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
    const tq = 2 * r / Q;
    const pk = [
      p[0] * ((gr[0] * x[0] + r) / Q - k[0] * tq * gr[0]) + p[1] * ((gr[0] * x[1] - a) / Q - k[1] * tq * gr[0]) + p[2] * (-x[2] * gr[0] / r2),
      p[0] * ((gr[1] * x[0] + a) / Q - k[0] * tq * gr[1]) + p[1] * ((gr[1] * x[1] + r) / Q - k[1] * tq * gr[1]) + p[2] * (-x[2] * gr[1] / r2),
      p[0] * ((gr[2] * x[0]) / Q - k[0] * tq * gr[2]) + p[1] * ((gr[2] * x[1]) / Q - k[1] * tq * gr[2]) + p[2] * (1 / r - x[2] * gr[2] / r2),
    ];
    return { dx: [p[0] - f * s * k[0], p[1] - f * s * k[1], p[2] - f * s * k[2]], dp: gf.map((g, i) => 0.5 * s * s * g + f * s * pk[i]) };
  };
  let x = [...X0.slice(0, 3)], p = [p0[1], p0[2], p0[3]];
  let minSin2 = 1, steps = 0;
  for (; steps < 400000; steps++) {
    const r = ksr(x);
    if (r < rPlus * 1.02) return { fate: 'CAPTURED', minSin2, steps };
    if (r > 4000) break;
    const dl = -Math.min(0.004 * r * (0.4 + r / (r + 3)), 0.5);   // backward flow, fine steps
    const k1 = deriv(x, p);
    const k2 = deriv(x.map((v, i) => v + 0.5 * dl * k1.dx[i]), p.map((v, i) => v + 0.5 * dl * k1.dp[i]));
    const k3 = deriv(x.map((v, i) => v + 0.5 * dl * k2.dx[i]), p.map((v, i) => v + 0.5 * dl * k2.dp[i]));
    const k4 = deriv(x.map((v, i) => v + dl * k3.dx[i]), p.map((v, i) => v + dl * k3.dp[i]));
    x = x.map((v, i) => v + dl / 6 * (k1.dx[i] + 2 * k2.dx[i] + 2 * k3.dx[i] + k4.dx[i]));
    p = p.map((v, i) => v + dl / 6 * (k1.dp[i] + 2 * k2.dp[i] + 2 * k3.dp[i] + k4.dp[i]));
    const rr = ksr(x); const u = x[2] / rr; minSin2 = Math.min(minSin2, 1 - u * u);
  }
  const d = deriv(x, p).dx; const l = Math.hypot(...d);
  return { fate: 'OUR', dir: [-d[0] / l, -d[1] / l, -d[2] / l], minSin2, steps };
}

/* ---------------- pole-free angular formulation ----------------
   The (u, phi~) chart is singular on the spin axis: dphi/dl carries L/sin^2
   theta, which cancels catastrophically in f32 for rays passing over a pole
   (every ray from a near-polar camera). Split the azimuth as
   phi~ = psi + phi_m: psi' = rad(r) - aE collects the r-dependent, horizon
   regular part (and the chart conversions), while the remaining theta/phi_m
   motion is exactly a unit-mass particle on the unit sphere in the potential
   V = -a^2E^2 m_z^2/2 with angular momentum L about z:
     m'' = a^2E^2 m_z (z^ - m_z m) - |m'|^2 m,  |m'|^2 = Qc + L^2 + a^2E^2 m_z^2.
   Smooth everywhere. Sky direction = R_z(psi) m. */
function traceVec(X, p, opt = {}) {
  const tol = opt.tol ?? TOL, cut = opt.cut ?? CUT, tailSteps = opt.tailSteps ?? TAILSTEPS;
  const growth = opt.growth ?? 2.5, safety = opt.safety ?? 0.85;
  const r0 = ksr(X), z = X[2];
  const u0 = z / r0, s2 = Math.max(1 - u0 * u0, 1e-300), s0 = Math.sqrt(s2);
  const E = -p[0], L = X[0] * p[2] - X[1] * p[1];
  const pth = (u0 / s0) * (X[0] * p[1] + X[1] * p[2]) - r0 * s0 * p[3];
  const Qc = pth * pth + u0 * u0 * (L * L / s2 - a2 * E * E);
  const K = Qc + (L - a * E) * (L - a * E);
  const P = (r) => E * (r * r + a2) - a * L;
  const Rf = (r) => { const pp = P(r); return pp * pp - Delta(r) * K; };
  const Rd2 = (r) => 2 * E * r * P(r) - (r - 1) * K;
  const speed2 = (mz) => Qc + L * L + a2 * E * E * mz * mz;
  const rad = (r, rp, cc) => a * K / (P(r) - cc * rp);
  // forward velocities → initial signs
  const v = apply(inverseMetric(X), p);
  const r2 = r0 * r0, D = r2 * r2 + a2 * z * z;
  const rdot = r0 * (r2 * (X[0] * v[1] + X[1] * v[2]) + (r2 + a2) * z * v[3]) / D;
  const udot = (v[3] * r0 - z * rdot) / r2;
  const Theta0 = Math.max(Qc - u0 * u0 * (L * L / s2 - a2 * E * E), 0);
  const thp0 = -sgn(udot) * Math.sqrt(Theta0);         // dtheta/dl (forward)
  let r = r0, rp = sgn(rdot) * Math.sqrt(Math.max(Rf(r0), 0));
  let m = [s0, 0, u0];                                  // phi_m = 0 at start
  let mp = [thp0 * u0, L / s0, -thp0 * s0];
  let pSign = sgn(P(r0));
  let c = -pSign * sgn(rp);
  let psi = ksPhi(X, r0) + (c - 1) * a * rstar(r0);
  const rP2 = a * L / E - a2;
  const rP = rP2 > 0 ? Math.sqrt(rP2) : NaN;
  const res = {
    fate: 'LOST', level: 0, inward: 0, branch: 0, anti: 0, sigMin: Infinity,
    steps: 0, stepsInterior: 0, stepsExit: 0, stepsExit32: 0, ergoOuter: 0, ergoInner: 0, ctc: false,
    diskHits: [], dir: null, E, L, Qc, K, cons: { r: 0, u: 0 }, driftR: 0, driftU: 0,
    winding: 0, pFlips: 0, pFlipGap: Infinity, turns: 0, retries: 0, lDrift: 0,
  };
  // Independent Schwarzschild capture criterion for an incoming observer
  // outside the photon sphere. A numerical bounce at r=0 is not an extension.
  if (a2 + q2 === 0 && r0 > 3 && rp > 0 && K/(E*E) < 27) {
    res.fate = 'RING'; res.sigMin = 0; return res;
  }
  // state vector: [r, rp, mx, my, mz, mpx, mpy, mpz, psi]
  const deriv = (s) => {
    const mz = s[4], sp2 = speed2(mz);
    const fz = a2 * E * E * mz;
    return [s[1], Rd2(s[0]),
      s[5], s[6], s[7],
      fz * (0 - mz * s[2]) - sp2 * s[2], fz * (0 - mz * s[3]) - sp2 * s[3], fz * (1 - mz * mz) - sp2 * mz,
      rad(s[0], s[1], c) - a * E];
  };
  const dopri = (s, h) => {
    const ax = (base, coefs, ks) => base.map((x, i) => x + h * coefs.reduce((acc, cf, j) => acc + cf * ks[j][i], 0));
    const k1 = deriv(s);
    const k2 = deriv(ax(s, [1 / 5], [k1]));
    const k3 = deriv(ax(s, [3 / 40, 9 / 40], [k1, k2]));
    const k4 = deriv(ax(s, [44 / 45, -56 / 15, 32 / 9], [k1, k2, k3]));
    const k5 = deriv(ax(s, [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729], [k1, k2, k3, k4]));
    const k6 = deriv(ax(s, [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656], [k1, k2, k3, k4, k5]));
    const y5 = ax(s, [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84], [k1, k2, k3, k4, k5, k6]);
    const k7 = deriv(y5);
    const errV = ax(s.map(() => 0), [71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40], [k1, k2, k3, k4, k5, k6, k7]);
    const scale = [1, E, 1, 1, 1, E, E, E, 1];
    let err = 0;
    for (let i = 0; i < 9; i++) { const sc = tol * (scale[i] + Math.max(Math.abs(s[i]), Math.abs(y5[i]))); err += (errV[i] / sc) ** 2; }
    return { y: y5, err: Math.sqrt(err / 9) };
  };
  let hAdapt = -(opt.h0 ?? 1e-2);
  const tailDir = () => [m[0] * Math.cos(psi) - m[1] * Math.sin(psi), m[0] * Math.sin(psi) + m[1] * Math.cos(psi), m[2]];
  for (;;) {
    if (res.steps++ > MAXSTEPS) { res.fate = 'LOST'; break; }
    if (Math.abs(r) >= cut && res.level >= 1) {
      const sgnR = r > 0 ? 1 : -1;
      const tailDeriv = (w, st) => {
        const rr = sgnR / Math.max(w, 1e-12);
        const pw = E * (1 + a2 * w * w) - a * L * w * w;
        const G = Math.max(pw * pw - (w * w - 2 * sgnR * w * w * w + (a2 + q2) * w ** 4) * K, 1e-14);
        const invG = 1 / Math.sqrt(G);
        const rpw = -sgnR * Math.sqrt(G) / (w * w);
        const d = deriv([rr, rpw, ...st]);
        return d.slice(2).map((x) => x * invG);
      };
      let w = 1 / Math.abs(r); let st = [...m, ...mp, psi];
      const dw = -w / tailSteps;
      for (let k = 0; k < tailSteps; k++) {
        const k1 = tailDeriv(w, st);
        const k2 = tailDeriv(w + 0.5 * dw, st.map((x, i) => x + 0.5 * dw * k1[i]));
        const k3 = tailDeriv(w + 0.5 * dw, st.map((x, i) => x + 0.5 * dw * k2[i]));
        const k4 = tailDeriv(Math.max(w + dw, 1e-9), st.map((x, i) => x + dw * k3[i]));
        st = st.map((x, i) => x + dw / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
        w += dw;
      }
      m = st.slice(0, 3); const ml = Math.hypot(...m); m = m.map((x) => x / ml); psi = st[6];
      res.fate = r > 0 ? 'UNI' : 'ANTI';
      res.dir = tailDir();
      break;
    }
    if (r > RFAR || r < -RFAR) {
      // leading-order remainder to infinity, as in trace(): ds = 1/(E|r|)
      const ds = 1 / (E * Math.abs(r));
      const d = deriv([r, rp, ...m, ...mp, psi]);
      m = m.map((v, i) => v - d[2 + i] * ds); const ml = Math.hypot(...m); m = m.map((v) => v / ml);
      psi -= d[8] * ds;
      res.fate = r > 0 ? (res.level === 0 ? 'OUR' : 'UNI') : 'ANTI'; res.dir = tailDir(); break;
    }
    const u = m[2];
    const Sig = r * r + a2 * u * u;
    if (Sig < res.sigMin) res.sigMin = Sig;
    if (Sig < 1e-10) { res.fate = 'RING'; break; }
    if (Math.abs(r) < R_CAP) res.stepsInterior++;
    else if (res.level > 0) { res.stepsExit++; if (Math.abs(r) < 32) res.stepsExit32++; }
    // step cap from the displacement rule at a coarse scale
    const ar = Math.abs(r);
    const drLim = 0.3 * Math.max(1, ar * (0.4 + ar / (ar + 3)) / 0.7);
    const hr = solveH(Math.abs(rp), Math.abs(Rd2(r)), drLim);
    const hm = 0.3 / Math.max(Math.sqrt(speed2(u)), 1e-9);
    const hCap = -Math.min(hr, hm);
    let h = Math.max(hCap, Math.min(hAdapt, -1e-9));
    const s0v = [r, rp, ...m, ...mp, psi];
    let st, landed = false, errAcc = 0;
    for (let attempt = 0; attempt < 16; attempt++) {
      const out = dopri(s0v, h);
      st = out.y; errAcc = out.err;
      if (out.err > 1) { h *= Math.max(0.2, safety * Math.pow(out.err, -0.2)); res.retries++; continue; }
      const rn = st[0], rpn = st[1];
      const crossed = (r - rPlus) * (rn - rPlus) < 0 || (r - rMinus) * (rn - rMinus) < 0;
      if (crossed && sgn(rpn) !== sgn(rp)) { h *= 0.5; res.retries++; continue; }
      if (!landed && P(rn) !== 0 && sgn(P(rn)) !== pSign && !Number.isNaN(rP)) {
        const frac = (rP - r) / (rn - r);
        if (Number.isFinite(frac) && frac > 1e-9 && frac < 1) { h *= frac; landed = true; res.retries++; continue; }
      }
      break;
    }
    hAdapt = h * Math.min(growth, Math.max(0.2, safety * Math.pow(Math.max(errAcc, 1e-10), -0.2)));
    const rn = st[0]; let rpn = st[1]; const un = st[4]; let psiN = st[8];
    if ((r - rPlus) * (rn - rPlus) < 0) { if (rn < r) res.inward++; else res.level++; }
    if ((r - rMinus) * (rn - rMinus) < 0 && rn < r && res.branch === 0) res.branch = sgn(P(rMinus));
    if (r * rn < 0) res.anti++;
    const G0 = Delta(r) - a2 * (1 - u * u), G1 = Delta(rn) - a2 * (1 - un * un);
    if (G0 * G1 < 0) { const rm = 0.5 * (r + rn); if (rm > rPlus) res.ergoOuter++; else if (rm < rMinus) res.ergoInner++; }
    if ((rn * rn + a2) ** 2 < Delta(rn) * a2 * (1 - un * un)) res.ctc = true;
    if (res.inward === 0 && u * un < 0) { const rc = r + (rn - r) * (u / (u - un)); if (rc >= DISK_IN && rc <= DISK_OUT) res.diskHits.push(rc); }
    if (landed || (P(rn) !== 0 && sgn(P(rn)) !== pSign)) { pSign = -pSign; res.pFlips++; if (!Number.isNaN(rP)) res.pFlipGap = Math.min(res.pFlipGap, Math.abs(rP - rMinus), Math.abs(rP - rPlus)); }
    if (sgn(rpn) !== sgn(rp)) res.turns++;
    const cNew = -pSign * sgn(rpn);
    if (cNew !== c) { const conv = (cNew - c) * a * rstar(rn); if (Number.isFinite(conv)) psiN += conv; c = cNew; }
    res.winding += Math.abs(psiN - psi);
    // projections: exact radial speed, unit m, tangential mp at the exact angular speed
    const RR = Rf(rn);
    if (RR > 0) { res.driftR = Math.max(res.driftR, Math.abs(rpn * rpn - RR) / Math.max(RR, 1e-12)); rpn = sgn(rpn) * Math.sqrt(RR); }
    let mn = st.slice(2, 5); const ml = Math.hypot(...mn); mn = mn.map((x) => x / ml);
    let mpn = st.slice(5, 8); const dotp = mpn[0] * mn[0] + mpn[1] * mn[1] + mpn[2] * mn[2];
    mpn = mpn.map((x, i) => x - dotp * mn[i]);
    const sp = Math.hypot(...mpn), spx = Math.sqrt(Math.max(speed2(mn[2]), 0));
    res.driftU = Math.max(res.driftU, Math.abs(sp * sp - spx * spx) / Math.max(spx * spx, 1e-12));
    if (sp > 1e-12) mpn = mpn.map((x) => x * spx / sp);
    res.lDrift = Math.max(res.lDrift, Math.abs((mn[0] * mpn[1] - mn[1] * mpn[0]) - L));
    r = rn; rp = rpn; m = mn; mp = mpn; psi = psiN;
  }
  return res;
}

/* ---------------- preview shading ---------------- */
const checker = (d, deg) => {
  const th = Math.acos(Math.max(-1, Math.min(1, d[2]))), ph = Math.atan2(d[1], d[0]) + Math.PI;
  const k = Math.PI / 180 * deg;
  return (Math.floor(th / k) + Math.floor(ph / k)) & 1;
};
const gridLine = (d, deg, w) => {
  const th = Math.acos(Math.max(-1, Math.min(1, d[2]))), ph = Math.atan2(d[1], d[0]) + Math.PI;
  const k = Math.PI / 180 * deg;
  const ft = Math.abs(th / k - Math.round(th / k)) * k, fp = Math.abs(ph / k - Math.round(ph / k)) * k * Math.max(Math.sin(th), 0.05);
  return Math.min(ft, fp) < w ? 1 : 0;
};
const hash = (d) => { const s = Math.sin(d[0] * 127.1 + d[1] * 311.7 + d[2] * 74.7) * 43758.5453; return s - Math.floor(s); };
function shade(res) {
  let col;
  const d = res.dir;
  switch (res.fate) {
    case 'OUR': {
      const base = 0.035, line = gridLine(d, 15, 0.004);
      const star = hash(d.map((c) => Math.round(c * 400) / 400)) > 0.997 ? 0.6 : 0;
      col = [base + 0.30 * line + star, base + 0.30 * line + star, base + 0.06 + 0.30 * line + star];
      // axis markers: +z (spin axis) green, +x red, +y blue
      const mark = (ax, rgb) => { if (d[0] * ax[0] + d[1] * ax[1] + d[2] * ax[2] > Math.cos(0.06)) col = rgb; };
      mark([0, 0, 1], [0.2, 0.9, 0.2]); mark([1, 0, 0], [0.9, 0.2, 0.2]); mark([0, 1, 0], [0.2, 0.4, 1.0]);
      break;
    }
    case 'UNI': {
      const k = checker(d, 15);
      col = res.level === 1
        ? (k ? [0.05, 0.55, 0.65] : [0.02, 0.22, 0.32])
        : (k ? [0.75, 0.70, 0.10] : [0.35, 0.32, 0.03]);
      break;
    }
    case 'ANTI': {
      const k = checker(d, 15);
      col = res.inward === 1
        ? (k ? [0.75, 0.12, 0.18] : [0.32, 0.04, 0.08])
        : (k ? [0.70, 0.15, 0.65] : [0.30, 0.05, 0.28]);
      break;
    }
    case 'RING': col = [1, 1, 1]; break;
    default: col = [0, 0.35, 0];
  }
  if (res.diskHits.length) col = col.map((c, i) => c * 0.4 + [1.0, 0.55, 0.15][i] * 0.6);
  if (DIAG && res.inward > 0) {
    // diagnostic overlay: III_R branch rays magenta-tinted, high winding brightened
    if (res.branch < 0) col = [0.6 + 0.4 * col[0], 0.2 * col[1], 0.6 + 0.4 * col[2]];
    const w = Math.min(1, res.winding / 40);
    col = col.map((c) => c * (1 - 0.5 * w) + 0.5 * w);
  }
  return col;
}
const DIAG = num('diag', 0) !== 0;

/* ---------------- PNG writer ---------------- */
const crcTable = new Int32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; return c; });
const crc32 = (buf) => { let c = -1; for (const b of buf) c = crcTable[(c ^ b) & 255] ^ (c >>> 8); return (c ^ -1) >>> 0; };
function writePng(path, w, h, rgb) {
  const chunk = (type, data) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
    return Buffer.concat([len, td, crc]);
  };
  const raw = Buffer.alloc((3 * w + 1) * h);
  for (let y = 0; y < h; y++) { raw[y * (3 * w + 1)] = 0; rgb.copy(raw, y * (3 * w + 1) + 1, y * 3 * w, (y + 1) * 3 * w); }
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2;
  writeFileSync(path, Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw, { level: 6 })), chunk('IEND', Buffer.alloc(0)),
  ]));
}

/* ---------------- main ---------------- */
const cam = cameraBasis();
const frame = staticFrame(cam.pos, cam);
const tanHF = Math.tan(fov * Math.PI / 360);
const rayCovector = (i, j, w, h) => {
  const nx = ((i + 0.5) / w * 2 - 1) * (w / h) * tanHF, ny = (1 - (j + 0.5) / h * 2) * tanHF;
  const n = norm3([nx, ny, 1]);
  const { o, r, u, f } = frame.cov;
  return o.map((c, k) => c - n[0] * r[k] - n[1] * u[k] - n[2] * f[k]);
};
const pct = (arr, p) => { if (!arr.length) return NaN; const s = [...arr].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const fmt = (x, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const mean = (arr) => arr.reduce((x, y) => x + y, 0) / Math.max(arr.length, 1);
const amax = (arr) => arr.reduce((m, v) => (v > m ? v : m), 0);

if (argv.raydump) {
  const stride = num('stride', 24), rows=[];
  for(let y=Math.floor(stride/2);y<H;y+=stride)for(let x=Math.floor(stride/2);x<W;x+=stride){
    const r=traceVec(cam.pos,rayCovector(x,y,W,H),{tol:num('reftol',1e-9),cut:32,tailSteps:8});
    rows.push({x,y,dir:r.dir,fate:r.fate,level:r.level,steps:r.steps,winding:r.winding});
  }
  writeFileSync(argv.raydump,JSON.stringify({width:W,height:H,a,q,yaw,pitch,dist,fov,rows},null,2));
  console.log(`Wrote ${rows.length} binary64 geodesic references to ${argv.raydump}`);
  process.exit(0);
}

console.log(`Kerr-Newman extension prototype: a=${a} q=${q} r+=${fmt(rPlus, 4)} r-=${fmt(rMinus, 4)} rCap=${fmt(R_CAP, 4)} ISCO=${fmt(DISK_IN, 3)}`);
console.log(`camera dist=${dist} pitch=${(pitch * 180 / Math.PI).toFixed(1)}deg yaw=${(yaw * 180 / Math.PI).toFixed(1)}deg fov=${fov} image ${W}x${H} delta=${DELTA} project=${PROJECT}`);

if (argv.arbiter) {
  // --arbiter=x@y0:y1:step — exterior rays: old chart vs pole-free vector vs Cartesian KS
  const m = argv.arbiter.match(/^(\d+)@(\d+):(\d+):(\d+)$/);
  const [x, y0, y1, dy] = m.slice(1).map(Number);
  const ang = (d1, d2) => (d1 && d2 ? Math.acos(Math.max(-1, Math.min(1, d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]))).toExponential(1) : '-');
  for (let y = y0; y <= y1; y += dy) {
    const p = rayCovector(x, y, W, H);
    const ks = traceKS(cam.pos, p);
    if (ks.fate !== 'OUR') { console.log(`y=${y} KS ${ks.fate}`); continue; }
    const old = trace(cam.pos, p, { delta: 0.004, project: true, cut: RFAR });
    const oldD = trace(cam.pos, p, { dopri: true, tol: 1e-7, cut: RFAR });
    const vec = traceVec(cam.pos, p, { tol: 1e-7, cut: RFAR });
    console.log(`y=${y} minSin2=${ks.minSin2.toExponential(2)} L/E=${(old.L / old.E).toFixed(4)} | old RK4 vs KS ${ang(old.dir, ks.dir)} | old DOPRI vs KS ${ang(oldD.dir, ks.dir)} | vec vs KS ${ang(vec.dir, ks.dir)} | fates ${old.fate}/${vec.fate}`);
  }
  process.exit(0);
}

if (argv.probe) {
  // --probe=x0:x1:step@y  — per-ray diagnostics along one screen row
  const m = argv.probe.match(/^(\d+):(\d+):(\d+)@(\d+)$/);
  const [x0, x1, dx, y] = m.slice(1).map(Number);
  for (let x = x0; x <= x1; x += dx) {
    const p = rayCovector(x, y, W, H);
    const res = trace(cam.pos, p, { dopri: true, tol: 1e-6, cut: 12, tailSteps: 3 });
    const vec = traceVec(cam.pos, p, { tol: num('probetol', 1e-6), cut: num('probecut', 12), tailSteps: num('probetail', 3) });
    const ref = trace(cam.pos, p, { delta: 0.004, project: true, cut: RFAR });
    const ang = (d1, d2) => (d1 && d2 ? Math.acos(Math.max(-1, Math.min(1, d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]))).toExponential(1) : '-');
    const Pm = (res.E * (rMinus * rMinus + a2) - a * res.L) / res.E;
    const ref2 = trace(cam.pos, p, { delta: 0.0015, project: true, cut: RFAR });
    const az = (d) => (d ? Math.atan2(d[1], d[0]).toFixed(6) : '-');
    const fz = (d) => (d ? d[2].toFixed(7) : '-');
    console.log(`x=${x} L/E=${(res.L / res.E).toFixed(4)} P(r-)/E=${Pm.toFixed(4)} Qc/E2=${(res.Qc / (res.E * res.E)).toFixed(3)} | uphi: ${res.fate} steps=${res.steps} err=${ang(res.dir, ref.dir)} | vec: ${vec.fate} steps=${vec.steps} err=${ang(vec.dir, ref.dir)} | ref vs ref2(δ.0015)=${ang(ref.dir, ref2.dir)} | z: ref ${fz(ref.dir)} vec ${fz(vec.dir)} | az: ref ${az(ref.dir)} uphi ${az(res.dir)} vec ${az(vec.dir)}`);
  }
  process.exit(0);
}

if (SWEEP) {
  // accuracy/cost sweep on window rays: reference delta 0.004, compare fates + directions
  const coarse = [];
  for (let j = 0; j < H; j += 4) for (let i = 0; i < W; i += 4) {
    const p = rayCovector(i, j, W, H);
    const res = trace(cam.pos, p, { delta: 0.1 });
    if (res.inward > 0) coarse.push([i, j]);
  }
  const pick = coarse.filter((_, k) => k % Math.max(1, Math.floor(coarse.length / 300)) === 0);
  console.log(`sweep: ${pick.length} window rays`);
  const refs = pick.map(([i, j]) => trace(cam.pos, rayCovector(i, j, W, H), { delta: 0.004, project: true, cut: RFAR }));
  const windRef = refs.map((r) => r.winding);
  console.log(`reference winding |dphi| over the whole path: p50 ${fmt(pct(windRef, 0.5), 2)} p90 ${fmt(pct(windRef, 0.9), 2)} max ${fmt(amax(windRef), 2)} rad; rays with a P sign flip: ${refs.filter((r) => r.pFlips > 0).length}`);
  const configs = [
    { d: 0.03, cut: 12, tail: 3, far: 0 },
    { d: 0.03, cut: 12, tail: 3, far: 0, dopri: true, tol: 1e-6, growth: 4, safety: 0.9, h0: 1e-3 },
    { d: 0.03, cut: 12, tail: 3, far: 0, dopri: true, tol: 1e-6, growth: 2.5, safety: 0.85, h0: 1e-2 },
    { d: 0.03, cut: 12, tail: 3, far: 0, dopri: true, tol: 1e-6, growth: 3, safety: 0.8, h0: 2e-2 },
    { d: 0.03, cut: 12, tail: 3, far: 0, dopri: true, tol: 3e-7, growth: 2.5, safety: 0.85, h0: 1e-2 },
    { d: 0.03, cut: 12, tail: 3, far: 0, dopri: true, tol: 1e-7, growth: 2.5, safety: 0.85, h0: 1e-2 },
  ].map((c) => ({ ...c, project: true }));
  for (const { d, project, far, cut, tail, dopri: dp, tol, growth, safety, h0 } of configs) {
    const errs = [], errsQuiet = [], steps = [], sInt = [], sExit = [], sExit32 = [], retries = []; let fateMismatch = 0; const worst = [];
    pick.forEach(([i, j], k) => {
      const res = trace(cam.pos, rayCovector(i, j, W, H), { delta: d, project, far, cut, tailSteps: tail, dopri: !!dp, tol, growth, safety, h0 });
      retries.push(res.retries);
      steps.push(res.steps); sInt.push(res.stepsInterior); sExit.push(res.stepsExit); sExit32.push(res.stepsExit32);
      const ref = refs[k];
      if (res.fate !== ref.fate || res.level !== ref.level) { fateMismatch++; return; }
      if (res.dir && ref.dir) {
        const e = Math.acos(Math.max(-1, Math.min(1, res.dir[0] * ref.dir[0] + res.dir[1] * ref.dir[1] + res.dir[2] * ref.dir[2])));
        errs.push(e);
        // "quiet" rays: modest total winding and no chart switch within 0.02 of a horizon
        if (ref.winding < 4 * Math.PI && ref.pFlipGap > 0.02) errsQuiet.push(e);
        worst.push({ e, winding: ref.winding, pFlips: ref.pFlips, gap: ref.pFlipGap, turns: ref.turns, branch: ref.branch, i, j });
      }
    });
    worst.sort((x, y) => y.e - x.e);
    console.log(`${dp ? `DOPRI tol=${tol} growth=${growth} safety=${safety} h0=${h0}` : `RK4 delta=${d}`} cut=${cut} tail=${tail} far=${far} project=${project ? 1 : 0}: steps mean=${fmt(mean(steps), 1)} p95=${pct(steps, 0.95)} retries mean=${fmt(mean(retries), 1)} | interior mean=${fmt(mean(sInt), 1)} exit(to 32) mean=${fmt(mean(sExit32), 1)} exit(to ${RFAR}) mean=${fmt(mean(sExit), 1)}`
      + ` | dir err rad p50=${pct(errs, 0.5).toExponential(2)} p90=${pct(errs, 0.9).toExponential(2)} p99=${pct(errs, 0.99).toExponential(2)} | quiet rays (${errsQuiet.length}): p50=${pct(errsQuiet, 0.5).toExponential(2)} p99=${pct(errsQuiet, 0.99).toExponential(2)} max=${amax(errsQuiet).toExponential(2)} | fate mismatches ${fateMismatch}`);
    if (project && !dp) console.log('   worst 4:', worst.slice(0, 4).map((w) => `err ${w.e.toExponential(1)} wind ${w.winding.toFixed(1)} pFlips ${w.pFlips} gap ${Number.isFinite(w.gap) ? w.gap.toExponential(1) : '-'} turns ${w.turns} branch ${w.branch} px(${w.i},${w.j})`).join(' ; '));
  }
  process.exit(0);
}

const rgb = Buffer.alloc(W * H * 3);
const tally = {}; const stepsWin = [], stepsInt = [], stepsExit = [], stepsExit32 = [], stepsOur = [], sigMins = [], levels = {};
let branchR = 0, windowN = 0, ctcN = 0, ergoIn = 0, consMax = 0, driftMax = 0, retries = 0;
const t0 = Date.now();
for (let j = 0; j < H; j++) {
  for (let i = 0; i < W; i++) {
    const res = trace(cam.pos, rayCovector(i, j, W, H));
    const key = res.fate + (res.fate === 'UNI' ? res.level : res.fate === 'ANTI' ? res.inward : '');
    tally[key] = (tally[key] ?? 0) + 1;
    consMax = Math.max(consMax, res.cons.r, res.cons.u);
    driftMax = Math.max(driftMax, res.driftR, res.driftU);
    retries += res.retries;
    if (res.inward > 0) {
      windowN++; stepsWin.push(res.steps); stepsInt.push(res.stepsInterior); stepsExit.push(res.stepsExit); stepsExit32.push(res.stepsExit32);
      sigMins.push(res.sigMin); if (res.branch < 0) branchR++; if (res.ctc) ctcN++; if (res.ergoInner) ergoIn++;
      levels[res.level] = (levels[res.level] ?? 0) + 1;
    } else stepsOur.push(res.steps);
    const col = shade(res);
    const o = (j * W + i) * 3;
    rgb[o] = Math.round(Math.min(1, col[0]) * 255); rgb[o + 1] = Math.round(Math.min(1, col[1]) * 255); rgb[o + 2] = Math.round(Math.min(1, col[2]) * 255);
  }
}
const dt = (Date.now() - t0) / 1000;
writePng(`${OUT}.png`, W, H, rgb);
const total = W * H;
console.log(`traced ${total} rays in ${dt.toFixed(1)}s; constants consistency max rel err ${consMax.toExponential(2)}; max speed drift ${driftMax.toExponential(2)}; step retries ${retries}`);
console.log('fates:', Object.entries(tally).sort().map(([k, v]) => `${k}=${(100 * v / total).toFixed(2)}%`).join('  '));
console.log(`window (entered r+): ${(100 * windowN / total).toFixed(2)}% of pixels; branch III_R ${(100 * branchR / Math.max(windowN, 1)).toFixed(1)}%; inner-ergo crossers ${(100 * ergoIn / Math.max(windowN, 1)).toFixed(1)}%; CTC-region visitors ${(100 * ctcN / Math.max(windowN, 1)).toFixed(2)}%`);
console.log('emergence level histogram:', Object.entries(levels).map(([k, v]) => `L${k}=${(100 * v / Math.max(windowN, 1)).toFixed(2)}%`).join(' '));
console.log(`steps window rays: mean ${fmt(mean(stepsWin), 1)} p50 ${pct(stepsWin, 0.5)} p95 ${pct(stepsWin, 0.95)} max ${amax(stepsWin)} | interior (|r|<rCap) mean ${fmt(mean(stepsInt), 1)} p95 ${pct(stepsInt, 0.95)} | exit leg to 32 mean ${fmt(mean(stepsExit32), 1)} p95 ${pct(stepsExit32, 0.95)} | exit leg to ${RFAR} mean ${fmt(mean(stepsExit), 1)}`);
console.log(`steps our-sky rays (whole path to ${RFAR}): mean ${fmt(mean(stepsOur), 1)} p95 ${pct(stepsOur, 0.95)}`);
console.log(`Sigma_min over window rays: p1 ${pct(sigMins, 0.01)?.toExponential(2)} p10 ${pct(sigMins, 0.1)?.toExponential(2)} p50 ${pct(sigMins, 0.5)?.toExponential(2)}`);
console.log(`wrote ${OUT}.png`);
