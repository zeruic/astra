/* Kerr-Newman maximal extension — Mino-time interior continuation.

   Rays that reach the capture surface are handed off here instead of ending
   black. The Carter-separated null geodesic is integrated in Mino time λ.

   RADIAL MOTION:  dr/dλ = ±√R,  R = P² − ΔK,  P = E(r²+a²) − aL,
                   Δ = r² − 2r + a² + q²,  d²r/dλ² = R′/2  (cubic: nothing
                   diverges at either horizon or at the ring).

   ANGULAR MOTION, pole-free. The Boyer-Lindquist chart is singular on the
   spin axis (dφ/dλ carries L/sin²θ, catastrophic in f32 for rays passing
   over a pole — every ray from a near-polar camera). Split the azimuth
   φ~ = ψ + φ_m: ψ collects the r-dependent, horizon-regular part

       dψ/dλ = aK/(P − c·dr/dλ) − aE

   (c ∈ {±1} selects O'Neill's Kerr-star / star-Kerr chart; with r′² = R this
   equals aP/Δ ± a·r′/Δ without cancellation and is finite at a horizon crossed
   in the right chart), while the remaining (θ, φ_m) motion is exactly a
   unit-mass particle on the unit sphere in the potential V = −½a²E²m_z²
   with angular momentum L about z:

       m″ = a²E² m_z (ẑ − m_z m) − |m′|² m,   |m′|² = Q + L² + a²E² m_z².

   Smooth everywhere; the sky direction is R_z(ψ)·m. Validated in
   scripts/extension-prototype.mjs against a Cartesian Kerr-Schild integration
   of exterior rays to 1e-7 rad, including rays skimming the axis.

   CHARTS: the right chart at a horizon crossing is c = −sign P · sign r′;
   that changes only at radial turning points and where P changes sign (block
   II only, at r_P = √(aL/E − a²)). c is held fixed inside every step and
   switched at step boundaries with the exact conversion (c_new − c_old)·a·r*(r),
   r* = ln|(r−r+)/(r−r−)|/(r+ − r−). A step never holds both a turning point
   and a horizon crossing (halved until it does not), and a step that would
   cross r_P lands on it first. r*(±∞) = 0, so the final ψ is exact.

   STEPPING: adaptive Dormand-Prince 5(4), local error tolerance U.extTol,
   speeds projected onto the exact potentials after every accepted step
   (without that the fates themselves go wrong). The interior stops at
   |r| = 12 (r > 0 after re-emergence, or r < 0 into the antiverse) and a
   3-step RK4 tail in w = 1/|r| carries the state to infinity.

   Terminal regions from an exterior camera (E > 0): 1 = the previous
   universe through the white hole, 2 = the antiverse through the ring
   (vortical rays, Q < 0), 3 = the ring itself, 4 = budget exhausted before
   entering. Rays whose winding diverges (the inner-horizon branch boundary
   P(r−) = 0) are physical singular lines: they keep a finite, clamped
   azimuth and a saturated winding so the sky lookup blurs to the mean.

   Design and measurements: docs/MAXIMAL_EXTENSION_DESIGN.md. Both this and
   the prototype step with negative Mino time: the state carries forward
   rates, the ray is followed into its past. */

export const EXTENSION_W = /* wgsl */ `
struct ExtC {
  E: f32, L: f32, K: f32, Qc: f32,
  a: f32, a2: f32, q2: f32, aE2: f32,
  rPlus: f32, rMinus: f32, rP: f32, tol: f32,
}
// state: a = (r, dr/dl, m.x, m.y), b = (m.z, m'.x, m'.y, m'.z), psi
struct ExtSt { a: vec4f, b: vec4f, psi: f32 }
struct ExtStep { s: ExtSt, err: f32 }
fn extSgn(x: f32) -> f32 { return select(1.0,-1.0,x < 0.0); }
fn extP(c: ExtC, r: f32) -> f32 { return c.E*(r*r+c.a2)-c.a*c.L; }
fn extDelta(c: ExtC, r: f32) -> f32 { return r*r-2.0*r+c.a2+c.q2; }
fn extR(c: ExtC, r: f32) -> f32 { let pp = extP(c,r); return pp*pp-extDelta(c,r)*c.K; }
fn extRd2(c: ExtC, r: f32) -> f32 { return 2.0*c.E*r*extP(c,r)-(r-1.0)*c.K; }
fn extSpeed2(c: ExtC, mz: f32) -> f32 { return c.Qc+c.L*c.L+c.aE2*mz*mz; }
fn extRstar(c: ExtC, r: f32) -> f32 {
  return (log(abs(r-c.rPlus))-log(abs(r-c.rMinus)))/(c.rPlus-c.rMinus);
}
// Horizon-regular azimuth rate. The clamp only bites on the physical singular
// lines (turning point on a horizon), where the azimuth is unresolvable anyway.
fn extRad(c: ExtC, r: f32, rp: f32, ch: f32) -> f32 {
  let den = extP(c,r)-ch*rp;
  return clamp(c.a*c.K/select(den,extSgn(den)*1e-9,abs(den) < 1e-9),-2e4*c.E,2e4*c.E);
}
fn extDeriv(c: ExtC, s: ExtSt, ch: f32) -> ExtSt {
  let mz = s.b.x;
  let m = vec3f(s.a.zw,mz);
  let fz = c.aE2*mz;
  let sp2 = extSpeed2(c,mz);
  let mpp = fz*(vec3f(0.0,0.0,1.0)-mz*m)-sp2*m;
  return ExtSt(vec4f(s.a.y,extRd2(c,s.a.x),s.b.yz),
               vec4f(s.b.w,mpp),
               extRad(c,s.a.x,s.a.y,ch)-c.a*c.E);
}
fn extAxpy(s: ExtSt, k: ExtSt, h: f32) -> ExtSt {
  return ExtSt(s.a+h*k.a,s.b+h*k.b,s.psi+h*k.psi);
}
/* Dormand-Prince 5(4) step with an embedded error estimate; k1 is supplied by
   the caller (a retried step restarts from the same state). err is the RMS
   of the component errors over tol·(scale + |y|); accept when err <= 1. */
fn extDopri(c: ExtC, s: ExtSt, h: f32, ch: f32, k1: ExtSt) -> ExtStep {
  let k2 = extDeriv(c,extAxpy(s,k1,0.2*h),ch);
  let k3 = extDeriv(c,extAxpy(extAxpy(s,k1,0.075*h),k2,0.225*h),ch);
  let k4 = extDeriv(c,extAxpy(extAxpy(extAxpy(s,k1,0.9777777778*h),k2,-3.7333333333*h),k3,3.5555555556*h),ch);
  let k5 = extDeriv(c,extAxpy(extAxpy(extAxpy(extAxpy(s,k1,2.9525986892*h),k2,-11.5958016736*h),k3,9.8228928517*h),k4,-0.2908093278*h),ch);
  let k6 = extDeriv(c,extAxpy(extAxpy(extAxpy(extAxpy(extAxpy(s,k1,2.8462752525*h),k2,-10.7575757576*h),k3,8.9064227178*h),k4,0.2784090909*h),k5,-0.2735313036*h),ch);
  let y = extAxpy(extAxpy(extAxpy(extAxpy(extAxpy(s,k1,0.0911458333*h),k3,0.4492362983*h),k4,0.6510416667*h),k5,-0.3223758834*h),k6,0.1309523810*h);
  let k7 = extDeriv(c,y,ch);
  let e = extAxpy(extAxpy(extAxpy(extAxpy(extAxpy(extAxpy(ExtSt(vec4f(0.0),vec4f(0.0),0.0),
    k1,0.0012326389*h),k3,-0.0042527703*h),k4,0.0369791667*h),k5,-0.0508637709*h),k6,0.0419047619*h),k7,-0.025*h);
  let scA = c.tol*(vec4f(1.0,c.E,1.0,1.0)+max(abs(s.a),abs(y.a)));
  let scB = c.tol*(vec4f(1.0,c.E,c.E,c.E)+max(abs(s.b),abs(y.b)));
  let scP = c.tol*(1.0+max(abs(s.psi),abs(y.psi)));
  let qa = e.a/scA; let qb = e.b/scB; let qp = e.psi/scP;
  return ExtStep(y,sqrt((dot(qa,qa)+dot(qb,qb)+qp*qp)/9.0));
}
// Largest step whose displacement v·h + ½·acc·h² stays under lim.
fn extSolveH(v: f32, acc: f32, lim: f32) -> f32 {
  if (acc < 1e-12) { return lim/max(v,1e-12); }
  return (-v+sqrt(v*v+2.0*acc*lim))/acc;
}
// Project the state back onto the exact constraints: |dr/dl| = sqrt(R), |m| = 1,
// m' tangential with |m'| = sqrt(Q + L^2 + a^2E^2 m_z^2).
fn extProject(c: ExtC, s0: ExtSt) -> ExtSt {
  var s = s0;
  let RR = extR(c,s.a.x);
  if (RR > 0.0) { s.a.y = extSgn(s.a.y)*sqrt(RR); }
  var m = vec3f(s.a.zw,s.b.x);
  m = m/max(length(m),1e-12);
  var mp = vec3f(s.b.yzw);
  mp -= dot(mp,m)*m;
  let sp = length(mp);
  let spx = sqrt(max(extSpeed2(c,m.z),0.0));
  if (sp > 1e-12) { mp *= spx/sp; }
  s.a = vec4f(s.a.xy,m.xy); s.b = vec4f(m.z,mp);
  return s;
}
/* ——— topology overlay: translucent wireframe shells ——— */
fn topoColor(kind: u32) -> vec3f {
  switch kind {
    case 0u: { return vec3f(1.0,0.42,0.12); }   // outer horizon
    case 1u: { return vec3f(0.55,0.30,1.0); }   // inner (Cauchy) horizon
    case 2u: { return vec3f(0.20,0.85,1.0); }   // outer ergosurface
    default: { return vec3f(0.35,1.0,0.45); }   // inner ergosurface
  }
}
fn topoGridLine(theta: f32, phi: f32) -> f32 {
  let k = 0.2617993878;   // 15 degrees
  let dt = abs(theta/k-round(theta/k))*k;
  let dp = abs(phi/k-round(phi/k))*k*max(sin(theta),0.05);
  return 1.0-smoothstep(0.0,0.012,min(dt,dp));
}
struct TopoAcc { rgb: vec3f, tr: vec3f }
fn topoShell(acc: TopoAcc, kind: u32, theta: f32, phi: f32, edge: f32) -> TopoAcc {
  let base = select(U.topoErgo,U.topoHorizon,kind < 2u);
  if (base <= 0.0) { return acc; }
  // Every window ray crosses each horizon twice, so a uniform fill would only
  // fog the window. The shells are drawn as wireframe cages: a faint fill,
  // grid lines, and a grazing-incidence limb carry the shape.
  let alpha = clamp(base*(0.12+U.topoGrid*topoGridLine(theta,phi)+U.topoEdge*edge),0.0,0.95);
  return TopoAcc(acc.rgb+acc.tr*topoColor(kind)*(alpha*0.5),acc.tr*(1.0-alpha));
}
/* Asymptotic tail from |r| = 12 to infinity in w = 1/|r|: the remaining Mino
   time and the angular increments are smooth ODEs on [0, w0] because
   G(w) = w⁴R(±1/w) → E² as w → 0. Three RK4 steps suffice (~1e-6 rad). */
fn extTailDeriv(c: ExtC, w: f32, sgnR: f32, st: ExtSt, ch: f32) -> ExtSt {
  let ww = max(w,1e-9);
  let r = sgnR/ww;
  let pw = c.E*(1.0+c.a2*w*w)-c.a*c.L*w*w;
  let G = max(pw*pw-(w*w-2.0*sgnR*w*w*w+(c.a2+c.q2)*w*w*w*w)*c.K,1e-12);
  let invG = inverseSqrt(G);
  let rp = -sgnR*sqrt(G)/(ww*ww);
  let d = extDeriv(c,ExtSt(vec4f(r,rp,st.a.zw),st.b,st.psi),ch);
  return ExtSt(vec4f(0.0,0.0,d.a.zw*invG),d.b*invG,d.psi*invG);
}
fn extDir(s: ExtSt) -> vec3f {
  let m = normalize(vec3f(s.a.zw,s.b.x));
  let cs = cos(s.psi); let sn = sin(s.psi);
  return vec3f(m.x*cs-m.y*sn,m.x*sn+m.y*cs,m.z);
}
fn extendRay(h: ptr<function, Hits>, x: vec3f, p: vec3f, E: f32) {
  var c: ExtC;
  c.a = U.a; c.a2 = U.a*U.a; c.q2 = U.q2; c.E = E; c.aE2 = c.a2*E*E; c.tol = U.extTol;
  let disc = max(1.0-c.a2-c.q2,1e-6);
  c.rPlus = 1.0+sqrt(disc); c.rMinus = 1.0-sqrt(disc);
  let rad = kerrRadiusState(x,c.a2); let r0 = rad.r;
  let u0 = clamp(x.z/r0,-1.0,1.0);
  let s2 = max(1.0-u0*u0,1e-8); let s0 = sqrt(s2);
  c.L = x.x*p.y-x.y*p.x;
  let pth = (u0/s0)*(x.x*p.x+x.y*p.y)-r0*s0*p.z;
  c.Qc = pth*pth+u0*u0*(c.L*c.L/s2-c.aE2);
  c.K = c.Qc+(c.L-c.a*E)*(c.L-c.a*E);
  let rP2 = c.a*c.L/E-c.a2;
  c.rP = select(-1.0,sqrt(max(rP2,0.0)),rP2 > 0.0);
  // Initial signs from the forward contravariant velocity; speeds are set
  // exactly from the potentials. m starts at azimuth 0: the whole initial
  // azimuth lives in psi.
  let dxF = derivAtRadius(x,p,E,c.a,c.a2,rad).dx;
  let r02 = r0*r0; let D = r02*r02+c.a2*x.z*x.z;
  let gr = vec3f(r02*r0*x.x,r02*r0*x.y,r0*(r02+c.a2)*x.z)/D;
  let rdot = dot(gr,dxF);
  let udot = (dxF.z*r0-x.z*rdot)/r02;
  let theta0 = max(c.Qc-u0*u0*(c.L*c.L/s2-c.aE2),0.0);
  let thp0 = -extSgn(udot)*sqrt(theta0);
  var s = ExtSt(vec4f(r0,extSgn(rdot)*sqrt(max(extR(c,r0),0.0)),s0,0.0),
                vec4f(u0,thp0*u0,c.L/s0,-thp0*s0),0.0);
  var pSign = extSgn(extP(c,r0));
  var ch = -pSign*extSgn(s.a.y);
  s.psi = kerrSchildPhi(x,r0,c.a)+(ch-1.0)*c.a*extRstar(c,r0);
  var level = 0u; var region = 4u;
  var sigMin = 1e30; var tAtSig = 1.0; var wind = 0.0;
  var acc = TopoAcc(vec3f(0.0),vec3f(1.0));
  var ctcDone = false; var terminated = false;
  let maxSteps = u32(U.extMaxSteps);
  var hAdapt = -0.01;
  for (var i = 0u; i < maxSteps; i++) {
    let r = s.a.x; let u = s.b.x;
    // Re-emerged rays leave at 12 r_g; antiverse rays (r < 0, never through
    // r+ again) leave at -12. Past that even near-critical rays run straight
    // enough for the tail.
    if ((r >= 12.0 && level >= 1u) || r <= -12.0) { terminated = true; break; }
    let Sig = r*r+c.a2*u*u;
    if (Sig < sigMin) { sigMin = Sig; tAtSig = acc.tr.g; }
    if (Sig < 1e-6) { region = 3u; break; }
    let k1 = extDeriv(c,s,ch);
    // Error control picks the step; a displacement bound at a coarse scale
    // (0.3 r_g near the hole, 0.3 rad on the sphere) only caps it so event
    // detection stays sane.
    let ar = abs(r);
    let drLim = 0.3*max(1.0,ar*(0.4+ar/(ar+3.0))/0.7);
    let hr = extSolveH(abs(s.a.y),abs(k1.a.y),drLim);
    let hm = 0.3/max(sqrt(max(extSpeed2(c,u),0.0)),1e-6);
    let hCap = -min(hr,hm);
    var hh = max(hCap,min(hAdapt,-1e-6));
    var ns = ExtStep(s,0.0);
    var landed = false;
    for (var attempt = 0u; attempt < 12u; attempt++) {
      ns = extDopri(c,s,hh,ch,k1);
      if (ns.err > 1.0) { hh *= max(0.2,0.85*pow(max(ns.err,1e-10),-0.2)); continue; }
      let rn = ns.s.a.x;
      let crossed = (r-c.rPlus)*(rn-c.rPlus) < 0.0 || (r-c.rMinus)*(rn-c.rMinus) < 0.0;
      if (crossed && extSgn(ns.s.a.y) != extSgn(s.a.y)) { hh *= 0.5; continue; }
      if (!landed && c.rP > 0.0) {
        let pn = extP(c,rn);
        if (pn != 0.0 && extSgn(pn) != pSign) {
          let frac = (c.rP-r)/(rn-r);
          if (frac > 1e-6 && frac < 1.0) { hh *= frac; landed = true; continue; }
        }
      }
      break;
    }
    hAdapt = hh*min(2.5,max(0.2,0.85*pow(max(ns.err,1e-10),-0.2)));
    var sn = ns.s;
    let rn = sn.a.x; let rpn = sn.a.y; let un = sn.b.x;
    // Surface events, composited front to back in ray order. Every surface
    // lives inside |r| < 2 (outer ergosurface at most 2), so the far leg
    // skips this block entirely.
    if (min(abs(r),abs(rn)) < 2.2) {
      let theta = acos(clamp(un,-1.0,1.0));
      let phiS = sn.psi+atan2(sn.a.w,sn.a.z);
      if ((r-c.rPlus)*(rn-c.rPlus) < 0.0) {
        if (rn > r) { level += 1u; }
        acc = topoShell(acc,0u,theta,phiS,0.25*E/(abs(rpn)+0.25*E));
      }
      if ((r-c.rMinus)*(rn-c.rMinus) < 0.0) {
        acc = topoShell(acc,1u,theta,phiS,0.25*E/(abs(rpn)+0.25*E));
      }
      let G0 = extDelta(c,r)-c.a2*(1.0-u*u);
      let G1 = extDelta(c,rn)-c.a2*(1.0-un*un);
      if (G0*G1 < 0.0) {
        let rm = 0.5*(r+rn);
        let gdot = abs((2.0*rn-2.0)*rpn+2.0*c.a2*un*sn.b.w);
        let edge = 0.5*E/(gdot+0.5*E);
        if (rm > c.rPlus) { acc = topoShell(acc,2u,theta,phiS,edge); }
        else if (rm < c.rMinus) { acc = topoShell(acc,3u,theta,phiS,edge); }
      }
      if (rn < 0.0 && !ctcDone && U.ctcTint > 0.0
          && (rn*rn+c.a2)*(rn*rn+c.a2) < extDelta(c,rn)*c.a2*(1.0-un*un)) {
        ctcDone = true;
        let al = 0.5*U.ctcTint;
        acc.rgb += acc.tr*vec3f(1.0,0.2,0.8)*(al*0.6);
        acc.tr *= 1.0-al;
      }
    }
    // Chart bookkeeping at the step boundary: c must equal -sign(P)·sign(r')
    // before the next horizon crossing; convert exactly when it changes.
    let pn = extP(c,rn);
    if (landed || (pn != 0.0 && extSgn(pn) != pSign)) { pSign = -pSign; }
    let cNew = -pSign*extSgn(rpn);
    if (cNew != ch) {
      let conv = (cNew-ch)*c.a*extRstar(c,rn);
      sn.psi += clamp(conv,-1e4,1e4);
      ch = cNew;
    }
    wind += abs(sn.psi-s.psi)+length(vec3f(sn.b.yzw))*abs(hh);
    s = extProject(c,sn);
    if (level > 2u) { break; }
  }
  if (terminated) {
    region = select(2u,1u,s.a.x > 0.0);
    let sgnR = extSgn(s.a.x);
    let w0 = 1.0/abs(s.a.x);
    var st = s;
    var w = w0;
    let dw = -w0/3.0;
    for (var k = 0u; k < 3u; k++) {
      let k1 = extTailDeriv(c,w,sgnR,st,ch);
      let k2 = extTailDeriv(c,w+0.5*dw,sgnR,extAxpy(st,k1,0.5*dw),ch);
      let k3 = extTailDeriv(c,w+0.5*dw,sgnR,extAxpy(st,k2,0.5*dw),ch);
      let k4 = extTailDeriv(c,max(w+dw,1e-6),sgnR,extAxpy(st,k3,dw),ch);
      st = extAxpy(extAxpy(extAxpy(extAxpy(st,k1,dw/6.0),k2,dw/3.0),k3,dw/3.0),k4,dw/6.0);
      w += dw;
    }
    (*h).esc = 1u;
    (*h).dir = octEncode(extDir(st));
  } else if (region != 3u && level >= 1u) {
    // Budget exhausted after re-emerging (critical-band rays wind for
    // hundreds of steps): keep the direction reached and blur it fully rather
    // than punch a black hole in the image.
    region = 1u; wind = 1e4;
    (*h).esc = 1u;
    (*h).dir = octEncode(extDir(s));
  }
  if (U.ringGlow > 0.0) {
    let g = U.ringGlow*exp(-sigMin/max(U.ringWidth,1e-4));
    acc.rgb += tAtSig*vec3f(1.0,0.95,0.85)*(g*0.8);
  }
  (*h).region = region; (*h).extRGB = acc.rgb; (*h).extT = acc.tr; (*h).extWind = wind;
}
`;
