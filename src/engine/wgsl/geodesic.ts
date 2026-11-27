/* Kerr–Newman photon geodesics in Kerr–Schild form: the geometry half of the
   march (wgsl/inline-volume.ts), which its stable star-field variant shares.
   The march integrates the material inside every accepted chord; this module
   holds the geometry uniform, the ray set-up, the Hamiltonian derivatives and
   the analytic escape tail. */

/* Geometry uniform U (binding 0): 45 f32 in a 192-byte struct (16-byte
   alignment; 12 bytes of padding at the end). The Float32Array writers index
   it as offset/4: buildGeometryUniform in renderer.ts, geometry() in
   stable-star-field.ts, refinementUniforms in repair-queue.ts.
     offset   0  camPos (vec3f), tanHF
             16  observerCov    32  camRCov    48  camUCov    64  camFCov
             80  a, diskIn, diskOut, esc
             96  maxSteps, traceMode, hr, fullWidth
            112  fullHeight, jitterX, jitterY, captureRadius
            128  q2, ext, topoHorizon, topoErgo
            144  topoGrid, topoEdge, ringGlow, ringWidth
            160  ctcTint, extTol, extMaxSteps, frameStamp
            176  smokeOpacity
   traceMode: 0 marches the dispatch grid, 3 the repair queue (workQueue). */
export const GEO_UNIFORMS_W = /* wgsl */ `
struct Uni {
  camPos: vec3f, tanHF: f32,
  observerCov: vec4f,
  camRCov: vec4f,
  camUCov: vec4f,
  camFCov: vec4f,
  a: f32, diskIn: f32, diskOut: f32, esc: f32,
  maxSteps: f32, traceMode: f32, hr: f32, fullWidth: f32,
  fullHeight: f32, jitterX: f32, jitterY: f32, captureRadius: f32,
  /* Kerr-Newman charge squared (q = Q/M) and the maximal-extension controls;
     ext > 0.5 continues captured rays through the interior (extension.ts). */
  q2: f32, ext: f32, topoHorizon: f32, topoErgo: f32,
  topoGrid: f32, topoEdge: f32, ringGlow: f32, ringWidth: f32,
  ctcTint: f32, extTol: f32, extMaxSteps: f32, frameStamp: f32,
  smokeOpacity: f32,
}
@group(0) @binding(0) var<uniform> U: Uni;
`;

export const GEO_KERR_W = /* wgsl */ `
fn rayDir(gid: vec2u, dims: vec2u) -> vec3f {
  let res = vec2f(dims);
  var ndc = vec2f((f32(gid.x)+0.5+U.jitterX)/res.x*2.0-1.0, 1.0-(f32(gid.y)+0.5+U.jitterY)/res.y*2.0);
  ndc.x *= res.x/res.y;
  return normalize(vec3f(U.tanHF*ndc.x,U.tanHF*ndc.y,1.0));
}
fn receivedPhotonCovector(localDir: vec3f) -> vec4f {
  // localDir points from the observer toward the source.  This is the one
  // future-directed received-photon state used by the path and invariants.
  return U.observerCov-localDir.x*U.camRCov-localDir.y*U.camUCov-localDir.z*U.camFCov;
}
fn observerKsr(x: vec3f, a: f32) -> f32 {
  let a2 = a*a;
  let b = dot(x,x)-a2;
  return sqrt(max(0.5*(b+sqrt(b*b+4.0*a2*x.z*x.z)),1e-8));
}
fn photonForwardSpatial(x: vec3f, p: vec3f, E: f32, a: f32) -> vec3f {
  let r = observerKsr(x,a); let r2 = r*r; let a2 = a*a;
  let f = (2.0*r-U.q2)*r2/(r2*r2+a2*x.z*x.z+1e-9);
  let k = vec3f((r*x.x+a*x.y)/(r2+a2),
                (r*x.y-a*x.x)/(r2+a2),x.z/max(r,1e-6));
  return p-f*(E+dot(k,p))*k;
}
fn kerrSchildPhi(x: vec3f, r: f32, a: f32) -> f32 {
  return atan2(r*x.y-a*x.x,r*x.x+a*x.y);
}
fn schwarzschildEscapeTail(x: vec3f, sourceward0: vec3f) -> vec3f {
  // First post-Minkowskian spatial tail from the finite outward state to
  // infinity.  With c = x.n/r, the stable angular remainder is
  // delta = M/b * (1-c)^2 * (2+c), M=1.  This is the difference between the
  // current Euclidean tangent angle and the asymptotic Schwarzschild orbit,
  // not the much larger full-lens 2M/b half-deflection.
  let n = normalize(sourceward0);
  let r = length(x);
  let z = dot(x,n);
  let c = clamp(z/max(r,1e-6),0.0,1.0);
  let impact = x-z*n;
  let b = length(impact);
  if (!(z > 0.0) || b < 1e-5 || r < 20.0) { return n; }
  let delta = (1.0-c)*(1.0-c)*(2.0+c)/b;
  return normalize(n-delta*impact/b);
}
struct KerrRadius { r: f32, r2: f32 }
fn kerrRadiusState(x: vec3f, a2: f32) -> KerrRadius {
  // Keep this operation order identical to the former ksr()/deriv() radius
  // solve.  The state exists only to share that exact f32 result between a
  // capture guard and the derivative evaluated at the same position.
  let b = dot(x,x)-a2;
  let r2 = max(0.5*(b+sqrt(b*b+4.0*a2*x.z*x.z)), 1e-8);
  return KerrRadius(sqrt(r2),r2);
}
fn ksr(x: vec3f, a2: f32) -> f32 {
  // Keep the material sampler's established scalar helper byte-for-byte: the
  // state-returning form is used only where a derivative shares the result.
  let b = dot(x,x)-a2;
  let r2 = 0.5*(b+sqrt(b*b+4.0*a2*x.z*x.z));
  return sqrt(max(r2, 1e-8));
}
struct DXP { dx: vec3f, dp: vec3f }
fn derivAtRadius(x: vec3f, p: vec3f, E: f32, a: f32,
                 a2: f32, radius: KerrRadius) -> DXP {
  let r = radius.r; let r2 = radius.r2; let r3 = r*r2;
  let D = r2*r2+a2*x.z*x.z+1e-9;
  let gr = vec3f(r3*x.x, r3*x.y, r*(r2+a2)*x.z)/D;
  // Kerr-Newman Kerr-Schild scalar f = (2r - q^2) r^2 / D. The uncharged
  // branch keeps the former expressions bit for bit.
  let f = (2.0*r3-U.q2*r2)/D;
  let gD = 4.0*r3*gr+vec3f(0.0,0.0,2.0*a2*x.z);
  var gf = f*(3.0/r*gr-gD/D);
  if (U.q2 > 0.0) { gf = ((6.0*r2-2.0*U.q2*r)/D)*gr-f*gD/D; }
  let Q = r2+a2;
  let k = vec3f((r*x.x+a*x.y)/Q, (r*x.y-a*x.x)/Q, x.z/r);
  let s = E+dot(k,p);
  let tq = 2.0*r/Q;
  var pk: vec3f;
  pk.x = p.x*((gr.x*x.x+r)/Q-k.x*tq*gr.x)+p.y*((gr.x*x.y-a)/Q-k.y*tq*gr.x)+p.z*(-x.z*gr.x/r2);
  pk.y = p.x*((gr.y*x.x+a)/Q-k.x*tq*gr.y)+p.y*((gr.y*x.y+r)/Q-k.y*tq*gr.y)+p.z*(-x.z*gr.y/r2);
  pk.z = p.x*((gr.z*x.x)/Q-k.x*tq*gr.z)+p.y*((gr.z*x.y)/Q-k.y*tq*gr.z)+p.z*(1.0/r-x.z*gr.z/r2);
  var o: DXP;
  o.dx = p-f*s*k;
  o.dp = 0.5*s*s*gf+f*s*pk;
  return o;
}
fn derivBack(x: vec3f, p: vec3f, E: f32, a: f32,
             a2: f32, radius: KerrRadius) -> DXP {
  let forward = derivAtRadius(x,p,E,a,a2,radius);
  var backward: DXP;
  backward.dx = -forward.dx;
  backward.dp = -forward.dp;
  return backward;
}
fn compactKerrEscapeDirection(
  x0: vec3f, p0: vec3f, E: f32, a: f32, a2: f32,
  initialRadius: KerrRadius,
) -> vec3f {
  // Two compact Kutta RK3 continuations advance an escaped state beyond 100M
  // before the analytic mass tail.  A radius-scaled affine step (not a
  // radial-velocity-scaled one) remains well conditioned for nearly tangent
  // escape rays.  Binary64 comparison against a 400M reference plus the same
  // asymptotic tail bounds p99 below one tenth of a 35-degree/1260px pixel.
  var x = x0;
  var p = p0;
  var radius = initialRadius;
  for (var iteration = 0u; iteration < 2u; iteration++) {
    let ds = select(0.5,0.8,iteration == 1u)*radius.r;
    let k1 = derivBack(x,p,E,a,a2,radius);
    let xK2 = x+0.5*ds*k1.dx;
    let k2 = derivBack(xK2,p+0.5*ds*k1.dp,E,a,a2,
                       kerrRadiusState(xK2,a2));
    let xK3 = x+ds*(-k1.dx+2.0*k2.dx);
    let k3 = derivBack(xK3,p+ds*(-k1.dp+2.0*k2.dp),E,a,a2,
                       kerrRadiusState(xK3,a2));
    x += ds/6.0*(k1.dx+4.0*k2.dx+k3.dx);
    p += ds/6.0*(k1.dp+4.0*k2.dp+k3.dp);
    // Only the second step needs a refreshed radius; the caller already
    // carries the exact finite-boundary value and no third step consumes one.
    if (iteration == 0u) { radius = kerrRadiusState(x,a2); }
  }
  return schwarzschildEscapeTail(x,-photonForwardSpatial(x,p,E,a));
}
/* Prograde equatorial Keplerian angular velocity. Kerr-Newman replaces
   sqrt(r) by s = sqrt(r - q^2): Omega = s/(r^2 + a s). The uncharged branch
   keeps the former expression bit for bit. */
fn keplerOmega(rho: f32) -> f32 {
  if (U.q2 > 0.0) {
    let s = sqrt(max(rho-U.q2,1e-6));
    return s/(rho*rho+U.a*s);
  }
  return 1.0/(rho*sqrt(rho)+U.a);
}
fn kerrGAt(r0: f32, Er: f32, Lz: f32, lc: f32) -> f32 {
  let rB = max(r0,1e-3);
  let sq = sqrt(rB);
  // Circular-orbit existence is guarded; production disk radii stay outside
  // the corresponding ISCO.
  var om = 1.0/(rB*sq+U.a);
  var ut = (rB*sq+U.a)/(pow(rB,0.75)*sqrt(max(rB*sq-3.0*sq+2.0*U.a,1e-4)));
  if (U.q2 > 0.0) {
    // Kerr-Newman circular orbit: u^t = (r^2 + a s)/(r sqrt(r^2 - 3r + 2q^2 + 2as)).
    let s = sqrt(max(rB-U.q2,1e-6));
    om = s/(rB*rB+U.a*s);
    ut = (rB*rB+U.a*s)/(rB*sqrt(max(rB*rB-3.0*rB+2.0*U.q2+2.0*U.a*s,1e-4)));
  }
  let wem = max(ut*(Er-om*Lz),1e-4);
  return (Er/lc)/wem;
}
`;

/* Razor-thin disk (hr < 0.001): no medium is marched. Each midplane crossing
   inside the disk attenuates a conservative transmittance bound, and a ray
   whose bound falls below 0.05 ends there, unescaped. The radius is
   quantized to the 16 bits of the retired crossing cache before the fades
   are evaluated, as it always was. */
export const THIN_DISK_W = /* wgsl */ `
fn crossUnorm(x: f32, m: f32) -> u32 { return u32(round(clamp(x,0.0,1.0)*m)); }
fn crossRPack(r: f32, rIn: f32, rOut: f32) -> u32 {
  return crossUnorm((r-rIn)/max(rOut-rIn,1e-6),65535.0);
}
fn crossRUnpack(q: u32, rIn: f32, rOut: f32) -> f32 {
  return mix(rIn,rOut,f32(q)*(1.0/65535.0));
}
// Lower bound of the retired surface shading's opacity at h = 0
// (0.05 + 0.42*sqrt(0.045) = 0.139095... before the radial fades), less an
// f32 margin, so the bound never overstates the surface opacity.
const AL_MIN = 0.138;
fn fades(r: f32) -> f32 {
  let fadeO = 1.0 - smoothstep(U.diskOut*0.62, U.diskOut, r);
  // Exactly zero for r <= diskIn.
  let fadeI = smoothstep(1.0, 1.05, r/U.diskIn);
  return fadeO*fadeI;
}
fn cachedSurfaceFades(r: f32) -> f32 {
  let q = crossRPack(r,U.diskIn,U.diskOut);
  return fades(crossRUnpack(q,U.diskIn,U.diskOut));
}
`;
