/* Shared WGSL: hash noise, fbm, blackbody chromaticity, octahedral direction packing.
   Ported from the Claude Design prototype's HELPERS_W verbatim where possible —
   these define the visual identity of the disk turbulence and starfield. */

export const HELPERS_W = /* wgsl */ `
fn h13(p0: vec3f) -> f32 { var p = fract(p0*0.1031); p += dot(p, p.zyx+vec3f(31.32)); return fract((p.x+p.y)*p.z); }
fn h33(p0: vec3f) -> vec3f { var p = fract(p0*vec3f(0.1031,0.1030,0.0973)); p += dot(p, p.yxz+vec3f(33.33)); return fract((p.xxy+p.yxx)*p.zyx); }
fn vno(p0: vec3f) -> f32 {
  let i = floor(p0); var f = fract(p0); f = f*f*(3.0-2.0*f);
  let a = h13(i); let b = h13(i+vec3f(1.0,0.0,0.0)); let c = h13(i+vec3f(0.0,1.0,0.0)); let d = h13(i+vec3f(1.0,1.0,0.0));
  let e = h13(i+vec3f(0.0,0.0,1.0)); let g = h13(i+vec3f(1.0,0.0,1.0)); let hh = h13(i+vec3f(0.0,1.0,1.0)); let j = h13(i+vec3f(1.0,1.0,1.0));
  return mix(mix(mix(a,b,f.x),mix(c,d,f.x),f.y),mix(mix(e,g,f.x),mix(hh,j,f.x),f.y),f.z);
}
fn fbm(p0: vec3f) -> f32 { var s = 0.0; var a = 0.5; var p = p0; for (var i = 0; i < 4; i++) { s += a*vno(p); p = p*2.03+vec3f(11.7); a *= 0.5; } return s; }
fn bb(T0: f32) -> vec3f {
  let T = clamp(T0, 1200.0, 22000.0); let t = T*0.01; var c: vec3f;
  c.r = select(clamp(1.29293618*pow(max(t-60.0,0.001),-0.13320476),0.0,1.0), 1.0, t <= 66.0);
  c.g = select(clamp(1.12989086*pow(max(t-60.0,0.001),-0.07551485),0.0,1.0), clamp(0.39008158*log(t)-0.63184144,0.0,1.0), t <= 66.0);
  c.b = select(select(clamp(0.54320679*log(max(t-10.0,0.001))-1.19625408,0.0,1.0), 0.0, t <= 19.0), 1.0, t >= 66.0);
  return c*c;
}`;

/* Octahedral unit-vector packing — used to hand the escape direction from the
   geodesic pass to the shade pass through one word of the rg32uint ray cache.
   Hardware round-to-nearest SNORM16 has a measurable directional-error floor.
   Exact writers can instead score the nearest integer lattice point and the
   one useful alternate selected by the larger rounding residual
   with packOct16Precise(); storage and every existing decoder stay unchanged. */
export const OCT_W = /* wgsl */ `
fn signNZ2(v: vec2f) -> vec2f { return vec2f(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0)); }
fn octEncode(d: vec3f) -> vec2f {
  let p = d.xy / (abs(d.x)+abs(d.y)+abs(d.z));
  return select(p, (vec2f(1.0)-abs(p.yx))*signNZ2(p), d.z < 0.0);
}
fn octDecodeRaw(e: vec2f) -> vec3f {
  var v = vec3f(e, 1.0-abs(e.x)-abs(e.y));
  if (v.z < 0.0) { let t = (vec2f(1.0)-abs(v.yx))*signNZ2(v.xy); v = vec3f(t, v.z); }
  return v;
}
fn octDecode(e: vec2f) -> vec3f { return normalize(octDecodeRaw(e)); }
fn octCandidateScore(q: vec2i, referenceDir: vec3f) -> f32 {
  let v = octDecodeRaw(vec2f(q)*(1.0/32767.0));
  let alignment = max(dot(v,referenceDir),0.0);
  return alignment*alignment/max(dot(v,v),1e-12);
}
fn packOct16Precise(encoded0: vec2f) -> u32 {
  // Ordered comparison is also false for NaN, so this rejects both NaN and
  // infinities without relying on optional classification builtins.
  if (!all(abs(encoded0) <= vec2f(1e20))) { return 0u; }
  let encoded = clamp(encoded0,vec2f(-1.0),vec2f(1.0));
  // referenceDir need not be normalized: its constant squared length cancels
  // when the two cosine scores are compared, avoiding inverse square roots.
  let referenceDir = octDecodeRaw(encoded);
  let scaled = encoded*32767.0;
  let lo = vec2i(floor(scaled));
  let hi = vec2i(ceil(scaled));
  let fraction = scaled-vec2f(lo);
  let nearest = select(lo,hi,fraction >= vec2f(0.5));
  let residual = abs(scaled-vec2f(nearest));
  var alternate = nearest;
  if (residual.x >= residual.y) {
    alternate.x = select(lo.x,hi.x,nearest.x == lo.x);
  } else {
    alternate.y = select(lo.y,hi.y,nearest.y == lo.y);
  }
  let nearestScore = octCandidateScore(nearest,referenceDir);
  let alternateScore = octCandidateScore(alternate,referenceDir);
  // Stable tie rule: keep the ordinary nearest code.
  let best = select(nearest,alternate,alternateScore > nearestScore);
  return (bitcast<u32>(best.x)&0xffffu)
       | ((bitcast<u32>(best.y)&0xffffu)<<16u);
}`;

/* Maximal-extension sky regions. The other universe and the antiverse
   recycle the one baked cubemap: a fixed rotation (plus a parity flip for the
   antiverse) and a colour grade per region, and the native star layer hashes
   its lattice with a per-region offset. The rotations are constants, so the
   same matrices serve the inline march (diffuse sky) and the composite pass
   (stars); any ray-dependent rotation here would be a physics bug. */
const rodrigues = (axis: [number, number, number], angle: number) => {
  const l = Math.hypot(...axis);
  const [x, y, z] = axis.map((c) => c / l) as [number, number, number];
  const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
  // column-major for WGSL mat3x3f(col0, col1, col2)
  return [
    t * x * x + c, t * x * y + s * z, t * x * z - s * y,
    t * x * y - s * z, t * y * y + c, t * y * z + s * x,
    t * x * z + s * y, t * y * z - s * x, t * z * z + c,
  ].map((v) => v.toFixed(8)).join(',');
};
export const REGION_W = /* wgsl */ `
const REGION_ROT_UNIVERSE = mat3x3f(${rodrigues([0.36, -0.48, 0.80], 2.1)});
const REGION_ROT_ANTIVERSE = mat3x3f(${rodrigues([-0.7, 0.2, 0.6], 1.3)});
fn regionDir(d: vec3f, region: u32) -> vec3f {
  if (region == 1u) { return REGION_ROT_UNIVERSE*d; }
  if (region == 2u) { return REGION_ROT_ANTIVERSE*vec3f(d.x,d.y,-d.z); }
  return d;
}
fn regionGrade(region: u32) -> vec3f {
  if (region == 1u) { return vec3f(0.82,0.92,1.18); }
  if (region == 2u) { return vec3f(1.25,0.85,0.72); }
  return vec3f(1.0);
}`;
