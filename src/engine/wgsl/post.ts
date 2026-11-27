import { REGION_W } from './common';
import { MINIFIED_STARS_W } from './star-catalog';
/* Post chain: temporal resolve (TAA), a four-level quarter-resolution
   highlight-halation pyramid, and the final composite (upscale + sharpen,
   halation, ACES). */

/* Temporal resolve. Every geodesic trace is sub-pixel jittered, so blending
   successive frames converges edges to supersampled quality. In motion the
   history is clamped to the 3×3 neighborhood color bounds of the current
   frame. This limits stale same-pixel history on the animating disk and
   during camera moves while still letting edge
   coverage accumulate. While paused and idle the renderer switches to
   clamp-free 1/n progressive accumulation for a stable supersampled still. */
export const TAA_W = /* wgsl */ `
struct TU { alpha: f32, clampK: f32 }
@group(0) @binding(0) var<uniform> T: TU;
@group(0) @binding(1) var curT: texture_2d<f32>;
@group(0) @binding(2) var histT: texture_2d<f32>;
@group(0) @binding(3) var outT: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(outT);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let px = vec2i(gid.xy);
  let curSample = textureLoad(curT,px,0);
  let cur = curSample.rgb;
  var o = cur;
  if (T.alpha < 0.999) {
    var hist = textureLoad(histT, px, 0).rgb;
    if (T.clampK > 0.5) {
      let sd = vec2i(dims)-vec2i(1);
      var mn = cur; var mx = cur;
      // cur already loaded the center. Spell out the remaining eight taps
      // in the original order: one fewer rgba16f read per shaded pixel and
      // no dynamic loop state, with identical min/max results.
      var c = textureLoad(curT,clamp(px+vec2i(-1,-1),vec2i(0),sd),0).rgb;
      mn = min(mn,c); mx = max(mx,c);
      c = textureLoad(curT,clamp(px+vec2i(0,-1),vec2i(0),sd),0).rgb;
      mn = min(mn,c); mx = max(mx,c);
      c = textureLoad(curT,clamp(px+vec2i(1,-1),vec2i(0),sd),0).rgb;
      mn = min(mn,c); mx = max(mx,c);
      c = textureLoad(curT,clamp(px+vec2i(-1,0),vec2i(0),sd),0).rgb;
      mn = min(mn,c); mx = max(mx,c);
      c = textureLoad(curT,clamp(px+vec2i(1,0),vec2i(0),sd),0).rgb;
      mn = min(mn,c); mx = max(mx,c);
      c = textureLoad(curT,clamp(px+vec2i(-1,1),vec2i(0),sd),0).rgb;
      mn = min(mn,c); mx = max(mx,c);
      c = textureLoad(curT,clamp(px+vec2i(0,1),vec2i(0),sd),0).rgb;
      mn = min(mn,c); mx = max(mx,c);
      c = textureLoad(curT,clamp(px+vec2i(1,1),vec2i(0),sd),0).rgb;
      mn = min(mn,c); mx = max(mx,c);
      hist = clamp(hist, mn, mx);
    }
    o = mix(hist, cur, T.alpha);
  }
  // Compact stars are composed analytically after the adaptive upscale. Alpha
  // carries only current-frame sky visibility, never temporally blurred star
  // radiance, so moving silhouettes cannot leave a stale star-shaped ghost.
  textureStore(outT, gid.xy, vec4f(o, curSample.a));
}`;

/* Copies the resolved image into targets of another size when the automatic
   render scale steps, so the temporal resolve keeps its history across the
   step instead of restarting from one unblended frame. */
export const RESAMPLE_W = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(dst);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2f(gid.xy)+vec2f(0.5))/vec2f(dims);
  textureStore(dst, gid.xy, textureSampleLevel(src, samp, uv, 0.0));
}`;

export const BRIGHT_W = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;
fn lum(c: vec3f) -> f32 { return dot(c,vec3f(0.299,0.587,0.114)); }
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(dst);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2f(gid.xy)+vec2f(0.5))/vec2f(dims);
  let c = textureSampleLevel(src, samp, uv, 0.0).rgb;
  let l = lum(c);
  /* The transfer/shade pipeline is intentionally exposure-safe and its
     canonical disk peaks below linear 0.5. A legacy 0.6 threshold therefore
     produced an identically black bloom texture. This soft gate selects the
     upper highlight tail without turning the low-luminance nebula into fog.

     Native catalog stars are added later and never enter this pass. The
     support classifier still prevents compact disk sparks from becoming
     detached halation: a line or surface has support along at least one
     opposite sample pair, while an isolated point does not. The pass is
     quarter-linear-resolution, so the eight extra reads cost one half of a
     full-resolution bilinear read per frame. */
  let p = vec2f(6.0)/vec2f(textureDimensions(src));
  let support = max(max(
    0.5*(lum(textureSampleLevel(src,samp,uv+vec2f(p.x,0.0),0.0).rgb)
        +lum(textureSampleLevel(src,samp,uv-vec2f(p.x,0.0),0.0).rgb)),
    0.5*(lum(textureSampleLevel(src,samp,uv+vec2f(0.0,p.y),0.0).rgb)
        +lum(textureSampleLevel(src,samp,uv-vec2f(0.0,p.y),0.0).rgb))),
    max(
    0.5*(lum(textureSampleLevel(src,samp,uv+p,0.0).rgb)
        +lum(textureSampleLevel(src,samp,uv-p,0.0).rgb)),
    0.5*(lum(textureSampleLevel(src,samp,uv+vec2f(p.x,-p.y),0.0).rgb)
        +lum(textureSampleLevel(src,samp,uv+vec2f(-p.x,p.y),0.0).rgb))));
  let extended = smoothstep(0.12,0.38,support/max(l,0.001));
  textureStore(dst, gid.xy,
    vec4f(c*smoothstep(0.10,0.35,l)*extended, 1.0));
}`;

/* Four-level halation pyramid primitives. Level zero begins at quarter
   resolution; three half-linear-resolution downsamples then carry only broad
   radiance. The reverse pass combines a small amount of each higher-frequency
   level with an axial cross-filtered lower level. Although this uses six dispatches
   instead of the legacy four quarter-resolution Gaussian dispatches, only the
   final upsample touches a quarter-resolution target. Total filtered texels
   and texture reads are substantially lower. Each upsample reintroduces some
   detail from its matching high level, so the final level retains a tight
   response without a second full-canvas composite sample. RGB is never
   collapsed to luminance, so orange disk plasma and cool sky highlights keep
   their own source color in the halo. */
export const HALATION_DOWN_W = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(dst);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2f(gid.xy)+vec2f(0.5))/vec2f(dims);
  let o = vec2f(0.5)/vec2f(textureDimensions(src));
  let c = textureSampleLevel(src,samp,uv+vec2f(-o.x,-o.y),0.0).rgb
          +textureSampleLevel(src,samp,uv+vec2f( o.x,-o.y),0.0).rgb
          +textureSampleLevel(src,samp,uv+vec2f(-o.x, o.y),0.0).rgb
          +textureSampleLevel(src,samp,uv+vec2f( o.x, o.y),0.0).rgb;
  textureStore(dst,vec2i(gid.xy),vec4f(c*0.25,1.0));
}`;

export const HALATION_UP_W = /* wgsl */ `
@group(0) @binding(0) var low: texture_2d<f32>;
@group(0) @binding(1) var high: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(dst);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2f(gid.xy)+vec2f(0.5))/vec2f(dims);
  let p = vec2f(1.0)/vec2f(textureDimensions(low));
  var broad = textureSampleLevel(low,samp,uv,0.0).rgb*0.40;
  broad += textureSampleLevel(low,samp,uv+vec2f( p.x,0.0),0.0).rgb*0.15;
  broad += textureSampleLevel(low,samp,uv+vec2f(-p.x,0.0),0.0).rgb*0.15;
  broad += textureSampleLevel(low,samp,uv+vec2f(0.0, p.y),0.0).rgb*0.15;
  broad += textureSampleLevel(low,samp,uv+vec2f(0.0,-p.y),0.0).rgb*0.15;
  let detail = textureSampleLevel(high,samp,uv,0.0).rgb;
  textureStore(dst,vec2i(gid.xy),vec4f(detail*0.12+broad*0.88,1.0));
}`;

/* Final composite: background upscale + unsharp, scene bloom/ACES, then
   native-resolution analytic catalog stars, the integrated light of
   unresolved window stars, and dither. */
export const COMPOSITE_W = /* wgsl */ `
${REGION_W}
struct CU {
  res: vec2f, bloom: f32, expo: f32,
  sharp: f32, starDens: f32, jitter: vec2f,
  starC0: vec4f,
  starC1: vec4f,
  starC2: vec4f,
}
@group(0) @binding(0) var sceneT: texture_2d<f32>;
@group(0) @binding(1) var bloomT: texture_2d<f32>;
@group(0) @binding(2) var rayT: texture_2d<u32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var<uniform> C: CU;
fn h2(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(12.9898,78.233)))*43758.5453); }
fn h33s(p0: vec3f) -> vec3f {
  var p = fract(p0*vec3f(0.1031,0.1030,0.0973));
  p += dot(p,p.yxz+vec3f(33.33));
  return fract((p.xxy+p.yxx)*p.zyx);
}
fn bbs(T0: f32) -> vec3f {
  let T = clamp(T0,1200.0,22000.0); let t = T*0.01; var c: vec3f;
  c.r = select(clamp(1.29293618*pow(max(t-60.0,0.001),-0.13320476),0.0,1.0),1.0,t <= 66.0);
  c.g = select(clamp(1.12989086*pow(max(t-60.0,0.001),-0.07551485),0.0,1.0),
               clamp(0.39008158*log(t)-0.63184144,0.0,1.0),t <= 66.0);
  c.b = select(select(clamp(0.54320679*log(max(t-10.0,0.001))-1.19625408,0.0,1.0),0.0,t <= 19.0),
               1.0,t >= 66.0);
  return c*c;
}
fn octDir(e: vec2f) -> vec3f {
  var v = vec3f(e,1.0-abs(e.x)-abs(e.y));
  if (v.z < 0.0) {
    let s = vec2f(select(-1.0,1.0,v.x >= 0.0),select(-1.0,1.0,v.y >= 0.0));
    v = vec3f((vec2f(1.0)-abs(v.yx))*s,v.z);
  }
  return normalize(v);
}
/* One escape-direction node. region: 0 ours, 1 previous universe, 2
   antiverse for a valid escape, -1 when the ray ended without one. gate: 1
   where the march flagged the pixel as flipping region or validity under
   the trace jitter (bits 3-7), where a star would blink. */
struct RayNode { dir: vec3f, region: f32, gate: f32 }
fn rayNode(p: vec2i, dims: vec2i) -> RayNode {
  let r = textureLoad(rayT,clamp(p,vec2i(0),dims-vec2i(1)),0).xy;
  let region = select(-1.0,f32((r.y>>8u)&7u),(r.y&4u) != 0u);
  return RayNode(octDir(unpack2x16snorm(r.x)),region,f32((r.y>>3u)&31u)/31.0);
}
/* The ray cache is traced at the adaptive internal resolution. The march
   publishes pixel-centre directions (its own jitter removed, stale pixels
   rotated to the current pose), so this interpolates a regular grid —
   vectors, not packed octahedral codes. Where a node ended without an
   escape (region -1) or the four nodes ended in different sky regions (-2)
   no star is drawn: a nearest-node fallback there flips catalog with the
   jitter from frame to frame and the stars blink. */
struct RaySample { dir: vec3f, region: f32, gate: f32, dx: vec3f, dy: vec3f }
fn nativeRay(uv: vec2f) -> RaySample {
  let dims = vec2i(textureDimensions(rayT));
  let q = uv*vec2f(dims)-vec2f(0.5)-C.jitter;
  let p = vec2i(floor(q)); let f = fract(q);
  let r00 = rayNode(p,dims);
  let r10 = rayNode(p+vec2i(1,0),dims);
  let r01 = rayNode(p+vec2i(0,1),dims);
  let r11 = rayNode(p+vec2i(1,1),dims);
  if (min(min(r00.region,r10.region),min(r01.region,r11.region)) < 0.0) {
    return RaySample(r00.dir,-1.0,0.0,vec3f(0.0),vec3f(0.0));
  }
  if (r10.region != r00.region || r01.region != r00.region || r11.region != r00.region) {
    return RaySample(r00.dir,-2.0,0.0,vec3f(0.0),vec3f(0.0));
  }
  let raw = mix(mix(r00.dir,r10.dir,f.x),mix(r01.dir,r11.dir,f.x),f.y);
  let bilinear = normalize(raw);
  // For window regions (region 1 and up) with the integrated starlight on:
  // the interpolated direction's change per output pixel, the footprint
  // that light is filtered over.
  var dx = vec3f(0.0);
  var dy = vec3f(0.0);
  if (C.starC0.w>.5 && r00.region>.5) {
    let sx = mix(r10.dir-r00.dir,r11.dir-r01.dir,f.y);
    let sy = mix(r01.dir-r00.dir,r11.dir-r10.dir,f.x);
    let inverseLength = inverseSqrt(max(dot(raw,raw),1e-12));
    dx = (sx-bilinear*dot(bilinear,sx))*inverseLength*f32(dims.x)/C.res.x;
    dy = (sy-bilinear*dot(bilinear,sy))*inverseLength*f32(dims.y)/C.res.y;
  }
  let gate = mix(mix(r00.gate,r10.gate,f.x),mix(r01.gate,r11.gate,f.x),f.y);
  return RaySample(bilinear,r00.region,gate,dx,dy);
}
/* Integrate a filled circle over the output pixel with a stable 4x4 coverage
   grid. A single SDF sample is visibly faceted at the 2-8 px diameters used by
   stars, while HDR edge samples are re-saturated by the scene tone mapper.
   Returning actual area coverage lets the final display-space composite keep
   the edge round without introducing a soft halo. */
fn discCoverage(q: vec2f, radius: f32) -> f32 {
  if (max(abs(q.x),abs(q.y)) > radius+0.71) { return 0.0; }
  var covered = 0.0;
  for (var i = 0u; i < 16u; i++) {
    let samplePos = vec2f(
      (f32(i&3u)+0.5)*0.25-0.5,
      (f32(i>>2u)+0.5)*0.25-0.5,
    );
    covered += select(0.0,1.0,dot(q-samplePos,q-samplePos) <= radius*radius);
  }
  return covered*(1.0/16.0);
}
/* One seam-free 3-D shell supplies deterministic celestial centers. The
   local inverse escape-direction Jacobian converts each angular displacement
   back to output-pixel coordinates, so even strongly lensed stars are rastered
   as circular output-space discs. RGB is premultiplied display colour and A is
   coverage/brightness; the layer is deliberately composited after tone map. */
fn nativeStars(d: vec3f, dx: vec3f, dy: vec3f, region: u32) -> vec4f {
  let g00 = dot(dx,dx); let g01 = dot(dx,dy); let g11 = dot(dy,dy);
  let det = g00*g11-g01*g01;
  if (det < 1e-18 || C.starDens < 0.001) { return vec4f(0.0); }
  let lattice = 64.0;
  let p = d*lattice;
  let base = floor(p-vec3f(0.5));
  let galacticBand = exp(-d.y*d.y*150.0);
  let selection = clamp(C.starDens,0.0,2.0)*(0.055+0.055*galacticBand);
  // Each sky region draws its own catalog: offset the lattice hash so the
  // previous universe and the antiverse are not our stars rotated.
  let regionSalt = vec3f(f32(region))*vec3f(37.0,11.0,23.0);
  let grade = regionGrade(region);
  var acc = vec4f(0.0);
  for (var i = 0u; i < 8u; i++) {
    let o = vec3f(f32(i&1u),f32((i>>1u)&1u),f32((i>>2u)&1u));
    let cell = base+o;
    let h = h33s(cell+regionSalt);
    let selected = fract(h.x*7.13+h.y*13.71+h.z*19.37);
    if (selected > selection) { continue; }
    let center = normalize(cell+vec3f(0.5)+(h.yzx-vec3f(0.5))*0.80);
    let delta = center-d*dot(center,d);
    let b0 = dot(delta,dx); let b1 = dot(delta,dy);
    let screenOffset = vec2f(
      (b0*g11-b1*g01)/det,
      (b1*g00-b0*g01)/det,
    );
    let magSeed = fract(h.x*17.17+h.y*5.23+h.z*11.91);
    let mag = pow(magSeed,6.0);
    let giant = mag*mag*mag*mag;
    // Most stars stay near the floor; the very sparse seed^24 tail reaches a
    // large enough diameter to read as genuinely round on a raster display.
    // The 1.2 px floor is deliberate: a 0.9 px floor left the field looking
    // like scattered single-pixel noise at desktop DPI.
    let radiusPx = 1.20+0.90*mag+3.70*giant;
    let coverage = discCoverage(screenOffset,radiusPx);
    if (coverage <= 0.0) { continue; }
    let temperatureSeed = fract(h.x*3.17+h.y*9.73+h.z*15.31);
    let color = pow(
      clamp(bbs(mix(3000.0,12000.0,temperatureSeed*temperatureSeed))*grade,vec3f(0.0),vec3f(1.0)),
      vec3f(1.0/2.2),
    );
    let opacity = coverage*(0.42+0.58*pow(mag,0.35));
    let remaining = 1.0-acc.a;
    acc += vec4f(color,1.0)*(remaining*opacity);
  }
  return acc;
}
${MINIFIED_STARS_W}
@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((vi<<1u)&2u), f32(vi&2u));
  return vec4f(p*2.0-1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let uv = pos.xy/C.res;
  let scene = textureSample(sceneT,samp,uv);
  var c = scene.rgb;
  var starLayer = vec4f(0.0);
  var stellarLight = vec3f(0.0);
  var starVisibility = 0.0;
  if (C.sharp > 0.001) { // HDR unsharp — recovers crispness lost to internal downscale
    let px = vec2f(1.0)/vec2f(textureDimensions(sceneT));
    let nb = textureSample(sceneT, samp, uv+vec2f(0.0,px.y)).rgb
           + textureSample(sceneT, samp, uv-vec2f(0.0,px.y)).rgb
           + textureSample(sceneT, samp, uv+vec2f(px.x,0.0)).rgb
           + textureSample(sceneT, samp, uv-vec2f(px.x,0.0)).rgb;
    c = max(c + C.sharp*(c - nb*0.25), vec3f(0.0));
  }
  if (textureDimensions(rayT).x > 1u) {
    let ray = nativeRay(uv);
    let region = u32(max(ray.region,0.0));
    // The sky region's fixed rotation is applied before the Galactic tilt,
    // exactly as the inline march does for the diffuse cubemap.
    let cachedDir = regionDir(ray.dir,region);
    let d = normalize(
      C.starC0.xyz*cachedDir.x
      +C.starC1.xyz*cachedDir.y
      +C.starC2.xyz*cachedDir.z);
    // Derivatives are taken after the complete cached-yaw/Galactic transform,
    // in native output pixels rather than adaptive internal pixels.
    let dx = dpdx(d); let dy = dpdy(d);
    // starC0.w: integrated starlight on; starC1.w its strength, starC2.w
    // its filter width. The analytic footprint goes through the same
    // region and Galactic rotations as d.
    let keepWindow = C.starC0.w > 0.5 && region > 0u;
    var filterDx = dx;
    var filterDy = dy;
    if (keepWindow) {
      let x = regionDir(ray.dx,region);
      let y = regionDir(ray.dy,region);
      filterDx = C.starC0.xyz*x.x+C.starC1.xyz*x.y+C.starC2.xyz*x.z;
      filterDy = C.starC0.xyz*y.x+C.starC1.xyz*y.y+C.starC2.xyz*y.z;
    }
    // Keep the original point-star appearance and its original transition.
    // The analytic derivatives belong only to the unresolved-light filter;
    // using them for the resolved-star fade would alter visible stars too.
    let footprint = sqrt(max(dot(dx,dx),dot(dy,dy)));
    let resolved = 1.0-smoothstep(0.5/64.0,1.25/64.0,footprint);
    let gate = 1.0-smoothstep(0.25,0.75,ray.gate);
    if (scene.a>0.001 && gate>0.001 && ray.region>=0.0) {
      if (resolved>0.001) {
        starLayer = nativeStars(d,dx,dy,region);
        starVisibility = scene.a*resolved*gate;
      }
      if (keepWindow && resolved<1.0) {
        // Fill only the light lost as the original point lookup becomes
        // unresolved. Fully resolved stars keep their sizes, colours and
        // display-space brightness exactly; no whole-window recalibration.
        stellarLight = integratedStars(d,filterDx,filterDy,region)*scene.a*gate*(1.0-resolved);
      }
    }
  }
  c += stellarLight;
  c += C.bloom*textureSample(bloomT, samp, uv).rgb;
  c *= C.expo;
  c = clamp((c*(2.51*c+vec3f(0.03)))/(c*(2.43*c+vec3f(0.59))+vec3f(0.14)), vec3f(0.0), vec3f(1.0));
  c = pow(c, vec3f(1.0/2.2));
  let starAlpha = clamp(starLayer.a*starVisibility,0.0,1.0);
  c = c*(1.0-starAlpha)+starLayer.rgb*starVisibility;
  c += vec3f((h2(pos.xy)-0.5)/255.0);
  return vec4f(c, 1.0);
}`;
