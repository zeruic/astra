import { OCT_W, REGION_W } from './common';
import { WORK_QUEUE_STRUCT_W } from './work-queue';

export const MATERIAL_REPROJECT_W = /* wgsl */ `
${OCT_W}
${REGION_W}
${WORK_QUEUE_STRUCT_W}
// enabled: 1 reprojection, 2 class counters, 4 axial motion (rotate0..2
// carry last frame's points into this frame's camera frame). stretch is the
// escape-direction difference between neighbours (radians) above which a
// pixel counts as stretched. refresh: the march's refresh pattern this
// frame (count of the eight pixels of a 2x4 cell, phase, and cellOfFour of
// the march uniform; see main in inline-volume.ts). support is the donor
// weight a masked fetch needs; iterations the solver's (bilinear solve when
// above 0.5).
struct ReprojectionUni {
  size: vec2u, frame: u32, enabled: u32,
  motion: f32, delta: f32, spin: f32, q2: f32,
  diskOut: f32, advection: f32, radius: f32, tolerance: f32,
  transmission: f32, stretch: f32, historyReady: f32, support: f32,
  rotate0: vec4f, rotate1: vec4f, rotate2: vec4f,
  camera: vec3f, iterations: f32,
  refresh: vec3f, pad: f32,
}
@group(0) @binding(0) var<uniform> R: ReprojectionUni;
// The whole medium: radiance and the negated transmittance.
@group(0) @binding(1) var previousFront: texture_2d<f32>;
@group(0) @binding(3) var previousPoint: texture_2d<f32>;
@group(0) @binding(4) var currentFront: texture_2d<f32>;
@group(0) @binding(6) var currentPoint: texture_2d<f32>;
@group(0) @binding(7) var currentRay: texture_2d<u32>;
@group(0) @binding(8) var warpedFront: texture_storage_2d<rgba16float,write>;
@group(0) @binding(10) var warpedPoint: texture_storage_2d<rgba32float,write>;
@group(0) @binding(11) var historySampler: sampler;
@group(0) @binding(12) var<storage,read_write> repairQueue: WorkQueueWrite;
@group(0) @binding(13) var<storage,read_write> counters: array<atomic<u32>>;
@group(0) @binding(16) var previousRay: texture_2d<u32>;
// The medium in front of each rock layer (debris-depth.ts), as of the
// pixel's last march, and its reprojected copy.
@group(0) @binding(17) var currentPrefix: texture_2d_array<f32>;
@group(0) @binding(18) var warpedPrefix: texture_storage_2d_array<rgba16float,write>;

fn bounded(p: vec2i) -> vec2i { return clamp(p,vec2i(0),vec2i(R.size)-vec2i(1)); }
// Neither NaN nor infinite, read from the bits: under relaxed math a
// comparison that only a NaN can fail may be compiled away.
fn finite(v: vec4f) -> bool {
  return all((bitcast<vec4u>(v)&vec4u(0x7f800000u)) != vec4u(0x7f800000u));
}
fn oldPoint(p: vec2i) -> vec4f { return textureLoad(previousPoint,bounded(p),0); }
fn fresh(p: vec2i) -> bool { return (textureLoad(currentRay,bounded(p),0).y>>16u) == R.frame; }
// Whether the march's refresh pattern takes in pixel q this frame (main in
// inline-volume.ts). Before the repairs run no other pixel can be fresh, so
// the anchor search asks this first and loads only the pixels that can be.
fn selected(q: vec2i) -> bool {
  let u = vec2u(q);
  let cell = vec2u(u.x>>1u,u.y>>2u);
  if (R.refresh.z >= 0.0 && (cell.x&1u)+2u*(cell.y&1u) != u32(R.refresh.z)) { return false; }
  let phase = ((u.x&1u)+2u*(u.y&3u)+8u-u32(R.refresh.y))&7u;
  let count = u32(R.refresh.x);
  return ((phase*count)&7u) < count;
}
// Moves a point with the disk's Keplerian rotation for dt.
fn advect(p: vec3f, dt: f32) -> vec3f {
  let radius = max(length(p.xy),0.1);
  let sk = sqrt(max(radius-R.q2,1e-6));
  let omega = sk/(radius*radius+R.spin*sk);
  let angle = -0.70710678*pow(R.diskOut/25.0,1.5)*omega*dt*R.advection;
  let c = cos(angle);
  let s = sin(angle);
  return vec3f(vec2f(c*p.x-s*p.y,s*p.x+c*p.y),p.z);
}
// Change of last frame's scattering point per pixel along axis, from the
// neighbours of the same class.
fn pointSlope(p: vec2i, c: vec4f, axis: vec2i) -> vec3f {
  let a = oldPoint(p-axis);
  let b = oldPoint(p+axis);
  if (floor(a.w) == floor(c.w) && floor(b.w) == floor(c.w)) { return 0.5*(b.xyz-a.xyz); }
  if (floor(b.w) == floor(c.w)) { return b.xyz-c.xyz; }
  if (floor(a.w) == floor(c.w)) { return c.xyz-a.xyz; }
  return vec3f(0.0);
}
// Writes the pixel's medium and scattering point, and carries its three
// layer prefixes along: unchanged where the medium is (a fresh pixel, plain
// sky, a placeholder), else the same fraction of the radiance and the same
// fraction of the optical depth. The comparison and the fractions use the
// medium as the 16-bit target stores it.
fn put(p: vec2u, medium: vec4f, point: vec4f) {
  textureStore(warpedFront,p,medium);
  textureStore(warpedPoint,p,point);
  let a = textureLoad(currentFront,p,0);
  let b = quantizeToF16(medium);
  for (var i = 0; i < 3; i++) {
    let prefix = textureLoad(currentPrefix,p,i,0);
    if (all(a==b)) {
      textureStore(warpedPrefix,p,i,prefix);
      continue;
    }
    let fraction = clamp(prefix.rgb/max(a.rgb,vec3f(1e-7)),vec3f(0.0),vec3f(1.0));
    let optical = clamp(log(max(prefix.a,1e-6))/min(log(max(abs(a.a),1e-6)),-1e-6),0.0,1.0);
    textureStore(warpedPrefix,p,i,vec4f(b.rgb*fraction,pow(max(abs(b.a),1e-6),optical)));
  }
}
struct RayField { dir: vec3f, region: u32, valid: bool, traced: bool }
// Last frame's escape direction at a pixel. traced: a frame stamp is
// present, so this is a marched pixel and not a cleared texture.
fn oldRay(p: vec2i) -> RayField {
  let r = textureLoad(previousRay,bounded(p),0).xy;
  return RayField(octDecode(unpack2x16snorm(r.x)),(r.y>>8u)&7u,(r.y&4u) != 0u,(r.y>>16u) != 0u);
}
// Why a pixel must be re-traced whatever its history says (0: no reason):
// 4 never traced, 5 a region or validity boundary next to it, 6 strong
// lensing stretch. Neighbours behind opaque material do not count.
fn criticalRay(p: vec2i) -> u32 {
  let c = oldRay(p);
  if (!c.traced) { return 4u; }
  let offsets = array<vec2i,4>(vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1));
  for (var k = 0u; k < 4u; k++) {
    let q = p+offsets[k];
    if (((u32(max(oldPoint(q).w,1.0))-1u)&128u) != 0u) { continue; }
    let n = oldRay(q);
    if (n.valid != c.valid || n.region != c.region) { return 5u; }
    if (c.valid && length(n.dir-c.dir) > R.stretch) { return 6u; }
  }
  return 0u;
}
// The critical-ray reason of this pixel (1: not classified, a fresh pixel).
var<private> criticalReason: u32 = 1u;
// Where in last frame's image the scattering point goal of class klass was.
// status 0, or why it cannot be said: 6 the search left the class, 7 a
// degenerate gradient, 8 outside the image, 9 too few donors of the class,
// 10 the donors' point is not the goal. mask: the donors of the class among
// the four texels around uv; masked: some were left out.
struct Located { uv: vec2f, donor: vec3f, mask: u32, support: f32, masked: bool, status: u32 }
fn locate(p: vec2i, goal: vec3f, klass: f32) -> Located {
  var found = Located(vec2f(p),vec3f(0.0),0u,0.0,false,0u);
  // Gauss-Newton search from the pixel itself.
  var uv = vec2f(p);
  let iterations = select(2u,u32(max(R.iterations,1.0)),R.iterations>.5);
  for (var iteration = 0u; iteration < iterations; iteration++) {
    let q = bounded(vec2i(round(uv)));
    let c = oldPoint(q);
    if (floor(c.w) != floor(klass)) { found.status = 6u; return found; }
    var position = c.xyz;
    var origin = vec2f(q);
    var dx = vec3f(0.0);
    var dy = vec3f(0.0);
    var bilinear = false;
    if (R.iterations>.5) {
      let lo = vec2i(floor(uv));
      let f = fract(uv);
      let a = oldPoint(lo);
      let b = oldPoint(lo+vec2i(1,0));
      let c0 = oldPoint(lo+vec2i(0,1));
      let d = oldPoint(lo+vec2i(1,1));
      if (floor(a.w)==floor(klass) && floor(b.w)==floor(klass)
          && floor(c0.w)==floor(klass) && floor(d.w)==floor(klass)) {
        position = mix(mix(a.xyz,b.xyz,f.x),mix(c0.xyz,d.xyz,f.x),f.y);
        origin = uv;
        dx = mix(b.xyz-a.xyz,d.xyz-c0.xyz,f.y);
        dy = mix(c0.xyz-a.xyz,d.xyz-b.xyz,f.x);
        bilinear = true;
      }
    }
    let error = goal-position;
    if (dot(error,error) < 1e-10) { break; }
    if (!bilinear) {
      dx = pointSlope(q,c,vec2i(1,0));
      dy = pointSlope(q,c,vec2i(0,1));
    }
    let xx = dot(dx,dx)+1e-9;
    let xy = dot(dx,dy);
    let yy = dot(dy,dy)+1e-9;
    let determinant = xx*yy-xy*xy;
    if (determinant < 1e-12) { found.status = 7u; return found; }
    let ex = dot(dx,error);
    let ey = dot(dy,error);
    let correction = vec2f(yy*ex-xy*ey,xx*ey-xy*ex)/determinant;
    uv = clamp(origin+correction,vec2f(p)-vec2f(R.radius),vec2f(p)+vec2f(R.radius));
  }
  found.uv = uv;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(R.size)-vec2f(1.0))) { found.status = 8u; return found; }
  let lo = vec2i(floor(uv));
  let frac = fract(uv);
  let weights = vec4f((1.0-frac.x)*(1.0-frac.y),frac.x*(1.0-frac.y),
    (1.0-frac.x)*frac.y,frac.x*frac.y);
  let offsets = array<vec2i,4>(vec2i(0,0),vec2i(1,0),vec2i(0,1),vec2i(1,1));
  for (var k = 0u; k < 4u; k++) {
    if (weights[k] < 1e-5) { continue; }
    let value = oldPoint(bounded(lo+offsets[k]));
    if (floor(value.w) != floor(klass)) {
      found.masked = true;
      continue;
    }
    found.support += weights[k];
    found.mask |= 1u<<k;
    found.donor += weights[k]*value.xyz;
  }
  if (found.masked) {
    if (found.support<R.support) { found.status = 9u; return found; }
    found.donor /= max(found.support,1e-6);
  }
  let relativeScale = max(distance(goal,R.camera),1.0);
  if (distance(found.donor,goal) > R.tolerance*relativeScale) { found.status = 10u; }
  return found;
}
// What an unrefreshed pixel needs, from its history alone: 1 a search for
// its medium in last frame's image, 2 nothing (plain sky, which keeps last
// frame's value), or the reason it must be re-traced: 3 no usable history,
// 4 sky that carries an overlay, 13 a critical ray.
fn classify(p: vec2i, prior: vec4f) -> u32 {
  criticalReason = 2u;
  if (R.historyReady < 0.5 || prior.w < 0.5) { return 3u; }
  let kind = u32(prior.w)-1u;
  criticalReason = 3u;
  if ((kind&64u) != 0u) { return 3u; }
  criticalReason = 0u;
  if ((kind&128u) == 0u) {
    criticalReason = criticalRay(p);
    if (criticalReason != 0u) { return 13u; }
  }
  if ((kind&16u) != 0u) { return 1u; }
  // Ordinary sky has no scattering point. Its escaped direction advances
  // at display rate and samples the cube once; ordered topology is repaired.
  let oldFront = textureLoad(previousFront,p,0);
  return select(2u,4u,max(oldFront.r,max(oldFront.g,oldFront.b)) > 1e-5);
}
// The nearest pixel the march refreshed this frame whose scattering point is
// of the class of prior, now and a frame ago: its change over the frame
// stands in for this pixel's. found is false when there is none nearby.
struct Anchor { pixel: vec2i, point: vec3f, found: bool }
fn findAnchor(p: vec2i, prior: vec4f) -> Anchor {
  // In turn: the pixel's own 2x4 interleave cell; when only one cell in
  // four is refreshed (idle), the eight cells around it at the refreshed
  // in-cell position; then the 7x7 block around the pixel.
  let base = p-vec2i(p.x&1,p.y&3);
  let phase = i32(R.refresh.y);
  let inCell = vec2i(phase&1,(phase>>1)&3);
  let cells = array<vec2i,8>(vec2i(-2,0),vec2i(2,0),vec2i(0,-4),vec2i(0,4),
    vec2i(-2,-4),vec2i(2,-4),vec2i(-2,4),vec2i(2,4));
  var anchor = Anchor(p,prior.xyz,false);
  var best = 1e30;
  for (var k = 0u; k < 65u; k++) {
    var q = p;
    if (k < 8u) {
      q = base+vec2i(i32(k&1u),i32(k>>1u));
      if (any(q >= vec2i(R.size))) { continue; }
    } else if (k < 16u) {
      if (k == 8u && best < 1e20) { break; }
      if (R.refresh.z < 0.0) { continue; }
      q = base+cells[k-8u]+inCell;
      if (any(q < vec2i(0)) || any(q >= vec2i(R.size))) { continue; }
    } else {
      if (k == 16u && best < 1e20) { break; }
      let n = i32(k-16u);
      q = bounded(p+vec2i(n%7-3,n/7-3));
    }
    if (!selected(q)) { continue; }
    if (!fresh(q)) { continue; }
    let candidate = textureLoad(currentPoint,q,0);
    if (floor(candidate.w) != floor(prior.w) || floor(oldPoint(q).w) != floor(prior.w)) {
      continue;
    }
    let delta = vec2f(q-p);
    let d = dot(delta,delta);
    if (d < best) {
      best = d;
      anchor = Anchor(q,candidate.xyz,true);
    }
  }
  return anchor;
}
// Returns 0 for a pixel the march refreshed this frame, 1 for a reprojected
// one, 2 for plain sky, 3 to 13 for a rejection (the reason, 12 a result
// that is not finite, 13 a critical ray; the pixel is queued for an exact
// repair) and 16 outside the image.
// Every case ends in the one write at the bottom: the GPU runs a block of
// pixels in step, so each further copy of it would be paid by all of them.
fn projectPixel(pixel: vec2u) -> u32 {
  if (any(pixel >= R.size)) { return 16u; }
  let p = vec2i(pixel);
  // What the march left here: this frame's result on a fresh pixel, else
  // last frame's, which stays as the placeholder of a rejected pixel until
  // the queued repair overwrites it.
  var medium = textureLoad(currentFront,p,0);
  var point = textureLoad(currentPoint,p,0);
  let prior = oldPoint(p);
  var status = 0u;
  if (!fresh(p)) {
    status = classify(p,prior);
    if (status == 2u) {
      medium = textureLoad(previousFront,p,0);
      point = prior;
    }
  }
  if (status == 1u) {
    // The scattering point to find in last frame's image. The camera's
    // change comes from the anchor's world displacement, without projecting
    // a bent ray as a pinhole direction; under axial motion from the
    // rotation itself, which needs no anchor. Material-only motion keeps the
    // previous scattering location as the target.
    let anchor = findAnchor(p,prior);
    var goalPoint = prior.xyz;
    if ((R.enabled&4u) != 0u) {
      goalPoint = vec3f(dot(R.rotate0.xyz,prior.xyz),dot(R.rotate1.xyz,prior.xyz),
        dot(R.rotate2.xyz,prior.xyz));
    } else if (!anchor.found) {
      status = 5u;
    } else if (R.motion > 0.01) { goalPoint += anchor.point-oldPoint(anchor.pixel).xyz; }
    if (status == 1u) {
      // Captured rays include static topology. Do not orbit that overlay
      // with the material; it still receives geometric camera reprojection.
      let dt = select(R.delta,0.0,((u32(max(prior.w,1.0))-1u)&32u) != 0u);
      let was = locate(p,advect(goalPoint,-dt),prior.w);
      let uv = was.uv;
      if (was.status != 0u) {
        status = was.status;
      } else {
        // Last frame's medium at uv: over the matching donors only when
        // some were masked out, else one bilinear fetch.
        let lo = vec2i(floor(uv));
        let frac = fract(uv);
        let weights = vec4f((1.0-frac.x)*(1.0-frac.y),frac.x*(1.0-frac.y),
          (1.0-frac.x)*frac.y,frac.x*frac.y);
        let offsets = array<vec2i,4>(vec2i(0,0),vec2i(1,0),vec2i(0,1),vec2i(1,1));
        var history = vec4f(0.0);
        if (was.masked) {
          for (var k = 0u; k < 4u; k++) {
            if ((was.mask&(1u<<k))!=0u) {
              history += weights[k]*textureLoad(previousFront,bounded(lo+offsets[k]),0);
            }
          }
          history /= max(was.support,1e-6);
        } else {
          history = textureLoad(previousFront,lo,0);
          if (any(frac>vec2f(1e-6))) {
            history = textureSampleLevel(previousFront,historySampler,
              (uv+vec2f(0.5))/vec2f(R.size),0.0);
          }
        }
        // The history must change its transmittance the way the anchor did
        // (not at all without an anchor).
        let oldTotalT = clamp(abs(textureLoad(previousFront,p,0).a),0.0,1.0);
        let totalT = clamp(abs(history.a),0.0,1.0);
        var expected = oldTotalT;
        if (anchor.found) {
          expected = clamp(oldTotalT+abs(textureLoad(currentFront,anchor.pixel,0).a)
            -abs(textureLoad(previousFront,anchor.pixel,0).a),0.0,1.0);
        }
        if (abs(totalT-expected) > R.transmission) {
          status = 11u;
        } else {
          medium = vec4f(history.rgb,-max(totalT,1e-3));
          point = vec4f(advect(was.donor,dt),prior.w);
        }
      }
    }
  }
  // A scattering point or a medium that is not finite must not be kept. The
  // search of every pixel that reads such a point comes out not finite too:
  // it takes its medium from a meaningless place, keeps the point and hands
  // both on, and the next refresh of a pixel lasts one frame. One such point
  // inside the window grew to 50,000 pixels in 30 s. Rejected here, the
  // pixel and the neighbours whose search read it are re-traced instead.
  if ((status == 1u || status == 2u) && !(finite(medium) && finite(vec4f(point.xyz,0.0)))) {
    status = 12u;
  }
  put(pixel,medium,point);
  return status;
}
var<workgroup> localStats: array<atomic<u32>,16>;
var<workgroup> localClassStats: array<atomic<u32>,32>;
var<workgroup> localCritical: array<atomic<u32>,8>;
var<workgroup> localRepairCount: atomic<u32>;
var<workgroup> localRepairs: array<u32,64>;
var<workgroup> repairBase: u32;
// Counters and queue appends are gathered per workgroup first, so each
// group touches the global atomics once.
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let status = projectPixel(id.xy);
  if (status < 16u) {
    if ((R.enabled&2u) != 0u) {
      atomicAdd(&localStats[status],1u);
      if (criticalReason != 1u) { atomicAdd(&localCritical[criticalReason],1u); }
      if (status>=3u) {
        let prior = textureLoad(previousPoint,id.xy,0).w;
        let geometry = prior>=.5 && ((u32(max(prior,1.0))-1u)&32u)!=0u;
        atomicAdd(&localClassStats[select(16u,0u,geometry)+status],1u);
      }
    }
    if (status >= 3u) {
      let rank = atomicAdd(&localRepairCount,1u);
      localRepairs[rank] = id.y*R.size.x+id.x;
    }
  }
  workgroupBarrier();
  if (lane == 0u) {
    for (var k = 0u; k < 16u; k++) {
      let n = atomicLoad(&localStats[k]);
      if (n>0u) { atomicAdd(&counters[k],n); }
    }
    if ((R.enabled&2u)!=0u) {
      for (var k = 0u; k < 8u; k++) {
        let n = atomicLoad(&localCritical[k]);
        if (n>0u) { atomicAdd(&counters[16u+k],n); }
      }
      for (var k = 0u; k < 32u; k++) {
        let n = atomicLoad(&localClassStats[k]);
        if (n>0u) { atomicAdd(&counters[24u+k],n); }
      }
    }
    let count = atomicLoad(&localRepairCount);
    repairBase = atomicAdd(&repairQueue.count,count);
    let available = repairQueue.capacity-min(repairBase,repairQueue.capacity);
    atomicAdd(&repairQueue.overflow,count-min(count,available));
  }
  workgroupBarrier();
  if (lane < atomicLoad(&localRepairCount) && repairBase+lane < repairQueue.capacity) {
    repairQueue.items[repairBase+lane] = localRepairs[lane];
  }
}
`;
