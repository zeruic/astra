import { DEPTH_W } from './debris-depth';
import { DISK_MEDIUM_W } from './disk-medium';
import { TEMPORAL_W } from './temporal-sampling';
import { HELPERS_W, OCT_W, REGION_W } from './common';
import { EXTENSION_W } from './extension';
import { GEO_KERR_W, GEO_UNIFORMS_W, THIN_DISK_W } from './geodesic';
import { WORK_QUEUE_LOCAL_SIZE, WORK_QUEUE_STRUCT_W } from './work-queue';
import { SKY_N } from '../types';

/*
 * The march: Astra's production renderer.
 *
 * Each pixel's photon is traced backwards through Kerr–Newman spacetime
 * (wgsl/geodesic.ts) and, inside every accepted geodesic chord, the
 * volumetric accretion medium is integrated front to back in material
 * substeps. The medium itself is wgsl/disk-medium.ts, which is adapted from
 * the NPGS disk shader and carries that project's licence (GPL-3.0); this
 * file holds the march around it.
 *
 * Outputs per pixel: the escape-direction field gRay (stars, reprojection),
 * the whole medium in inlineFront, the medium in front of each of the three
 * rock depth buckets (bucketPrefixOut, wgsl/debris-depth.ts) with the
 * bucket metadata (bucketInfoOut), and in the temporal variant the
 * scattering point (wgsl/temporal-sampling.ts). The bucket compose pass
 * interleaves the rock layers with the medium afterwards.
 *
 * Pipelines built from this source (renderer.ts): the base and the temporal
 * march (TEMPORAL_REFRESH), and the stable star field's geometry trace
 * (MATERIAL_MARCH off, material functions removed: stable-star-field.ts).
 */

const MARCH_BINDINGS_W = /* wgsl */ `
// The material march; false only for the stable star field's geometry trace,
// which keeps unstretched far-field steps and skips the per-ray set-up of
// the depth buckets and the ray cone.
override MATERIAL_MARCH: bool = false;
// The temporal variant (TAA frames and their exact repairs): per-pixel
// refresh and the scattering points for the world-space reprojection.
override TEMPORAL_REFRESH: bool = false;
${WORK_QUEUE_STRUCT_W}
// Exact repairs read their pixels here (traceMode 3, repair-queue.ts).
@group(0) @binding(1) var<storage, read> workQueue: WorkQueueRead;
@group(0) @binding(2) var bucketPrefixOut: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var bucketInfoOut: texture_storage_2d_array<rg32uint, write>;
@group(0) @binding(4) var gRay: texture_storage_2d<rg32uint, write>;
@group(0) @binding(6) var inlineSky: texture_cube<f32>;
@group(0) @binding(7) var inlineSkySampler: sampler;
@group(0) @binding(8) var inlineNoiseTex: texture_3d<f32>;
@group(0) @binding(9) var inlineNoiseSampler: sampler;
/* Material uniform I (binding 11): 22 f32, 88 bytes, no padding. Written
   by frame() in renderer.ts; the exact repairs (repair-queue.ts) copy
   it with exact = 1, the stable star field copies it as is.
     offset  0  tempK, bright, materialTime, debrisPhase
            16  beam, grav, camLapse, pivotOmega
            32  hazeKeep, pixelAngle, cameraStatic, exact
            48  noiseLodBias, crustStrength, stableDistance, stableWidth
            64  filterDistance, filterWidth, refreshCount, refreshPhase
            80  materialScale, cellOfFour
   refreshCount of the eight pixels of each 2x4 cell are marched per frame,
   the phase advancing every frame (main). cellOfFour: -1 refreshes every
   cell; 0 to 3 only one cell (x + 2y) of every 2x2 block of cells, a
   quarter of the share (the idle refresh).
   cameraStatic: 1 while the pose holds this frame. exact: 1 marches every
   pixel (no per-pixel refresh): history resets, idle accumulation, captures,
   TAA off, validation exact mode, full-refresh zoom. */
struct InlineUni {
  tempK: f32, bright: f32, materialTime: f32, debrisPhase: f32,
  beam: f32, grav: f32, camLapse: f32, pivotOmega: f32,
  hazeKeep: f32, pixelAngle: f32, cameraStatic: f32, exact: f32,
  noiseLodBias: f32, crustStrength: f32, stableDistance: f32, stableWidth: f32,
  filterDistance: f32, filterWidth: f32, refreshCount: f32, refreshPhase: f32,
  materialScale: f32, cellOfFour: f32,
}
@group(0) @binding(11) var<uniform> I: InlineUni;
@group(0) @binding(14) var bakedOctavesLo: texture_3d<f32>;
@group(0) @binding(15) var bakedOctavesMid: texture_3d<f32>;
@group(0) @binding(16) var bakedOctavesHi: texture_3d<f32>;
// The whole medium: radiance and the negated final transmittance.
@group(0) @binding(17) var inlineFront: texture_storage_2d<rgba16float, write>;
// The previous frame's final escape-direction field (gRayFinal, copied after
// every frame). Differences between neighbours inside the same 8x8 tile give
// the direction gradient: the ray cone of the noise footprint, the star
// direction without this frame's jitter, and the sky footprint LOD.
@group(0) @binding(19) var gRayPrev: texture_2d<u32>;
@group(0) @binding(20) var crustMoments: texture_3d<f32>;
@group(0) @binding(21) var octaveSecondLo: texture_3d<f32>;
@group(0) @binding(22) var octaveSecondMid: texture_3d<f32>;
@group(0) @binding(23) var octaveSecondHi: texture_3d<f32>;
var<private> noiseLogFootprint: f32 = -32.0;
var<private> rayConeAngle: f32 = 0.0;
var<private> stableRayPhase: f32 = 0.5;
var<private> stablePhaseChosen: bool = false;
fn noiseMip(texelsPerUnit: f32) -> f32 {
  return max(0.0,noiseLogFootprint+log2(texelsPerUnit)+I.noiseLodBias);
}
struct RayField { dir: vec3f, region: u32, valid: bool, word: u32, traced: bool }
fn rayFieldAt(p: vec2i, dims: vec2i) -> RayField {
  let r = textureLoad(gRayPrev,clamp(p,vec2i(0),dims-vec2i(1)),0).xy;
  // traced: a frame stamp is present, i.e. this is a marched pixel and not
  // the cleared texture after a target reallocation.
  return RayField(octDecode(unpack2x16snorm(r.x)),(r.y>>8u)&7u,(r.y&4u) != 0u,r.x,
    (r.y>>16u) != 0u);
}
/* One axis of that gradient: central where both same-tile, same-region
   neighbours exist, one-sided at a tile edge, none (w = 0) when the field is
   unavailable — first frame after a resize, or a neighbour that ended in a
   different sky region. */
fn rayFieldSlope(c: RayField, p: vec2i, axis: vec2i, local: i32, dims: vec2i) -> vec4f {
  let m = rayFieldAt(p-axis,dims);
  let q = rayFieldAt(p+axis,dims);
  let mOk = local > 0 && m.valid && m.region == c.region;
  let qOk = local < 7 && dot(p+axis,axis) < dot(dims,axis) && q.valid && q.region == c.region;
  if (mOk && qOk) { return vec4f(0.5*(q.dir-m.dir),1.0); }
  if (qOk) { return vec4f(q.dir-c.dir,1.0); }
  if (mOk) { return vec4f(c.dir-m.dir,1.0); }
  return vec4f(0.0);
}
// Accumulated path length spent near the photon sphere. Rays forming the
// granulated rim band LINGER there (half-wraps and full wraps at small
// radius) while rays imaging the arcs merely transit, so path-below-radius
// separates the beyond-Nyquist regime precisely where a minimum-radius
// test would blur the whole upper arc. Drives the material/sky LOD fades.
var<private> rayRingPath: f32 = 0.0;
// Broad stream field hoisted to one fetch per geodesic chord: its texel
// pitch is several times the material substep, so per-substep sampling was
// pure redundant bandwidth.
var<private> chordStreamWeight: f32 = 0.0;
// Relativistic transfer factors vary slowly across one RK chord; the march
// evaluates them once at the chord midpoint.
var<private> chordShift: f32 = 1.0;
var<private> chordTemperature: f32 = 1.0;
`;

const WRITE_W = /* wgsl */ `
fn writeOut(gid: vec2u, h0: Hits) {
  var h = h0;
  // Maximal extension: the topology/ring overlay accumulated through the
  // interior sits behind every medium sample in front of the hole (the
  // continuation starts where the exterior march stopped), so it composites
  // here under the current transmittance before the terminal sky.
  if (U.ext > 0.5 && h.capture == 1u) {
    h.inlineRadiance += h.inlineTrans*h.extRGB;
    h.inlineTrans *= h.extT;
  }
  // The escape-direction gradient from the previous march feeds two things.
  // The composite pass rasters catalog stars AFTER the temporal resolve from
  // the direction stored here, so that direction must not carry this frame's
  // sub-pixel jitter or every star shivers in place by up to half a pixel
  // per frame (dense enough inside the window to read as boiling). The
  // first-order correction D(centre) = D(centre+j) - J*j leaves an error of
  // order |D''|*|j|^2 — a thousandth of a pixel even inside the window. The
  // same gradient is the pixel's footprint on the diffuse sky cubemap, which
  // sizes the mip level where lensing packs many texels into one pixel.
  var starDv = select(vec2f(0.0),clamp(h.dir,vec2f(-1.0),vec2f(1.0)),h.esc == 1u);
  var footLod = 0.0;
  var unstable = false;
  var starHold = false;
  var heldWord = 0u;
  if (h.esc == 1u) {
    let gi = vec2i(gid);
    let dims = vec2i(textureDimensions(gRayPrev));
    let c = rayFieldAt(gi,dims);
    // A pixel is unstable when last frame traced it to a different fate:
    // invalid then, valid now, or another sky region. A never-traced
    // previous field (first frame after a reallocation) says nothing — gating
    // on it blanked the whole star layer for a frame on every render-scale
    // step or canvas resize.
    unstable = c.traced && (!c.valid || c.region != h.region);
    if (all(dims == vec2i(textureDimensions(gRay))) && c.valid && c.region == h.region) {
      let sx = rayFieldSlope(c,gi,vec2i(1,0),gi.x&7,dims);
      let sy = rayFieldSlope(c,gi,vec2i(0,1),gi.y&7,dims);
      let foot = max(select(0.0,length(sx.xyz),sx.w > 0.5),
                     select(0.0,length(sy.xyz),sy.w > 0.5));
      // A face-centre texel of the sky cube spans 2/N radians. The -0.5 bias
      // keeps the sharpness the jittered temporal resolve recovers by itself
      // and leaves the unlensed sky (about 1.2 texels per pixel) untouched.
      footLod = max(0.0,log2(max(foot,1e-6)*${(SKY_N / 2).toFixed(1)})-0.5);
      // Never extrapolate across the critical curve, where neighbouring
      // pixels see unrelated sky; the star layer fades out there anyway.
      if (sx.w > 0.5 && sy.w > 0.5 && foot < 0.05) {
        let centre = normalize(octDecode(h.dir)-sx.xyz*U.jitterX-sy.xyz*U.jitterY);
        starDv = clamp(octEncode(centre),vec2f(-1.0),vec2f(1.0));
        // Parked camera: every pixel is still re-marched on the eighth-rate
        // cycle, and the re-traced centre direction differs from last
        // frame's only by trace and 16-bit quantization noise (about 1e-4
        // rad) — yet a few hundredths of a pixel flip the star raster's
        // coverage sub-samples, which reads as sporadic blinking across a
        // dense field. Hold the stored word bit-exactly while the new value
        // sits inside a tenth-of-a-pixel band; any pose change rewrites it.
        if (I.cameraStatic > 0.5 && length(centre-c.dir) < 0.1*max(foot,I.pixelAngle)) {
          starHold = true;
          heldWord = c.word;
        }
      }
    }
  }
  // Rays that skirted the photon sphere compress enormous sky solid angle
  // into one pixel; sample up the mip chain there so the piled-up star
  // images become the film's smooth ring glow instead of static. Window
  // rays use their accumulated azimuthal winding the same way: the
  // critical-curve band winds many times through the interior. The
  // measured footprint takes over wherever the previous frame supplied one.
  let skyLod = max(max(smoothstep(9.0,18.0,rayRingPath)*5.0,
                       smoothstep(8.0,40.0,h.extWind)*4.5),footLod);
  // Star gate for the composite (bits 3-7, 0 = draw, 31 = suppress). The
  // continuous footprint fade lives in the composite's own screen
  // derivatives — a quantized per-pixel LOD here stepped by a quarter mip on
  // a few percent of pixels every frame and made the window's stars blink.
  // The gate only marks what those derivatives cannot see: a pixel whose
  // region (or validity) differs from last frame's is a boundary pixel
  // flipping under the jitter, and its catalog would blink.
  let gateBits = select(0u,31u,unstable);
  var starDirWord = 0u;
  if (h.esc == 1u) { starDirWord = select(packOct16Precise(starDv),heldWord,starHold); }
  // bit 2: escape direction valid; bits 3-7: star gate; bits 8-10: terminal
  // sky region; bits 16-31: frame stamp, by which the advance pass tells
  // pixels this march wrote from stale ones.
  let stamp = u32(U.frameStamp)&0xFFFFu;
  textureStore(gRay,gid,vec4u(starDirWord,
    ((h.esc&1u)<<2u)|(gateBits<<3u)|((h.region&7u)<<8u)|(stamp<<16u),0u,0u));
  if (TEMPORAL_REFRESH) {
    let material = scatteringPointWeight > 1e-7;
    let inverseWeight = 1.0/max(scatteringPointWeight,1e-7);
    let angleWeight = length(scatteringPointSum.xy);
    var point = vec3f(scatteringRadiusSum*inverseWeight*scatteringPointSum.xy/max(angleWeight,1e-7),
      scatteringPointSum.z*inverseWeight);
    let opaqueMaterial = material && h0.inlineTrans.r < 0.015;
    let geometryAnchor = !opaqueMaterial && h.esc != 0u
      && (geometryOverlayTouched
          || (h.capture != 0u && U.topoHorizon+U.topoErgo+U.ringGlow+U.ctcTint > 0.0));
    if (geometryAnchor) { point = octDecode(h.dir); }
    let ambiguous = material && !geometryAnchor && angleWeight < 0.05*scatteringPointWeight;
    // The integer part is a categorical anchor class; the fraction stores diffuse-sky LOD.
    var kind = (h.region&7u)|((h.esc&1u)<<3u)|select(0u,16u,material || geometryAnchor)
      |select(0u,32u,geometryAnchor)|select(0u,64u,ambiguous);
    // Below the existing extension-transmission gate the hidden terminal
    // sky class is irrelevant to material history. It must not turn every
    // opaque grain into a full-rate geometric edge.
    if (opaqueMaterial) { kind = 128u|16u|select(0u,64u,ambiguous); }
    if (abs(U.jitterX)+abs(U.jitterY) > 0.0) {
      let p = vec2i(gid);
      let size = vec2i(textureDimensions(materialPointPrev));
      let old = textureLoad(materialPointPrev,clamp(p,vec2i(0),size-vec2i(1)),0);
      if (u32(old.w) == kind+1u) {
        let xm = textureLoad(materialPointPrev,clamp(p-vec2i(1,0),vec2i(0),size-vec2i(1)),0);
        let xp = textureLoad(materialPointPrev,clamp(p+vec2i(1,0),vec2i(0),size-vec2i(1)),0);
        let ym = textureLoad(materialPointPrev,clamp(p-vec2i(0,1),vec2i(0),size-vec2i(1)),0);
        let yp = textureLoad(materialPointPrev,clamp(p+vec2i(0,1),vec2i(0),size-vec2i(1)),0);
        var dx = vec3f(0.0);
        var dy = vec3f(0.0);
        if (u32(xm.w) == kind+1u && u32(xp.w) == kind+1u) { dx=0.5*(xp.xyz-xm.xyz); }
        if (u32(ym.w) == kind+1u && u32(yp.w) == kind+1u) { dy=0.5*(yp.xyz-ym.xyz); }
        point -= dx*U.jitterX+dy*U.jitterY;
        if (geometryAnchor) { point = normalize(point); }
      }
    }
    // A degenerate ray can leave a direction that is not finite (seen on
    // single window pixels, minutes apart, in idle frames). As a scattering
    // point it would be read by the searches of its neighbours. Stored as
    // ambiguous instead, the pixel is re-traced every frame and is nobody's
    // donor. Read from the bits, as in the reprojection.
    if (any((bitcast<vec3u>(point)&vec3u(0x7f800000u)) == vec3u(0x7f800000u))) {
      point = vec3f(0.0,0.0,1.0);
      kind |= 64u;
    }
    textureStore(materialPointOut,gid,vec4f(point,f32(kind+1u)+clamp(skyLod,0.0,12.0)/16.0));
  }
  // Depth buckets: the medium in front of each rock layer the ray never
  // crossed is the whole march (see bucketCross).
  for (var i = 0u; i < 3u; i++) {
    if ((bucketPending&(1u<<i))!=0u) {
      textureStore(bucketPrefixOut,gid,i32(i),
        vec4f(h0.inlineRadiance,clamp(h0.inlineTrans.r,0.0,1.0)));
    }
  }
  // Bucket metadata. Layer 0: the medium's depth span (the next frame's
  // bucketSpan); layer 1: sky LOD and the capture flag (bucket compose);
  // layer 2: the rock coverage per layer (temporalCritical, next frame).
  let valid = volumeDepthMax>=volumeDepthMin;
  textureStore(bucketInfoOut,gid,0,vec4u(bitcast<u32>(select(0.0,volumeDepthMin,valid)),
    bitcast<u32>(select(0.0,volumeDepthMax,valid)),0u,0u));
  textureStore(bucketInfoOut,gid,1,vec4u(bitcast<u32>(skyLod),h.capture,0u,0u));
  let c0 = textureLoad(bucketColors,vec2i(gid),0,0).a;
  let c1 = textureLoad(bucketColors,vec2i(gid),1,0).a;
  let c2 = textureLoad(bucketColors,vec2i(gid),2,0).a;
  textureStore(bucketInfoOut,gid,2,vec4u(pack4x8unorm(vec4f(c0,c1,c2,0.0)),0u,0u,0u));
  textureStore(inlineFront,gid,vec4f(h.inlineRadiance,-max(h.inlineTrans.r,1e-6)));
}
`;

const TRACE_W = /* wgsl */ `
struct Hits {
  esc: u32, capture: u32, tauStop: u32,
  // Medium radiance and spectral transmittance accumulated front to back.
  inlineRadiance: vec3f, inlineTrans: vec3f,
  dir: vec2f,
  /* Maximal extension: terminal block (0 ours, 1 previous universe,
     2 antiverse, 3 ring, 4 budget), accumulated |dphi| winding for sky LOD,
     and the topology/ring overlay as premultiplied radiance + transmittance
     that sits behind all medium in front of the hole. */
  region: u32, extWind: f32, extRGB: vec3f, extT: vec3f,
}
fn trace(dir: vec3f) -> Hits {
  // One future-directed photon covector supplies both the Hamiltonian path and
  // every conserved quantity.  Negative affine flow follows it from the
  // observer toward the source in the physical +a spacetime.
  var h: Hits;
  h.inlineRadiance = vec3f(0.0);
  h.inlineTrans = vec3f(1.0);
  h.extT = vec3f(1.0);
  let a2c = U.a*U.a;
  var x = U.camPos;
  let initialRadius = kerrRadiusState(x,a2c);
  let received = receivedPhotonCovector(dir);
  let E = max(-received.x,1e-6);
  var p = received.yzw;
  let Er = E;
  // Static-observer normalization gives -p.u_obs=1 and therefore E/lapse=1.
  let lc = E;
  let Lz = x.x*p.y-x.y*p.x;
  var escd = false;
  // Every capture guard breaks to ONE hand-off site below: the interior
  // continuation is a large function and inlining it five times bloated the
  // kernel (measured: the whole march slowed, not just window rays).
  var captured = false;
  var zP = x.z;
  var lastDx = vec3f(0.0);
  var transUB = 1.0;
  var materialPhase = 0.05+0.95*h13(dir*173.0);
  let n = u32(clamp(U.maxSteps, 1.0, 640.0));
  // Each exact quartic result is carried only after all consumers of the old
  // state run.  This changes no capture/material ordering; it only prevents a
  // derivative at that same x from solving the quartic a second time.
  var radiusState = initialRadius;
  for (var i = 0u; i < n; i++) {
    let r = radiusState.r;
    var dlBase = clamp(0.055*r*(0.4+r/(r+3.0)), 0.03, select(1.5, 2.6, r > 20.0 && abs(x.z) > 3.0));
    // Far-field stretch: the material march tolerates slightly coarser
    // weak-field integration; the star field's geometry trace does not.
    if (MATERIAL_MARCH) { dlBase *= 1.0+0.45*smoothstep(7.0,18.0,r); }
    let xP = x;
    let d1 = derivBack(x,p,E,U.a,a2c,radiusState); lastDx = d1.dx;
    let dl = min(dlBase,0.1*max(length(p),E)/max(length(d1.dp),1e-6));
    let rEuler = ksr(x+dl*d1.dx,a2c);
    if (r <= U.captureRadius || rEuler <= U.captureRadius) {
      captured = true;
      break;
    }
    if (r > 16.0) { // weak field: midpoint (RK2) — half the derivative cost
      let xK2 = x+0.5*dl*d1.dx;
      let d2 = derivBack(xK2,p+0.5*dl*d1.dp,E,U.a,a2c,
                         kerrRadiusState(xK2,a2c));
      x += dl*d2.dx; p += dl*d2.dp;
    } else {
      // Each RK trial is checked before its derivative for the same reason as
      // the completed chord: the past-horizon coordinate stiffness can turn
      // one invalid stage into a numerically huge, false outward escape.
      let xK2 = x+0.5*dl*d1.dx;
      let radiusK2 = kerrRadiusState(xK2,a2c);
      if (radiusK2.r <= U.captureRadius) {
        captured = true;
        break;
      }
      let d2 = derivBack(xK2,p+0.5*dl*d1.dp,E,U.a,a2c,radiusK2);
      let xK3 = x+0.5*dl*d2.dx;
      let radiusK3 = kerrRadiusState(xK3,a2c);
      if (radiusK3.r <= U.captureRadius) {
        captured = true;
        break;
      }
      let d3 = derivBack(xK3,p+0.5*dl*d2.dp,E,U.a,a2c,radiusK3);
      let xK4 = x+dl*d3.dx;
      let radiusK4 = kerrRadiusState(xK4,a2c);
      if (radiusK4.r <= U.captureRadius) {
        captured = true;
        break;
      }
      let d4 = derivBack(xK4,p+dl*d3.dp,E,U.a,a2c,radiusK4);
      x += dl/6.0*(d1.dx+2.0*d2.dx+2.0*d3.dx+d4.dx);
      p += dl/6.0*(d1.dp+2.0*d2.dp+2.0*d3.dp+d4.dp);
    }
    let nextRadius = kerrRadiusState(x,a2c);
    let rn = nextRadius.r;
    if (U.hr < 0.001) {
      // Razor-thin disk (THIN_DISK_W): a midplane crossing inside the disk,
      // where a circular orbit exists, attenuates the transmittance bound.
      if (zP*x.z < 0.0) {
        let t = zP/(zP-x.z);
        let xh = mix(xP, x, t);
        let rho2 = xh.x*xh.x+xh.y*xh.y;
        let rb = sqrt(max(rho2-a2c, 0.0));
        if (rb >= U.diskIn && rb <= U.diskOut) {
          let sq = sqrt(rb);
          var den = rb*sq-3.0*sq+2.0*U.a;
          if (U.q2 > 0.0) {
            let sk = sqrt(max(rb-U.q2,1e-6));
            den = rb*rb-3.0*rb+2.0*U.q2+2.0*U.a*sk;
          }
          if (den > 1e-4) {
            transUB *= 1.0 - AL_MIN*cachedSurfaceFades(rb);
            if (transUB < 0.05) { h.tauStop = 1u; return h; }
          }
        }
      }
    } else if (h.tauStop == 0u) {
      inlineMarchChord(&h,xP,x,Er,Lz,lc,&materialPhase);
    }
    zP = x.z;
    if (rn <= U.captureRadius || rn < 0.5) {
      captured = true;
      break;
    }
    if (rn < 4.6) { rayRingPath += dl; }
    // Topology overlay, exterior part: rays that skirt the hole without
    // entering it still cross the outer ergosurface (r < 2). The sign
    // change of r^2 - 2r + q^2 + a^2 cos^2(theta) between the chord ends
    // marks the crossing; the shell composites in ray order right here,
    // behind the medium already accumulated and in front of what follows.
    if (U.ext > 0.5 && U.topoErgo > 0.0 && r < 2.2) {
      let gP = r*r-2.0*r+U.q2+a2c*xP.z*xP.z/(r*r);
      let gN = rn*rn-2.0*rn+U.q2+a2c*x.z*x.z/(rn*rn);
      if (gP*gN < 0.0) {
        let thetaE = acos(clamp(x.z/rn,-1.0,1.0));
        let edgeE = clamp(1.0-abs(gN-gP)/(0.35*dl+1e-6),0.0,1.0);
        let shellE = topoShell(TopoAcc(h.inlineRadiance,h.inlineTrans),2u,
                               thetaE,kerrSchildPhi(x,rn,U.a),edgeE);
        h.inlineRadiance = shellE.rgb;
        h.inlineTrans = shellE.tr;
        if (TEMPORAL_REFRESH) { geometryOverlayTouched = true; }
      }
    }
    radiusState = nextRadius;
    if (rn > U.esc && dot(x, lastDx) > 0.0) { escd = true; break; }
  }
  if (captured) {
    // (x, p) is the last accepted exterior state: the guard fired either
    // before a step (state unchanged) or after a completed step that landed
    // inside the surface but still well outside r+.
    h.capture = 1u;
    if (U.ext > 0.5 && max(h.inlineTrans.r,max(h.inlineTrans.g,h.inlineTrans.b)) > 0.015) {
      extendRay(&h,x,p,E);
    }
    return h;
  }
  if (escd) {
    h.esc = 1u;
    h.dir = octEncode(compactKerrEscapeDirection(x,p,E,U.a,a2c,radiusState));
  }
  return h;
}

@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u,
        @builtin(workgroup_id) workgroupId: vec3u,
        @builtin(local_invocation_index) localIndex: u32,
        @builtin(num_workgroups) workgroupCount: vec3u) {
  let outDims = textureDimensions(gRay);
  var outPixel = gid.xy;
  var fullPixel = outPixel;
  var fullDims = outDims;
  if (U.traceMode > 2.5) {
    // Exact repairs: one queued pixel per invocation (repair-queue.ts).
    fullDims = vec2u(u32(U.fullWidth),u32(U.fullHeight));
    let groupIndex = workgroupId.y*workgroupCount.x+workgroupId.x;
    let queueIndex = groupIndex*${WORK_QUEUE_LOCAL_SIZE}u+localIndex;
    let accepted = min(workQueue.count,workQueue.capacity);
    if (queueIndex >= accepted) { return; }
    let packedPixel = workQueue.items[queueIndex];
    fullPixel = vec2u(packedPixel%fullDims.x,packedPixel/fullDims.x);
    outPixel = fullPixel;
  } else if ((outPixel.x >= outDims.x || outPixel.y >= outDims.y)
             && (!TEMPORAL_REFRESH || I.exact > 0.5)) {
    // A per-pixel refresh dispatch is checked after its remap below.
    return;
  }
  if (TEMPORAL_REFRESH && I.exact < 0.5) {
    // Per-pixel refresh: the dispatch covers count/8 of the pixels, phase
    // selects which, interleaved in 2x4 blocks.
    let count = u32(I.refreshCount);
    let phase = u32(I.refreshPhase);
    if (count == 1u && I.cellOfFour >= 0.0) {
      // Idle refresh: the dispatch covers one cell of every 2x2 block.
      let which = u32(I.cellOfFour);
      let cell = outPixel*2u+vec2u(which&1u,which>>1u);
      outPixel = cell*vec2u(2,4)+vec2u(phase&1u,(phase>>1u)&3u);
    } else if (count == 1u) {
      outPixel = outPixel*vec2u(2,4)+vec2u(phase&1u,(phase>>1u)&3u);
    } else if (count == 2u) {
      outPixel = outPixel*2u+vec2u(phase&1u,(phase>>1u)&1u);
    } else if (count == 4u) {
      outPixel.x = outPixel.x*2u+(phase&1u);
    } else if (count != 8u) {
      let slot = outPixel.x%count;
      let p = (phase+(slot*8u+count-1u)/count)&7u;
      outPixel = vec2u(outPixel.x/count,outPixel.y)*vec2u(2,4)+vec2u(p&1u,p>>1u);
    }
    fullPixel = outPixel;
    if (any(outPixel >= outDims)) { return; }
  }
  rayConeAngle = I.pixelAngle;
  if (MATERIAL_MARCH) {
    bucketInit(outPixel);
    // Ray cone of the noise footprint: the lensed pixel footprint from the
    // previous frame's direction gradient, between one and two pixels.
    let p = vec2i(outPixel);
    let dims = vec2i(outDims);
    let c = rayFieldAt(p,dims);
    if (c.valid && c.traced) {
      let dx = rayFieldSlope(c,p,vec2i(1,0),p.x&7,dims);
      let dy = rayFieldSlope(c,p,vec2i(0,1),p.y&7,dims);
      if (dx.w > 0.5 && dy.w > 0.5) {
        rayConeAngle = clamp(sqrt(length(cross(dx.xyz,dy.xyz))),
          I.pixelAngle,2.0*I.pixelAngle);
      }
    }
  }
  let h = trace(rayDir(fullPixel, fullDims));
  writeOut(outPixel, h);
}
`;

export const INLINE_VOLUME_W = `// ASTRA march: Kerr-Newman geodesics with the inline volumetric medium.
${GEO_UNIFORMS_W}${MARCH_BINDINGS_W}${TEMPORAL_W}${DEPTH_W}
${HELPERS_W}
${REGION_W}
${OCT_W}
${THIN_DISK_W}${GEO_KERR_W}${DISK_MEDIUM_W}${WRITE_W}${EXTENSION_W}${TRACE_W}`;
