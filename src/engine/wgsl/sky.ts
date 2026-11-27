import { HELPERS_W } from './common';

/* Procedural deep-sky bake: galaxy band + deep-sky nebulae, written once into
   an HDR cubemap whenever the environment parameters change. Compact catalog
   stars are deliberately absent: the final native-resolution composite draws
   them analytically so adaptive rendering and cubemap mips cannot pixelate
   their silhouettes. */
export const SKY_W = /* wgsl */ `
struct SkyU {
  galM: mat3x3f, padStarDensity: f32, galB: f32, pxA: f32,
  nebD: f32, nebS: f32, pad0: f32, pad1: f32, pad2: f32,
}
struct SkyCenters {
  count: u32, pad0: u32, pad1: u32, pad2: u32,
  /** xyz = anchor direction, w = angular radius in radians. */
  c: array<vec4f, 10>,
}
@group(0) @binding(0) var<uniform> SU: SkyU;
@group(0) @binding(1) var outSky: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(2) var astronomicalSky: texture_2d<f32>;
@group(0) @binding(3) var astronomicalSamp: sampler;
@group(0) @binding(4) var<uniform> SC: SkyCenters;
${HELPERS_W}
/* GPU-baked volume-integrated clouds in a transparent equirectangular
   atlas (synthesized by nebula-bake; formerly a shipped PNG whose
   fetch-failure procedural fallback lived here). RGB stores display-encoded
   emitted radiance and alpha the integrated optical depth. No photographic
   sky, survey grain, contour extraction or analytic shell survives into
   this texture. */
fn volumetricAtlas(d: vec3f) -> vec4f {
  // Select the nearest baked cloud and scale only its local gnomonic
  // tangent coordinates. At 1x this is exactly the identity; at other sizes
  // it keeps every anchor fixed and still performs one atlas lookup.
  if (SC.count == 0u) { return vec4f(0.0); }
  var center = SC.c[0].xyz;
  var radius = SC.c[0].w;
  var nearest = dot(d,center);
  for (var i = 1u; i < SC.count; i++) {
    let n = dot(d,SC.c[i].xyz);
    if (n > nearest) { center = SC.c[i].xyz; radius = SC.c[i].w; nearest = n; }
  }
  let scale = clamp(SU.nebS,0.3,2.5);
  // 1.354x the angular radius reproduces the retired constant (0.52 at
  // the old 22-degree patches): margin for the turbulent silhouette.
  let supportAngle = min(radius*1.354*scale+0.055,1.35);
  if (nearest < cos(supportAngle)) { return vec4f(0.0); }
  let tangent = d/max(nearest,0.12)-center;
  let sampleDirection = normalize(center+tangent/scale);
  let lon = atan2(sampleDirection.z,sampleDirection.x);
  let lat = asin(clamp(sampleDirection.y,-1.0,1.0));
  let uv = vec2f(fract(0.5-lon/6.28318530718),0.5-lat/3.14159265359);
  let atlas = textureSampleLevel(astronomicalSky,astronomicalSamp,uv,0.0);
  return vec4f(pow(max(atlas.rgb,vec3f(0.0)),vec3f(2.2)),atlas.a);
}
/* A clean but internally structured galaxy. Every stochastic term remains
   gated by a latitude envelope: empty sky and the celestial poles therefore
   stay free of the photographic grain/radial residue of the rejected survey
   raster. The narrow stellar banks, broken clouds and warped dust lane avoid
   reading as one diffuse smoke streak. */
fn cleanGalaxy(d: vec3f) -> vec3f {
  let warp0 = fbm(d*2.35+vec3f(17.4,5.1,29.7));
  let warp1 = fbm(d*6.8+vec3f(41.7,12.8,3.6));
  let warp = (warp0-0.47)*0.048+(warp1-0.47)*0.012;
  let sl = d.y+warp;
  let halo = exp(-sl*sl*38.0);
  let disk = exp(-sl*sl*150.0);

  // A broad population term keeps the band recognisably stellar rather than
  // reducing it to isolated gas blobs. Two finer scales break that population
  // into banks and knots without adding any sky-wide grain.
  let mass0 = fbm(d*3.7+vec3f(4.7,21.3,9.2));
  let mass1 = fbm(d*9.4+vec3f(31.8,2.4,17.1));
  let mass2 = fbm(d*21.0+vec3f(13.9,27.6,44.1));
  let occupancy = smoothstep(0.27,0.70,mass0);
  let banks = occupancy*(0.32+0.68*smoothstep(0.34,0.65,mass1));
  let knots =
    smoothstep(0.51,0.71,mass2+mass1*0.13)
    *smoothstep(0.30,0.62,mass0);

  // A much thinner, independently warped absorber splits the luminous banks.
  // Clumpy opacity prevents the lane becoming a mechanically uniform stripe.
  let dustWarp = (fbm(d*7.2+vec3f(11.6,38.2,6.4))-0.47)*0.024;
  let dustProfile = exp(-(sl+dustWarp)*(sl+dustWarp)*760.0);
  let dustClumps = smoothstep(
    0.38,0.64,
    mix(
      fbm(d*5.9+vec3f(7.3,18.1,42.6)),
      fbm(d*13.1+vec3f(29.4,3.8,14.7)),
      0.34,
    ),
  );
  let dustLane = dustProfile*(0.46+0.48*dustClumps);

  let coreDir = normalize(vec3f(0.94,0.035,0.34));
  let coreAngle = acos(clamp(dot(d,coreDir),-1.0,1.0));
  let core =
    exp(-coreAngle*coreAngle*20.0)*exp(-sl*sl*30.0)
    +exp(-coreAngle*coreAngle*6.0)*exp(-sl*sl*16.0)*0.05;
  let coreWarmth = exp(-coreAngle*coreAngle*4.5);
  let bandColor = mix(
    vec3f(0.39,0.45,0.61),
    vec3f(0.68,0.46,0.29),
    clamp(coreWarmth*0.78+smoothstep(0.54,0.76,mass1)*0.22,0.0,1.0),
  );
  var galaxy =
    halo*(0.32+0.68*warp0)*vec3f(0.0017,0.0022,0.0042)
    +disk*(0.022+0.31*banks+0.22*knots)*bandColor
    +core*(0.38+0.62*banks)*vec3f(0.92,0.58,0.30)*0.54;
  galaxy *= 1.0-dustLane;
  return galaxy;
}
fn skyGen(d0: vec3f) -> vec4f {
  let d = normalize(SU.galM*d0);
  let volume = volumetricAtlas(d);
  let nebulaStrength = clamp(SU.nebD,0.0,2.0);
  let volumeAlpha =
    1.0-pow(max(1.0-volume.a,0.0001),nebulaStrength);
  var authored = vec3f(0.0008,0.0009,0.0012)
    +cleanGalaxy(d)*SU.galB;
  authored *= 1.0-volumeAlpha*0.72;
  authored += volume.rgb*nebulaStrength*1.18;
  let starTransmission = 1.0-volumeAlpha*0.82;
  return vec4f(authored,starTransmission);
}
fn faceDir(f: u32, s: f32, t: f32) -> vec3f {
  switch f {
    case 0u: { return vec3f(1.0,-t,-s); }
    case 1u: { return vec3f(-1.0,-t,s); }
    case 2u: { return vec3f(s,1.0,t); }
    case 3u: { return vec3f(s,-1.0,-t); }
    case 4u: { return vec3f(s,-t,1.0); }
    default: { return vec3f(-s,-t,-1.0); }
  }
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let N = textureDimensions(outSky).x;
  if (gid.x >= N || gid.y >= N) { return; }
  let s = (f32(gid.x)+0.5)/f32(N)*2.0-1.0;
  let t = (f32(gid.y)+0.5)/f32(N)*2.0-1.0;
  let d = normalize(faceDir(gid.z, s, t));
  textureStore(outSky, gid.xy, gid.z, skyGen(d));
}`;

/* Seam-safe cubemap mip generation. Each destination texel averages the four
   corresponding sub-centers from a single-mip cube view. Sampling by direction
   rather than as six unrelated 2-D layers lets the cube sampler cross face
   boundaries correctly. This bake-only chain makes shade.ts's existing
   footprint-driven textureSampleLevel meaningful without adding a recurring
   texture lookup. */
export const SKY_MIP_W = /* wgsl */ `
@group(0) @binding(0) var srcSky: texture_cube<f32>;
@group(0) @binding(1) var srcSamp: sampler;
@group(0) @binding(2) var dstSky: texture_storage_2d_array<rgba16float, write>;
fn faceDir(f: u32, s: f32, t: f32) -> vec3f {
  switch f {
    case 0u: { return vec3f(1.0,-t,-s); }
    case 1u: { return vec3f(-1.0,-t,s); }
    case 2u: { return vec3f(s,1.0,t); }
    case 3u: { return vec3f(s,-1.0,-t); }
    case 4u: { return vec3f(s,-t,1.0); }
    default: { return vec3f(-s,-t,-1.0); }
  }
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let N = textureDimensions(dstSky).x;
  if (gid.x >= N || gid.y >= N || gid.z >= 6u) { return; }
  let s = (f32(gid.x)+0.5)/f32(N)*2.0-1.0;
  let t = (f32(gid.y)+0.5)/f32(N)*2.0-1.0;
  let o = 0.5/f32(N);
  let c =
    textureSampleLevel(srcSky,srcSamp,normalize(faceDir(gid.z,s-o,t-o)),0.0)
    +textureSampleLevel(srcSky,srcSamp,normalize(faceDir(gid.z,s+o,t-o)),0.0)
    +textureSampleLevel(srcSky,srcSamp,normalize(faceDir(gid.z,s-o,t+o)),0.0)
    +textureSampleLevel(srcSky,srcSamp,normalize(faceDir(gid.z,s+o,t+o)),0.0);
  textureStore(dstSky,gid.xy,gid.z,c*0.25);
}`;
