import { REGION_W } from './common';
export const STAR_HASH_W = /* wgsl */ `
fn h33s(p0: vec3f) -> vec3f {
  var p = fract(p0*vec3f(0.1031,0.1030,0.0973));
  p += dot(p,p.yxz+vec3f(33.33));
  return fract((p.xxy+p.yxx)*p.zyx);
}
`;

export const STAR_CUBE_W = /* wgsl */ `
struct StarFace { uv: vec2f, face: u32 }
// The cube face (+x, -x, +y, -y, +z, -z) a direction falls on, and its
// position on that face in [0,1]².
fn starFace(d: vec3f) -> StarFace {
  let a = abs(d);
  var uv = vec2f(0.0);
  var face = 0u;
  if (a.x>=a.y && a.x>=a.z) {
    if (d.x>=0.0) {
      face = 0u;
      uv = vec2f(-d.z,-d.y)/a.x;
    } else {
      face = 1u;
      uv = vec2f(d.z,-d.y)/a.x;
    }
  } else if (a.y>=a.z) {
    if (d.y>=0.0) {
      face = 2u;
      uv = vec2f(d.x,d.z)/a.y;
    } else {
      face = 3u;
      uv = vec2f(d.x,-d.z)/a.y;
    }
  } else {
    if (d.z>=0.0) {
      face = 4u;
      uv = vec2f(d.x,-d.y)/a.z;
    } else {
      face = 5u;
      uv = vec2f(-d.x,-d.y)/a.z;
    }
  }
  return StarFace(uv*.5+vec2f(.5),face);
}
// The inverse of starFace.
fn starFaceDirection(face: u32, uv: vec2f) -> vec3f {
  let p = uv*2.0-vec2f(1.0);
  var d = vec3f(0.0);
  switch (face) {
    case 0u: { d = vec3f(1.0,-p.y,-p.x); }
    case 1u: { d = vec3f(-1.0,-p.y,p.x); }
    case 2u: { d = vec3f(p.x,1.0,p.y); }
    case 3u: { d = vec3f(p.x,-1.0,-p.y); }
    case 4u: { d = vec3f(p.x,-p.y,1.0); }
    default: { d = vec3f(-p.x,-p.y,-1.0); }
  }
  return normalize(d);
}
// Cell id of the 130³ star lattice to its integer position, centred on 0.
fn starCell(id: u32) -> vec3f {
  return vec3f(f32(id%130u),f32((id/130u)%130u),f32(id/(130u*130u)))-vec3f(65.0);
}
`;

// Fixed-point sums preserve every selected star, including crowded bins.
export const STAR_CATALOG_BUILD_W = /* wgsl */ `
${STAR_HASH_W}
${STAR_CUBE_W}
${REGION_W}
// Approximate blackbody colour of a temperature in kelvin, squared to take
// it to roughly linear light.
fn bbs(T0: f32) -> vec3f {
  let T = clamp(T0,1200.0,22000.0);
  let t = T*0.01;
  var c: vec3f;
  c.r = select(clamp(1.29293618*pow(max(t-60.0,0.001),-0.13320476),0.0,1.0),1.0,t <= 66.0);
  c.g = select(clamp(1.12989086*pow(max(t-60.0,0.001),-0.07551485),0.0,1.0),
               clamp(0.39008158*log(t)-0.63184144,0.0,1.0),t <= 66.0);
  c.b = select(select(clamp(0.54320679*log(max(t-10.0,0.001))-1.19625408,0.0,1.0),0.0,t <= 19.0),
               1.0,t >= 66.0);
  return c*c;
}

struct CatalogUni { density: f32, size: f32, pad0: f32, pad1: f32 }
@group(0) @binding(0) var<uniform> B: CatalogUni;
// Fixed-point RGB energy per texel of the 48 face layers, then four words
// per region: its total energy and its star count.
@group(0) @binding(1) var<storage,read_write> energy: array<atomic<u32>>;
@group(0) @binding(2) var output: texture_storage_2d_array<rgba16float,write>;
const ENERGY_SCALE = 4294967296.0;
// Adds weighted flux to one texel; a texel past the face edge lands on the
// neighbouring face instead.
fn deposit(region: u32, face: u32, q: vec2i, weight: f32, flux: vec3f) {
  let n = i32(B.size);
  var f = face;
  var p = q;
  if (any(q<vec2i(0)) || any(q>=vec2i(n))) {
    let adjacent = starFace(starFaceDirection(face,(vec2f(q)+vec2f(.5))/B.size));
    f = adjacent.face;
    p = vec2i(clamp(adjacent.uv*B.size,vec2f(0.0),vec2f(B.size-1.0)));
  }
  let base = ((region*6u+f)*u32(n*n)+u32(p.y*n+p.x))*3u;
  let e = vec3u(round(flux*weight*ENERGY_SCALE));
  atomicAdd(&energy[base],e.x);
  atomicAdd(&energy[base+1u],e.y);
  atomicAdd(&energy[base+2u],e.z);
}
// One invocation per lattice cell and region (gid.y).
@compute @workgroup_size(64)
fn collect(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x>=2197000u || gid.y>=8u) { return; }
  let cell = starCell(gid.x);
  let radius2 = dot(cell+vec3f(.5),cell+vec3f(.5));
  if (radius2<62.0*62.0 || radius2>66.0*66.0) { return; }
  let h = h33s(cell+f32(gid.y)*vec3f(37.0,11.0,23.0));
  let center = normalize(cell+vec3f(.5)+(h.yzx-vec3f(.5))*.80);
  let home = floor(center*64.0-vec3f(.5));
  if (any(cell<home) || any(cell>home+vec3f(1.0))) { return; }
  let selected = fract(h.x*7.13+h.y*13.71+h.z*19.37);
  if (selected>clamp(B.density,0.0,2.0)*(.055+.055*exp(-center.y*center.y*150.0))) { return; }
  let mag = pow(fract(h.x*17.17+h.y*5.23+h.z*11.91),6.0);
  // Convert the existing catalogue's luminosity ordering to a fixed angular
  // flux. This calibration never depends on the live viewport or lens map.
  let angularRadius = (1.20+.90*mag+3.70*pow(mag,4.0))*.00053;
  let seed = fract(h.x*3.17+h.y*9.73+h.z*15.31);
  let color = clamp(bbs(mix(3000.0,12000.0,seed*seed))*regionGrade(gid.y),vec3f(0.0),vec3f(1.0));
  let flux = color*(3.14159265359*angularRadius*angularRadius)*(.42+.58*pow(mag,.35));
  let total = u32(B.size*B.size)*48u*3u+gid.y*4u;
  let e = vec3u(round(flux*ENERGY_SCALE));
  atomicAdd(&energy[total],e.x);
  atomicAdd(&energy[total+1u],e.y);
  atomicAdd(&energy[total+2u],e.z);
  atomicAdd(&energy[total+3u],1u);
  // Split the star bilinearly over its four nearest texels.
  let face = starFace(center);
  let grid = face.uv*B.size-vec2f(.5);
  let lo = vec2i(floor(grid));
  let f = fract(grid);
  deposit(gid.y,face.face,lo,(1.0-f.x)*(1.0-f.y),flux);
  deposit(gid.y,face.face,lo+vec2i(1,0),f.x*(1.0-f.y),flux);
  deposit(gid.y,face.face,lo+vec2i(0,1),(1.0-f.x)*f.y,flux);
  deposit(gid.y,face.face,lo+vec2i(1,1),f.x*f.y,flux);
}
// Energy per texel to radiance: divide by the texel's solid angle. Alpha
// keeps the solid-angle Jacobian, the weight of the mip average.
@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let n = u32(B.size);
  if (any(id.xy>=vec2u(n)) || id.z>=48u) { return; }
  let k = ((id.z*n+id.y)*n+id.x)*3u;
  let flux = vec3f(f32(atomicLoad(&energy[k])),f32(atomicLoad(&energy[k+1u])),
    f32(atomicLoad(&energy[k+2u])))/ENERGY_SCALE;
  let uv = (vec2f(id.xy)+vec2f(.5))*2.0/B.size-vec2f(1.0);
  let jacobian = pow(1.0+dot(uv,uv),-1.5);
  let solidAngle = 4.0*jacobian/(B.size*B.size);
  textureStore(output,id.xy,i32(id.z),vec4f(flux/solidAngle,jacobian));
}
`;
// Solid-angle-weighted 2×2 average, so every level holds the same flux.
export const STAR_CATALOG_MIP_W = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d_array<f32>;
@group(0) @binding(1) var output: texture_storage_2d_array<rgba16float,write>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy>=textureDimensions(output)) || id.z>=48u) { return; }
  var weighted = vec3f(0.0);
  var area = 0.0;
  for (var y = 0u; y < 2u; y++) {
    for (var x = 0u; x < 2u; x++) {
      let v = textureLoad(source,id.xy*2u+vec2u(x,y),i32(id.z),0);
      weighted += v.rgb*v.a;
      area += v.a;
    }
  }
  textureStore(output,id.xy,i32(id.z),vec4f(weighted/max(area,1e-12),area*.25));
}
`;
// The composite's integrated light of unresolved stars: the catalogue
// filtered over the pixel's lensed footprint.
export const MINIFIED_STARS_W = /* wgsl */ `
${STAR_CUBE_W}
@group(0) @binding(5) var starRadiance: texture_cube_array<f32>;
@group(0) @binding(6) var starSampler: sampler;
// A direction in the face's own axes: (u, v, distance along the face normal).
fn starFaceComponents(face: u32, d: vec3f) -> vec3f {
  switch (face) {
    case 0u: { return vec3f(-d.z,-d.y,d.x); }
    case 1u: { return vec3f(d.z,-d.y,-d.x); }
    case 2u: { return vec3f(d.x,d.z,d.y); }
    case 3u: { return vec3f(d.x,-d.z,-d.y); }
    case 4u: { return vec3f(d.x,-d.y,d.z); }
    default: { return vec3f(-d.x,-d.y,-d.z); }
  }
}
fn integratedStars(d: vec3f, dx0: vec3f, dy0: vec3f, region: u32) -> vec3f {
  let dx = dx0*C.starC2.w;
  let dy = dy0*C.starC2.w;
  let mapping = starFace(d);
  let face = mapping.face;
  let p = starFaceComponents(face,d);
  let x = starFaceComponents(face,dx);
  let y = starFaceComponents(face,dy);
  let n = f32(textureDimensions(starRadiance).x);
  // The footprint's axes in face texels, then the ellipse's major and minor
  // axes. The minor axis (at least 1/16 of the major) sets the level; a
  // longer major axis is covered by taps along it.
  let ux = (x.xy*p.z-p.xy*x.z)*(.5*n/(p.z*p.z));
  let uy = (y.xy*p.z-p.xy*y.z)*(.5*n/(p.z*p.z));
  let xx = dot(ux,ux);
  let yy = dot(uy,uy);
  let xy = dot(ux,uy);
  let root = sqrt(max(0.0,(xx-yy)*(xx-yy)+4.0*xy*xy));
  let major = sqrt(max(0.0,.5*(xx+yy+root)));
  let minor = sqrt(max(0.0,.5*(xx+yy-root)));
  let width = max(1.0,max(minor,major/16.0));
  let lod = log2(width);
  if (major<=width) {
    return textureSampleLevel(starRadiance,starSampler,d,i32(region),lod).rgb*C.starC1.w;
  }
  // A fixed tap count avoids changing the sampling pattern as the lens moves.
  let taps = 16u;
  var angle = 0.0;
  if (abs(xx-yy)+abs(xy)>1e-10) { angle = .5*atan2(2.0*xy,xx-yy); }
  let axis = (ux*cos(angle)+uy*sin(angle))/n;
  var light = vec3f(0.0);
  for (var i = 0u; i < taps; i++) {
    let offset = (f32(i)+.5)/f32(taps)-.5;
    light += textureSampleLevel(starRadiance,starSampler,
      starFaceDirection(face,mapping.uv+axis*offset),i32(region),lod).rgb;
  }
  return light*(C.starC1.w/f32(taps));
}
`;
