import { OCT_W, REGION_W } from './common';

/* Rock depth buckets in the march. Each pixel's three rock layers (near,
   within the disk, far; rasterized before the march) have a mean distance;
   bucketCross stores the medium accumulated in front of each layer the
   moment the march passes that distance (layers it never reaches get the
   whole medium in writeOut). The march also records the medium's depth span,
   which the next frame's raster uses to place its buckets. BUCKET_COMPOSE_W
   then interleaves rocks and medium; the temporal reprojection carries the
   prefixes along with the medium (put in material-reproject.ts). */
export const DEPTH_W = /* wgsl */ `
@group(0) @binding(31) var bucketColors: texture_2d_array<f32>;
@group(0) @binding(32) var bucketDistances: texture_2d_array<f32>;
@group(0) @binding(33) var bucketPreviousSpan: texture_2d_array<u32>;
var<private> bucketDepth: vec3f = vec3f(1e30);
var<private> bucketPending: u32 = 0u;
var<private> bucketPixel: vec2u = vec2u(0u);
var<private> volumeDepthMin: f32 = 1e30;
var<private> volumeDepthMax: f32 = 0.0;
// Last frame's depth span of the medium at this pixel; where it recorded
// none, a span as deep as the disk centred on the black hole.
fn bucketSpan(p: vec2i) -> vec2f {
  let v = textureLoad(bucketPreviousSpan,p,0,0).xy;
  let span = bitcast<vec2f>(v);
  let d = length(U.camPos);
  if (span.x>0.0 && span.y>=span.x && span.y<1e5) { return span; }
  return vec2f(max(0.1,d-0.5*U.diskOut),d+0.5*U.diskOut);
}
// Per-ray set-up: each layer's crossing distance is its rocks' mean distance,
// or a point before, inside or behind the span when the layer is empty.
fn bucketInit(pixel: vec2u) {
  bucketPixel = pixel;
  bucketPending = 7u;
  let p = vec2i(pixel);
  let span = bucketSpan(p);
  let fallback = vec3f(0.5*span.x,0.5*(span.x+span.y),span.y+0.5*max(span.y-span.x,1.0));
  for (var i = 0u; i < 3u; i++) {
    let color = textureLoad(bucketColors,p,i32(i),0);
    let distance = textureLoad(bucketDistances,p,i32(i),0).xy;
    bucketDepth[i] = select(fallback[i],distance.x/max(distance.y,1e-6),
      color.a>1e-4 && distance.y>1e-5);
  }
  bucketDepth.y = max(bucketDepth.x,bucketDepth.y);
  bucketDepth.z = max(bucketDepth.y,bucketDepth.z);
}
fn bucketCross(h: ptr<function,Hits>, distance: f32) {
  for (var i = 0u; i < 3u; i++) {
    if ((bucketPending&(1u<<i))!=0u && distance>=bucketDepth[i]) {
      textureStore(bucketPrefixOut,bucketPixel,i32(i),
        vec4f((*h).inlineRadiance,clamp((*h).inlineTrans.r,0.0,1.0)));
      bucketPending &= ~(1u<<i);
    }
  }
}
`;

export const BUCKET_COMPOSE_W = /* wgsl */ `
${OCT_W}
${REGION_W}
struct BucketComposeUni { cameraDistance: f32, horizon: f32 }
@group(0) @binding(0) var<uniform> B: BucketComposeUni;
@group(0) @binding(1) var total: texture_2d<f32>;
@group(0) @binding(2) var prefixes: texture_2d_array<f32>;
@group(0) @binding(3) var colors: texture_2d_array<f32>;
@group(0) @binding(4) var distances: texture_2d_array<f32>;
@group(0) @binding(5) var rayField: texture_2d<u32>;
@group(0) @binding(6) var metadata: texture_2d_array<u32>;
@group(0) @binding(7) var sky: texture_cube<f32>;
@group(0) @binding(8) var skySampler: sampler;
@group(0) @binding(9) var outputColor: texture_storage_2d<rgba16float,write>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy>=textureDimensions(outputColor))) { return; }
  let medium = textureLoad(total,id.xy,0);
  let trans = clamp(abs(medium.a),0.0,1.0);
  let powers = vec3f(1.0,1.6,2.5);
  // x: sky LOD; y: the ray was captured by the hole.
  let information = textureLoad(metadata,id.xy,1,0).xy;
  // The medium's depth span and the rock coverage per layer, both as of the
  // last time this pixel was marched.
  let span = bitcast<vec2f>(textureLoad(metadata,id.xy,0,0).xy);
  let marched = unpack4x8unorm(textureLoad(metadata,id.xy,2,0).x);
  var visible = vec3f(1.0);
  var coverageLeft = 1.0;
  var previous = vec3f(0.0);
  var previousT = 1.0;
  var rgb = vec3f(0.0);
  // Front to back: the medium up to each layer, then the layer veiled by the
  // medium in front of it; the layer's coverage occludes everything behind.
  for (var i = 0; i < 3; i++) {
    let value = textureLoad(prefixes,id.xy,i,0);
    var prefix = clamp(value.rgb,previous,max(medium.rgb,previous));
    var prefixT = clamp(value.a,trans,previousT);
    var rock = textureLoad(colors,id.xy,i,0);
    let depth = textureLoad(distances,id.xy,i,0).xy;
    // A rock that entered the middle layer after the pixel was last marched.
    // The stored prefix was taken at mid-span (bucketInit's fallback for an
    // empty layer); move it to the rock's distance along the three known
    // points of the profile: nothing at the span's start, the stored value
    // in the middle, the whole medium at its end. The near and far layers
    // need no such step: their fallbacks lie on the rock's side of the span.
    if (i==1 && rock.a>0.01 && marched.y<0.01 && depth.y>1e-5 && span.y>span.x) {
      let t = clamp((depth.x/depth.y-span.x)/(span.y-span.x),0.0,1.0);
      if (t<0.5) {
        let s = 2.0*t;
        prefix = mix(previous,prefix,s);
        prefixT = pow(max(previousT,1e-6),1.0-s)*pow(max(prefixT,1e-6),s);
      } else {
        let s = 2.0*t-1.0;
        prefix = mix(prefix,max(medium.rgb,previous),s);
        prefixT = pow(max(prefixT,1e-6),1.0-s)*pow(max(trans,1e-6),s);
      }
    }
    // A captured ray cannot see rocks beyond the hole.
    if (information.y!=0u && depth.y>1e-5 && depth.x/depth.y>B.cameraDistance-2.0*B.horizon) {
      rock = vec4f(0.0);
    }
    let coverage = clamp(rock.a,0.0,1.0);
    rgb += visible*(prefix-previous)+visible*pow(vec3f(prefixT),powers)*rock.rgb;
    visible *= pow(vec3f(1.0-coverage),powers);
    coverageLeft *= 1.0-coverage;
    previous = prefix;
    previousT = prefixT;
  }
  rgb += visible*max(medium.rgb-previous,vec3f(0.0));
  let ray = textureLoad(rayField,id.xy,0).xy;
  var alpha = 0.0;
  if ((ray.y&4u)!=0u) {
    let region = (ray.y>>8u)&7u;
    let direction = regionDir(octDecode(unpack2x16snorm(ray.x)),region);
    let background = textureSampleLevel(sky,skySampler,direction,bitcast<f32>(information.x));
    rgb += visible*pow(vec3f(trans),powers)*background.rgb*regionGrade(region);
    alpha = background.a*coverageLeft*dot(pow(vec3f(trans),powers),vec3f(0.2126,0.7152,0.0722));
  }
  textureStore(outputColor,id.xy,vec4f(rgb,alpha));
}
`;
