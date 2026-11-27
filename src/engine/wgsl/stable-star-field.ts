/* The stable star field's march is rewritten from the production march
   source (inline-volume.ts). The rewrite anchors on exact text there: the
   headers "fn inlineMaterialStep(", "fn inlineMarchChord(", "fn writeOut(",
   "fn rayDir(" and "fn main(", and the line "  var outPixel = gid.xy;"
   inside main, two-space indent included. Keep them spelled exactly. */

/** Replace the body of WGSL function `name` in `source` with `body`. Braces
    inside comments do not count. */
function replaceFunction(source: string, name: string, body: string) {
  const start = source.indexOf('fn ' + name + '(');
  if (start < 0) throw new Error('Missing star-field function ' + name);
  const open = source.indexOf('{', start);
  let depth = 1, end = open + 1, inLineComment = false, inBlockComment = false;
  for (; end < source.length && depth; end++) {
    const char = source[end], next = source[end + 1];
    if (inLineComment) {
      if (char === '\n') inLineComment = false;
      continue;
    }
    if (inBlockComment) {
      if (char === '*' && next === '/') {
        inBlockComment = false;
        end++;
      }
      continue;
    }
    if (char === '/' && next === '/') {
      inLineComment = true;
      end++;
      continue;
    }
    if (char === '/' && next === '*') {
      inBlockComment = true;
      end++;
      continue;
    }
    if (char === '{') depth++;
    if (char === '}') depth--;
  }
  if (depth) throw new Error('Unclosed star-field function ' + name);
  return source.slice(0, open + 1) + '\n' + body + '\n' + source.slice(end - 1);
}

/* Reprojection of the centred reference field onto the current view. S holds
   the projection rows (starProjection in star-projection.ts); r0.w selects
   the exact symmetry rotation, r1.w enables the reveal test after an adopted
   zoom, view = (cos yaw, sin yaw, tan(fov/2), aspect). */
const REUSE_W = /* wgsl */ `
struct StarProjection { r0: vec4f, r1: vec4f, r2: vec4f, view: vec4f }
@group(0) @binding(27) var starCurrentRays: texture_2d<u32>;
@group(1) @binding(0) var referenceRays: texture_2d<u32>;
@group(1) @binding(1) var<uniform> S: StarProjection;
fn revealedSinceZoom(p: vec2u, kind: u32) -> bool {
  if (S.r1.w<.5) { return false; }
  // The material march can omit interior continuation behind opaque smoke.
  // A newly visible escape in current rays needs its complete geometry now.
  let current = textureLoad(starCurrentRays,p,0).y&0x704u;
  return (current&4u)!=0u && current!=kind && ((current&0x700u)!=0u || (kind&4u)==0u);
}
// Writes this pixel's direction word from the reference field, or returns
// false when the pixel must be traced: outside the reference, between two
// regions, or revealed since the zoom.
fn referenceDirection(p: vec2u, n: vec3f) -> bool {
  // Axis-aligned views need only the exact symmetry rotation. Avoid turning
  // floating-point near-identity projections into interpolation or retraces.
  if (S.r0.w>.5) {
    let ray = textureLoad(referenceRays,p,0).xy;
    var word = ray.x;
    if (revealedSinceZoom(p,ray.y&0x704u)) { return false; }
    if ((ray.y&4u)!=0u && (S.view.x!=1.0 || S.view.y!=0.0)) {
      let d = octDecode(unpack2x16snorm(word));
      word = packOct16Precise(octEncode(vec3f(S.view.x*d.x-S.view.y*d.y,
        S.view.y*d.x+S.view.x*d.y,d.z)));
    }
    textureStore(gRay,p,vec4u(word,(ray.y&0x704u)|((u32(U.frameStamp)&65535u)<<16u),0u,0u));
    return true;
  }
  let old = vec3f(dot(S.r0.xyz,n),dot(S.r1.xyz,n),dot(S.r2.xyz,n));
  if (old.z<=1e-6) { return false; }
  let size = vec2i(textureDimensions(referenceRays));
  let uv = vec2f(old.x/(old.z*S.view.z*S.view.w),-old.y/(old.z*S.view.z))*.5+vec2f(.5);
  let grid = uv*vec2f(size)-vec2f(.5);
  let lo = vec2i(floor(grid));
  let f = fract(grid);
  if (any(lo<vec2i(0)) || any(lo+vec2i(1)>=size)) { return false; }
  let a = textureLoad(referenceRays,lo,0).xy;
  let b = textureLoad(referenceRays,lo+vec2i(1,0),0).xy;
  let c = textureLoad(referenceRays,lo+vec2i(0,1),0).xy;
  let d = textureLoad(referenceRays,lo+vec2i(1,1),0).xy;
  let kind = a.y&0x704u;
  if (revealedSinceZoom(p,kind)) { return false; }
  if ((b.y&0x704u)!=kind || (c.y&0x704u)!=kind || (d.y&0x704u)!=kind) { return false; }
  var word = 0u;
  if ((kind&4u)!=0u) {
    let direction = normalize(mix(
      mix(octDecode(unpack2x16snorm(a.x)),octDecode(unpack2x16snorm(b.x)),f.x),
      mix(octDecode(unpack2x16snorm(c.x)),octDecode(unpack2x16snorm(d.x)),f.x),f.y));
    let rotated = vec3f(S.view.x*direction.x-S.view.y*direction.y,
      S.view.y*direction.x+S.view.x*direction.y,direction.z);
    word = packOct16Precise(octEncode(rotated));
  }
  textureStore(gRay,p,vec4u(word,kind|((u32(U.frameStamp)&65535u)<<16u),0u,0u));
  return true;
}
`;

/** A centered geometry field, with an exact camera-frame pullback when reused.

    Turns the march source into the stable star field's trace: the material
    functions are emptied, writeOut stores only the escape direction and its
    flags, and jitter and per-pixel refresh are off. With `reuse`, each pixel
    first tries to take its direction from the reference field. */
export function withStableStarField(source: string, reuse: boolean) {
  source = replaceFunction(source, 'inlineMaterialStep', '');
  source = replaceFunction(source, 'inlineMarchChord', '');
  source = replaceFunction(source, 'writeOut', `
  var word = 0u;
  if (h0.esc==1u) { word = packOct16Precise(clamp(h0.dir,vec2f(-1.0),vec2f(1.0))); }
  textureStore(gRay,gid,vec4u(word,
    ((h0.esc&1u)<<2u)|((h0.region&7u)<<8u)|((u32(U.frameStamp)&65535u)<<16u),0u,0u));
`);
  source = source.replaceAll('I.exact', '1.0')
    .replaceAll('U.jitterX', '0.0')
    .replaceAll('U.jitterY', '0.0');
  if (reuse) {
    const at = source.indexOf('fn rayDir(');
    if (at < 0) throw new Error('Missing star projection anchor');
    source = source.slice(0, at) + REUSE_W + '\n' + source.slice(at);
    const main = source.lastIndexOf('fn main(');
    const pixel = source.indexOf('  var outPixel = gid.xy;', main);
    if (pixel < 0) throw new Error('Missing star dispatch anchor');
    source = source.slice(0, pixel) + `
  if (any(gid.xy>=outDims)) { return; }
  if (referenceDirection(gid.xy,rayDir(gid.xy,outDims))) { return; }
` + source.slice(pixel);
  }
  return source;
}
