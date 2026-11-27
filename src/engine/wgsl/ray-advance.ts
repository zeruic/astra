import { HELPERS_W, OCT_W } from './common';

/* Escape-direction field advance, dispatched after the march and its repairs.
   On a temporal frame the march writes gRay only for the pixels it refreshes
   (and the repairs for the ones they re-trace) and stamps each written pixel
   with the frame number. This pass assembles the frame's complete field:
   stamped pixels pass through, every other pixel takes last frame's final
   direction rotated by the camera's one-frame rotation. The rotation is exact
   for the unlensed sky and for an orbit at fixed inclination (the lens map is
   then static in screen space and only the sky turns behind it); the lensing
   residual of any other motion is refreshed when the pixel is next marched.
   The composite rasters its stars from the result, so stars on stale pixels
   do not step at the refresh rate. */
export const RAY_ADVANCE_W = /* wgsl */ `
${HELPERS_W}
${OCT_W}
/* r0..r2: rows of the rotation taking last frame's world directions to this
   frame's; r0.w: this frame's 16-bit stamp; r1.w: 1 when a rotation is
   needed at all (0 for a parked camera); r2.w: 1 on a frame that marched
   every pixel without jitter (TAA off, or a full-refresh zoom). */
struct AdvanceUni { r0: vec4f, r1: vec4f, r2: vec4f }
@group(0) @binding(0) var<uniform> A: AdvanceUni;
@group(0) @binding(1) var rayMarch: texture_2d<u32>;
@group(0) @binding(2) var rayPrev: texture_2d<u32>;
@group(0) @binding(3) var rayOut: texture_storage_2d<rg32uint, write>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(rayOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let p = vec2i(gid.xy);
  let m = textureLoad(rayMarch,p,0).xy;
  let stamp = u32(A.r0.w)&0xFFFFu;
  if ((m.y>>16u) == stamp) {
    // Centered full refresh has no jitter-induced fate instability. A region
    // newly moving into this pixel must not inherit a previous-pose gate.
    let bits = select(m.y,m.y&~(31u<<3u),A.r2.w>0.5);
    textureStore(rayOut,gid.xy,vec4u(m.x,bits,0u,0u));
    return;
  }
  var q = textureLoad(rayPrev,p,0).xy;
  // The star gate (bits 3-7) describes the frame that traced the pixel; a
  // stale pixel cannot be flipping, so the gate must not ride along in the
  // copy until the pixel is next marched.
  q.y = q.y&~(31u<<3u);
  if (A.r1.w > 0.5 && (q.y&4u) != 0u) {
    let d = octDecode(unpack2x16snorm(q.x));
    let dr = normalize(vec3f(dot(A.r0.xyz,d),dot(A.r1.xyz,d),dot(A.r2.xyz,d)));
    q.x = packOct16Precise(octEncode(dr));
  }
  textureStore(rayOut,gid.xy,vec4u(q,0u,0u));
}`;
