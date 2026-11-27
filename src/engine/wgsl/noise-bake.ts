// SPDX-License-Identifier: GPL-3.0-only
/* ADAPTED FROM NPGS (https://github.com/baopinshui/NPGS, GPL-3.0): the
   lattice value noise and the octave product baked here are PerlinNoise and
   GenerateAccretionDiskNoise of its BlackHole_common.glsl. The baking into
   tileable textures, the log-domain split and the second-moment mips are
   Astra's (2026-08). See wgsl/disk-medium.ts for the licence of this file. */

/* Startup bake of the NPGS procedural octave stack into tileable 3D
   textures, used only by material C's granular specialization.

   npgsDiskNoise multiplies (1 + 0.1·v_l·w_l) across eleven value-noise
   octaves per call, two to three calls per material sample — the dominant
   ALU cost of the inline march. In the log domain the product becomes a
   weighted SUM of per-octave terms ln(1 + 0.1·v_l), which bakes exactly:
   each texture channel stores one octave's term field, and the runtime
   reconstructs   acc = exp(Σ w_l·term_l)   with the original start/end
   window weights applied per level. Because |0.1·v| ≤ 0.1, applying the
   window weight inside vs outside the logarithm differs by O(w·x²) ≈ 1e-3
   — far below the contrast nonlinearity's visible floor.

   Layout (channels r,g = primary octaves; b,a = alternate-seed copies of
   the same octaves, consumed by the ×729-rescaled fetches so the reused
   texture does not correlate with itself):

     tex0  period 81 units   r: level −2   g: level −1   (b,a: alt seeds)
     tex1  period 27 units   r: level  0   g: level  1   (b,a: alt seeds)
     tex2  period  3 units   r: level  2   g: level  3   (b,a: alt seeds)

   Rescaled reuse: tex0 sampled at p·9 supplies levels 4,5 (channels b,a);
   tex1 sampled at p·27 supplies level 6 (channel b). Levels 7+ carry zero
   window weight for every reachable noiseLevel, and are dropped.

   Each level is periodized by hashing lattice coordinates modulo its
   cells-per-period (all integers by construction), so wrap-sampled
   fetches are seam-free. */

export const NOISE_BAKE_SIZES = [96, 128, 128] as const;
export const NOISE_BAKE_PERIODS = [81, 27, 3] as const;

export const NOISE_BAKE_W = /* wgsl */ `
struct BakeUni {
  cellsR: f32, cellsG: f32, period: f32, size: f32,
  seedR: f32, seedG: f32, seedAltR: f32, seedAltG: f32,
}
@group(0) @binding(0) var<uniform> B: BakeUni;
@group(0) @binding(1) var bakeOut: texture_storage_3d<rgba16float, write>;

fn bakeLattice(cell: vec3f, cells: f32, seed: f32) -> f32 {
  let wrapped = cell-floor(cell/cells)*cells;
  return 2.0*fract(sin(dot(wrapped+vec3f(seed),
    vec3f(12.9898,78.233,213.765)))*43758.5453)-1.0;
}
fn bakeValueNoise(position: vec3f, cells: f32, seed: f32) -> f32 {
  let cell = floor(position);
  let q0 = fract(position);
  let q = q0*q0*(3.0-2.0*q0);
  let a0 = mix(bakeLattice(cell,cells,seed),
               bakeLattice(cell+vec3f(1.0,0.0,0.0),cells,seed),q.x);
  let a1 = mix(bakeLattice(cell+vec3f(0.0,1.0,0.0),cells,seed),
               bakeLattice(cell+vec3f(1.0,1.0,0.0),cells,seed),q.x);
  let b0 = mix(bakeLattice(cell+vec3f(0.0,0.0,1.0),cells,seed),
               bakeLattice(cell+vec3f(1.0,0.0,1.0),cells,seed),q.x);
  let b1 = mix(bakeLattice(cell+vec3f(0.0,1.0,1.0),cells,seed),
               bakeLattice(cell+vec3f(1.0,1.0,1.0),cells,seed),q.x);
  return mix(mix(a0,a1,q.y),mix(b0,b1,q.y),q.z);
}
fn bakeTerm(position: vec3f, cells: f32, seed: f32) -> f32 {
  return log(1.0+0.1*bakeValueNoise(position,cells,seed));
}

@compute @workgroup_size(4,4,4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let size = u32(B.size);
  if (gid.x >= size || gid.y >= size || gid.z >= size) { return; }
  // Texel centres over one tiling period.
  let unit = (vec3f(gid)+vec3f(0.5))/B.size;
  let posR = unit*B.cellsR;
  let posG = unit*B.cellsG;
  textureStore(bakeOut, gid, vec4f(
    bakeTerm(posR, B.cellsR, B.seedR),
    bakeTerm(posG, B.cellsG, B.seedG),
    bakeTerm(posR, B.cellsR, B.seedAltR),
    bakeTerm(posG, B.cellsG, B.seedAltG)));
}
`;
