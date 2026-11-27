/* Per-pixel refresh: the temporal variant of the march marches a share of
   the pixels per frame (main in inline-volume.ts) and records a scattering
   point per marched pixel, the world anchor by which the reprojection
   (material-reproject.ts) carries the rest from history. */
export const TEMPORAL_W = /* wgsl */ `
@group(0) @binding(24) var materialPointOut: texture_storage_2d<rgba32float,write>;
@group(0) @binding(25) var materialPointPrev: texture_2d<f32>;
var<private> scatteringPointSum: vec3f = vec3f(0.0);
var<private> scatteringPointWeight: f32 = 0.0;
var<private> scatteringRadiusSum: f32 = 0.0;
var<private> geometryOverlayTouched: bool = false;
`;
