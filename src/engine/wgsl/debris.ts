/* Near-field debris is rasterized into an offscreen layer that the inline
   Kerr volume integrator composites at the correct distance along each bent
   ray.  The medium in front of a fragment therefore veils it (extinction plus
   accumulated in-scatter) and the fragment occludes the medium and stars
   behind it, exactly like any other piece of the disk.  That per-ray exchange
   of light is what previous revisions lacked: debris drawn after the volume
   pass could only sit on top of the finished image at full contrast, which
   read as a separate confetti layer no matter how the counts were tuned.

   Representation is chosen by projected footprint, never by observer
   distance.  A fragment large enough to resolve facets is a watertight
   irregular icosahedron; below that it collapses onto an analytically
   antialiased camera-facing silhouette of the same identity, size, and
   albedo, so the switch is antialiasing rather than a population change.
   Distance-window fades are gone — the medium's own optical depth performs
   the far handoff.

   Both tiers are members of one shared cluster field (trains of large chunks
   surrounded by micro grit), gated by the same co-moving stream texture that
   modulates the inline smoke.  One matter field authors every scale. */

import { DEBRIS_ENVELOPE_W } from './disk-medium';

export const DEBRIS_W = /* wgsl */ `
struct DebrisUniforms {
  camPosTan: vec4f,
  rightAspect: vec4f,
  upNear: vec4f,
  forwardFar: vec4f,
  disk: vec4f,
  motion: vec4f,
  viewport: vec4f,
  jitter: vec4f,
  extra: vec4f,
  quality: vec4f,
}
@group(0) @binding(0) var<uniform> U: DebrisUniforms;
@group(0) @binding(1) var debrisNoise: texture_3d<f32>;
@group(0) @binding(2) var debrisNoiseSampler: sampler;
// Member records from the expansion passes: the whole placement chain
// runs once per member there. r0 = centre + tint, r1 = scale + virtual
// id, r2 = stream weight, crust darkness, orbit angle (large only; the
// frame is stored exactly, never reconstructed from the centre).
@group(0) @binding(4) var<storage, read> microRecords: array<vec4f>;
@group(0) @binding(5) var<storage, read> largeRecords: array<vec4f>;
// Last frame's depth span of the medium per pixel (bucketInfo layer 0),
// which decides each fragment's depth layer.
@group(0) @binding(6) var previousVolumeSpan: texture_2d_array<u32>;

const PI: f32 = 3.141592653589793;
const PHI: f32 = 1.618033988749895;
const MICRO_INSTANCE_OFFSET: u32 = 98304u;
// One cluster field authors both tiers: cluster k owns eight large members
// and sixty-four micro members — 98304/8 == 786432/64 == 12288.
const LARGE_CLUSTER_MEMBERS: u32 = 8u;
const MICRO_CLUSTER_MEMBERS: u32 = 64u;
const CLUSTER_ID_SALT: u32 = 0x51ed270bu;
// Facets stop being resolvable near this projected half-size; below it the
// mesh hands its identity to the analytic silhouette representation.
const MESH_MIN_HALF_PX: f32 = 1.35;
override MICRO_DEBRIS: bool = false;
// One pass writes all three depth layers (each fragment to its own layer's
// pair of targets) instead of one pass per layer that discards the rest.
override LAYERS_AT_ONCE: bool = false;
const ROCK_VERTICES = array<vec3f, 12>(
  vec3f(-1.0, PHI, 0.0), vec3f(1.0, PHI, 0.0),
  vec3f(-1.0, -PHI, 0.0), vec3f(1.0, -PHI, 0.0),
  vec3f(0.0, -1.0, PHI), vec3f(0.0, 1.0, PHI),
  vec3f(0.0, -1.0, -PHI), vec3f(0.0, 1.0, -PHI),
  vec3f(PHI, 0.0, -1.0), vec3f(PHI, 0.0, 1.0),
  vec3f(-PHI, 0.0, -1.0), vec3f(-PHI, 0.0, 1.0),
);
const ROCK_INDICES = array<u32, 60>(
  0u, 11u, 5u, 0u, 5u, 1u, 0u, 1u, 7u, 0u, 7u, 10u, 0u, 10u, 11u,
  1u, 5u, 9u, 5u, 11u, 4u, 11u, 10u, 2u, 10u, 7u, 6u, 7u, 1u, 8u,
  3u, 9u, 4u, 3u, 4u, 2u, 3u, 2u, 6u, 3u, 6u, 8u, 3u, 8u, 9u,
  4u, 9u, 5u, 2u, 4u, 11u, 6u, 2u, 10u, 8u, 6u, 7u, 9u, 8u, 1u,
);
const GRAIN_CORNERS = array<vec2f, 6>(
  vec2f(-1.0,-1.0), vec2f(1.0,-1.0), vec2f(1.0,1.0),
  vec2f(-1.0,-1.0), vec2f(1.0,1.0), vec2f(-1.0,1.0),
);

fn hashU32(value: u32) -> u32 {
  var x = value;
  x = (x ^ (x >> 16u)) * 0x7feb352du;
  x = (x ^ (x >> 15u)) * 0x846ca68bu;
  return x ^ (x >> 16u);
}
fn random01(instance: u32, lane: u32) -> f32 {
  return f32(hashU32(instance * 0x9e3779b9u + lane * 0x85ebca6bu)
    & 0x00ffffffu) / 16777216.0;
}
fn clusterRandom(cluster: u32, lane: u32) -> f32 {
  return random01(cluster ^ CLUSTER_ID_SALT, lane);
}
fn rotateAxis(point: vec3f, axis: vec3f, angle: f32) -> vec3f {
  let c = cos(angle);
  let s = sin(angle);
  return point * c + cross(axis, point) * s
    + axis * dot(axis, point) * (1.0 - c);
}
${DEBRIS_ENVELOPE_W}
fn sharedStreamField(radius: f32, sourceAngle: f32,
                     sourceHeight: f32) -> vec4f {
  // Cylindrical coordinates make one texture period exactly seam-safe around
  // the disk. The logarithmic angular offset turns its broad cells into
  // spiral streams. inline-volume.ts uses this same mapping and LOD.
  let p = vec3f(
    0.075 * radius,
    sourceAngle / (2.0 * PI) + 0.11 * log(max(radius, 1.0)),
    0.35 * sourceHeight);
  // Population occupancy belongs to co-moving material space and mip zero;
  // the filtered fetch is still fully deterministic in that space (explicit
  // level, wrap-sampled), it only smooths between texels exactly like the
  // inline medium's crust so both see one continuous field.
  return textureSampleLevel(debrisNoise, debrisNoiseSampler, p, 0.0);
}
fn sharedStreamWeight(field: vec4f) -> f32 {
  let raw = clamp(0.52 * field.x + 0.30 * field.y
    + 0.18 * field.z, 0.0, 1.0);
  return smoothstep(0.30, 0.72, raw);
}
fn meshPoint(vertex: u32, instance: u32) -> vec3f {
  // The vertex-indexed perturbation is shared by adjacent faces, preserving a
  // watertight convex silhouette while breaking the perfect base polyhedron.
  let irregular = 0.76 + 0.34 * random01(instance, 31u + vertex);
  return normalize(ROCK_VERTICES[vertex]) * irregular;
}
fn mediumLight(center: vec3f) -> vec2f {
  // Debris is lit by the medium it is embedded in, with no artificial floor.
  // x: ambient glow proportional to the local plasma emission proxy — where
  // the smoke's perceived silhouette collapses, so does the debris.
  // y: directional irradiance from the hot inner annulus, gated to the disk's
  // support because the intervening medium absorbs it farther out.
  let radius = max(length(center.xy), 0.001);
  let dShape = debrisDensityShape(radius);
  let halfH = debrisBaseHalfHeight(radius, dShape);
  let vertical = exp(-0.5*center.z*center.z/max(halfH*halfH, 1e-6));
  let ambient = dShape*mix(0.35, 1.0, vertical);
  // The equatorial body absorbs most inner-annulus light before it reaches
  // matter far above or below the plane; without this, high-|z| foreground
  // rocks bloom as isolated orange points over the dim haze.
  let inner = clamp(10.0/(radius*radius+4.0), 0.0, 1.1)
    *pow(clamp(dShape, 0.0, 1.0), 0.6)
    *mix(0.25, 1.0, vertical);
  return vec2f(ambient, inner);
}

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) normal: vec3f,
  @location(1) @interpolate(flat) center: vec3f,
  // tint, visibility, impostor flag, observer distance
  @location(2) @interpolate(flat) misc: vec4f,
  @location(3) localUv: vec2f,
  // x: crust bed darkness — rocks inside dark clumps are the clump and stay
  // mostly unlit; rocks in cracks catch the glow.
  @location(4) @interpolate(flat) bed: vec2f,
  @location(5) @interpolate(flat) lodScreen: vec4f,
}

@vertex
fn vs(@builtin(vertex_index) vertexIndex: u32,
      @builtin(instance_index) instance: u32) -> VertexOut {
  var out: VertexOut;
  let inner = U.disk.x;
  let outer = U.disk.y;

  // Both tiers read the member record the expansion pass wrote; the large
  // tier's also carries the orbit angle that orients its mesh. The override
  // constant folds the unused side away.
  var center = vec3f(0.0);
  var scale = vec3f(0.0);
  var tint = 0.0;
  var virtualInstance = 0u;
  var streamWeight = 0.0;
  var clumpDark = 0.0;
  var radial = vec3f(1.0, 0.0, 0.0);
  var tangent = vec3f(0.0, 1.0, 0.0);
  {
    var recordBase = instance * 3u;
    var r0 = vec4f(0.0);
    var r1 = vec4f(0.0);
    var r2 = vec4f(0.0);
    if (MICRO_DEBRIS) {
      r0 = microRecords[recordBase];
      r1 = microRecords[recordBase + 1u];
      r2 = microRecords[recordBase + 2u];
    } else {
      r0 = largeRecords[recordBase];
      r1 = largeRecords[recordBase + 1u];
      r2 = largeRecords[recordBase + 2u];
      radial = vec3f(cos(r2.z), sin(r2.z), 0.0);
      tangent = vec3f(-radial.y, radial.x, 0.0);
    }
    center = r0.xyz;
    tint = r0.w;
    scale = r1.xyz;
    virtualInstance = u32(r1.w);
    streamWeight = r2.x;
    clumpDark = r2.y;
  }
  let observerDistance = distance(center, U.camPosTan.xyz);

  // ---- visibility: physical guards only, never a distance LOD ----
  // The inline integrator veils and eventually absorbs far debris with real
  // optical depth, so no observer-distance window exists to sweep a shell
  // through the disk. What remains: a near-clip guard and the black-hole
  // depth fade beyond which unlensed Euclidean geometry would be wrong.
  let nearFade = smoothstep(0.34, 0.72, observerDistance);
  let centerRelative = center - U.camPosTan.xyz;
  let centerCameraPosition = vec3f(
    dot(centerRelative, U.rightAspect.xyz),
    dot(centerRelative, U.upNear.xyz),
    dot(centerRelative, U.forwardFar.xyz));
  let blackHoleDepth = dot(-U.camPosTan.xyz, U.forwardFar.xyz);
  let foregroundWidth = max(0.8, 0.08 * U.disk.y);
  let foregroundFade = 1.0 - smoothstep(
    blackHoleDepth - foregroundWidth,
    blackHoleDepth + 0.35 * foregroundWidth,
    centerCameraPosition.z);
  // A straight-line image is only valid while the sightline stays outside the
  // photon-capture zone. Matter in the strong-field region whose apparent
  // position lands inside the shadow silhouette would really be lensed out to
  // the rim (and crushed by redshift), so fade it instead of painting glowing
  // grit over the void. A rock immediately in front of the camera is exempt:
  // its direct image legitimately silhouettes against the shadow.
  let rockRadius = length(center);
  let sight = centerRelative / max(observerDistance, 1e-4);
  let sightClosest = max(dot(-U.camPosTan.xyz, sight), 0.0);
  let sightImpact = length(U.camPosTan.xyz + sightClosest * sight);
  let strongField = 1.0 - smoothstep(4.8, 7.0, rockRadius);
  let shadowSight = 1.0 - smoothstep(5.8, 7.6, sightImpact);
  let nearCamera = 1.0 - smoothstep(1.6, 2.6, observerDistance);
  let directImageValid = 1.0
    - strongField * shadowSight * (1.0 - nearCamera);
  let lodFade = nearFade * foregroundFade * directImageValid;
  let geometryScale = sqrt(clamp(lodFade, 0.0, 1.0));

  let projectedHalfSize = max(scale.x, max(scale.y, scale.z))
    / max(centerCameraPosition.z, 0.001)
    / U.camPosTan.w * (0.5 * U.viewport.y);
  let actualProjectedHalfSize = geometryScale * projectedHalfSize;
  // Below ~1/50 px the analytic coverage itself is invisible; skipping is a
  // raster-cost floor, not a visual population change.
  let visible = actualProjectedHalfSize > 0.02;
  var asImpostor = MICRO_DEBRIS || actualProjectedHalfSize < MESH_MIN_HALF_PX;
  // Large rocks draw both representations (60 mesh vertices, then the 6 of
  // the silhouette quad) and hand over between them in the fragment shader
  // with a per-rock hashed mask instead of a hard switch at one size.
  let crossfade = !MICRO_DEBRIS && U.quality.y>0.5;
  let meshWeight = smoothstep(1.08,1.62,actualProjectedHalfSize);
  var drawVertex = vertexIndex;
  var representationWeight = 1.0;
  if (crossfade) {
    asImpostor = vertexIndex>=60u;
    if (asImpostor) {
      drawVertex = vertexIndex-60u;
      representationWeight = 1.0-meshWeight;
    } else {
      representationWeight = meshWeight;
    }
  }
  // Demoted or invisible large rocks collapse 54 of their 60 vertices to a
  // degenerate point; bail before the mesh-point/rotation math instead of
  // paying it per vertex for geometry the rasterizer discards.
  if ((!crossfade && !MICRO_DEBRIS && vertexIndex >= 6u && (asImpostor || !visible))
      || representationWeight<=0.001) {
    out.position = vec4f(2.0, 2.0, 2.0, 1.0);
    out.misc = vec4f(0.0);
    out.normal = vec3f(0.0, 0.0, 1.0);
    out.center = center;
    out.localUv = vec2f(0.0);
    out.bed = vec2f(0.0);
    return out;
  }

  var unscaledWorldOffset = vec3f(0.0);
  var fragmentNormal = normalize(U.camPosTan.xyz - center);
  var localUv = vec2f(0.0);
  var rasterInflation = 1.0;
  let turnSeed = random01(virtualInstance, 14u);
  if (asImpostor) {
    // Camera-facing analytic silhouette of the same rock: the quad is
    // inflated to a guaranteed raster footprint while the true area lives in
    // fractional edge coverage, so sub-pixel debris dims instead of blinking.
    var corner = vec2f(0.0);
    if (drawVertex < 6u) { corner = GRAIN_CORNERS[drawVertex]; }
    let turn = (turnSeed - 0.5) * 0.92;
    let turnC = cos(turn);
    let turnS = sin(turn);
    let rotatedCorner = vec2f(
      turnC * corner.x - turnS * corner.y,
      turnS * corner.x + turnC * corner.y);
    var quadHalf = vec2f(scale.y, scale.z);
    if (!MICRO_DEBRIS) {
      let meanScale = (scale.x + scale.y + scale.z) / 3.0;
      quadHalf = vec2f(1.15 * meanScale);
    }
    rasterInflation = clamp(
      U.quality.x / max(actualProjectedHalfSize, 1e-4), 1.0, 16.0);
    unscaledWorldOffset =
      U.rightAspect.xyz * rotatedCorner.x * quadHalf.x
      + U.upNear.xyz * rotatedCorner.y * quadHalf.y;
    localUv = corner * rasterInflation;
  } else {
    var turnAxis = vec3f(
      random01(virtualInstance, 11u) * 2.0 - 1.0,
      random01(virtualInstance, 12u) * 2.0 - 1.0,
      random01(virtualInstance, 13u) * 2.0 - 1.0);
    turnAxis = normalize(turnAxis + vec3f(0.001, 0.002, 0.003));
    let turn = turnSeed * 2.0 * PI;
    let faceStart = (drawVertex / 3u) * 3u;
    let i0 = ROCK_INDICES[faceStart];
    let i1 = ROCK_INDICES[faceStart + 1u];
    let i2 = ROCK_INDICES[faceStart + 2u];
    let q0 = rotateAxis(meshPoint(i0, virtualInstance) * scale, turnAxis, turn);
    let q1 = rotateAxis(meshPoint(i1, virtualInstance) * scale, turnAxis, turn);
    let q2 = rotateAxis(meshPoint(i2, virtualInstance) * scale, turnAxis, turn);
    var q = q0;
    if (drawVertex % 3u == 1u) { q = q1; }
    if (drawVertex % 3u == 2u) { q = q2; }
    unscaledWorldOffset =
      radial * q.x + tangent * q.y + vec3f(0.0, 0.0, q.z);
    let localNormal = normalize(cross(q1 - q0, q2 - q0));
    fragmentNormal = normalize(
      radial * localNormal.x + tangent * localNormal.y
      + vec3f(0.0, 0.0, localNormal.z));
  }

  let worldOffset = unscaledWorldOffset * geometryScale * rasterInflation;
  let worldPosition = center + worldOffset;
  let relative = worldPosition - U.camPosTan.xyz;
  let cameraPosition = vec3f(
    dot(relative, U.rightAspect.xyz),
    dot(relative, U.upNear.xyz),
    dot(relative, U.forwardFar.xyz));
  out.normal = fragmentNormal;
  out.center = center;
  out.misc = vec4f(
    tint,
    select(0.0, 1.0, visible),
    select(0.0, 1.0, asImpostor),
    observerDistance);
  out.localUv = localUv;
  out.bed = vec2f(clumpDark,meshWeight);
  // The rock centre in pixels, its projected half size and its id: the
  // frame of the crossfade mask, fixed to the rock rather than the screen.
  let centreNdc = vec2f(centerCameraPosition.x/(U.camPosTan.w*U.rightAspect.w),
    centerCameraPosition.y/U.camPosTan.w)/max(centerCameraPosition.z,0.001);
  out.lodScreen = vec4f((vec2f(0.5,-0.5)*centreNdc+vec2f(0.5))*U.viewport.xy+U.jitter.xy,
    actualProjectedHalfSize,f32(virtualInstance));

  let nearPlane = U.upNear.w;
  let farPlane = max(
    U.forwardFar.w,
    length(U.camPosTan.xyz) + U.disk.y + 2.0);
  if (!visible || cameraPosition.z <= nearPlane) {
    out.position = vec4f(2.0, 2.0, 2.0, 1.0);
    out.misc.y = 0.0;
    return out;
  }
  let clipZ = farPlane / (farPlane - nearPlane) * cameraPosition.z
    - farPlane * nearPlane / (farPlane - nearPlane);
  out.position = vec4f(
    // The same sub-pixel jitter as the geodesic rays, so debris edges
    // integrate under the temporal resolve instead of staying raw.
    cameraPosition.x / (U.camPosTan.w * U.rightAspect.w)
      + U.jitter.x * 2.0 / U.viewport.x * cameraPosition.z,
    cameraPosition.y / U.camPosTan.w
      - U.jitter.y * 2.0 / U.viewport.y * cameraPosition.z,
    clipZ,
    cameraPosition.z);
  return out;
}

struct FragOut {
  // Premultiplied radiance + coverage, composited by the inline integrator
  // at this layer's distance along each geodesic.
  @location(0) color: vec4f,
  // Coverage-weighted distance accumulator (dist·coverage, coverage): the
  // integrator recovers the mean debris distance per pixel from x/y.
  @location(1) dist: vec4f,
  // The middle and far layers' pairs when LAYERS_AT_ONCE (location 0 and 1
  // are then the near layer's). A zero leaves its target as it was under
  // both blend modes; a pipeline with two targets ignores these.
  @location(2) color1: vec4f,
  @location(3) dist1: vec4f,
  @location(4) color2: vec4f,
  @location(5) dist2: vec4f,
}

@fragment
fn fs(in: VertexOut, @builtin(front_facing) frontFacing: bool) -> FragOut {
  // fwidth converts the irregular silhouette into pixel coverage. The
  // inflated quad guarantees fragment invocation even when the true shard
  // is sub-pixel, eliminating binary sample-centre fizzle. Derivatives are
  // computed unconditionally (uniform control flow); the mesh path simply
  // ignores them.
  let theta = atan2(in.localUv.y, in.localUv.x);
  let edge = 0.74
    + 0.10 * sin(3.0 * theta + 11.0 * in.misc.x)
    + 0.055 * sin(5.0 * theta - 7.0 * in.misc.x);
  let signedDistance = length(in.localUv) - edge;
  let antialiasWidth = max(fwidth(signedDistance), 0.012);
  var coverage = in.misc.y;
  if (in.misc.z > 0.5) {
    coverage *= 1.0 - smoothstep(
      -antialiasWidth, antialiasWidth, signedDistance);
  }
  if (coverage <= 0.002) { discard; }
  // Mesh/silhouette crossfade: a hashed mask on cells fixed to the rock,
  // blended between two cell sizes so it does not pop as the rock shrinks,
  // keeps each pixel in exactly one representation (bed.y: the mesh weight).
  if (!MICRO_DEBRIS && U.quality.y>0.5) {
    let objectUv = (in.position.xy-in.lodScreen.xy)/max(in.lodScreen.z,0.01);
    let level = log2(max(in.lodScreen.z,1.0));
    let scale = exp2(floor(level));
    let c0 = vec2i(floor(objectUv*scale));
    let c1 = vec2i(floor(objectUv*scale*2.0));
    let seed = u32(in.lodScreen.w);
    let h0 = f32(hashU32((bitcast<u32>(c0.x)*73856093u)^(bitcast<u32>(c0.y)*19349663u)^seed)
      &0x00ffffffu)/16777216.0;
    let h1 = f32(hashU32((bitcast<u32>(c1.x)*73856093u)^(bitcast<u32>(c1.y)*19349663u)^seed)
      &0x00ffffffu)/16777216.0;
    let mask = mix(h0,h1,fract(level));
    if ((in.misc.z>0.5 && mask<in.bed.y) || (in.misc.z<0.5 && mask>=in.bed.y)) { discard; }
  }
  // Depth layers: a fragment belongs to the layer its distance falls in
  // relative to last frame's medium span (bucketSpan in debris-depth.ts,
  // same fallback). Drawn one layer per pass, it stays only in the pass of
  // its layer (extra.y); drawn all at once, it goes to that layer's targets.
  var bucket = 0u;
  if (U.extra.y>=0.0) {
    let p = vec2i(in.position.xy);
    let raw = textureLoad(previousVolumeSpan,p,0,0).xy;
    var span = bitcast<vec2f>(raw);
    let d = length(U.camPosTan.xyz);
    if (!(span.x>0.0 && span.y>=span.x && span.y<1e5)) {
      span = vec2f(max(0.1,d-0.5*U.disk.y),d+0.5*U.disk.y);
    }
    bucket = 2u;
    if (in.misc.w<span.x) {
      bucket = 0u;
    } else if (in.misc.w<span.y) {
      bucket = 1u;
    }
    if (!LAYERS_AT_ONCE && bucket!=u32(U.extra.y)) { discard; }
  }
  let normal = select(-in.normal, in.normal, frontFacing);
  let cylindricalRadius = max(length(in.center.xy), 0.001);
  // Non-emissive matter lit by the disk itself: ambient glow follows the
  // local emission proxy and the hot inner annulus supplies the directional
  // term. Debris outside the medium's visible support goes dark with it
  // instead of floating as bright confetti past the smoke's edge.
  let light = mediumLight(in.center);
  let lightDirection = normalize(vec3f(
    -in.center.x, -in.center.y, 0.28 * cylindricalRadius));
  let diffuse = max(dot(normal, lightDirection), 0.0);
  let topFill = 0.5 + 0.5 * abs(normal.z);
  // Rocks inherit their bed's darkness: inside a dark clump the ambient
  // glow is mostly gone (the clump IS the dark matter), while the inner
  // annulus still rim-lights crack-side faces. This keeps debris reading as
  // dark grain against glow, never lit gravel over a darkened bed.
  let bed = in.bed.x;
  var illumination = U.viewport.z * (
    0.85 * light.x * (0.55 + 0.45 * topFill) * mix(1.0, 0.22, bed)
    + 1.2 * light.y * (0.10 + 0.90 * diffuse) * mix(1.0, 0.45, bed));
  // Reflected light climbs out of the same potential the smoke's transfer
  // does: dim by the relative (g_rock/g_camera)^4, so inner-cavity debris
  // fades toward black with the medium instead of glowing beside the shadow.
  // U.disk.w carries the camera lapse.
  if (U.disk.w > 0.0) {
    // Reissner-Nordstrom-form lapse; jitter.z = charge squared (0 for Kerr).
    let rockR = max(length(in.center), 2.05);
    let lapse = sqrt(max(1.0 - 2.0 / rockR + U.jitter.z / (rockR * rockR), 0.0))
      / U.disk.w;
    illumination *= clamp(lapse * lapse * lapse * lapse, 0.0, 1.2);
  }
  // Desaturated char-brown family: the reference grain reads as burnt crust
  // against cream glow, never as saturated orange confetti.
  var albedo = mix(vec3f(0.075, 0.030, 0.010),
                   vec3f(0.46, 0.155, 0.044), in.misc.x);
  if (MICRO_DEBRIS) {
    // Grit cuts granular silhouettes out of the luminous medium rather than
    // becoming a second emission layer.
    illumination *= 0.80;
    albedo = mix(vec3f(0.025, 0.007, 0.002),
                 vec3f(0.30, 0.065, 0.010), in.misc.x);
  }
  let reflected = albedo * illumination;
  let color = vec4f(reflected * coverage, coverage);
  let dist = vec4f(in.misc.w * coverage, coverage, 0.0, 0.0);
  var out: FragOut;
  if (!LAYERS_AT_ONCE || bucket==0u) {
    out.color = color;
    out.dist = dist;
  } else if (bucket==1u) {
    out.color1 = color;
    out.dist1 = dist;
  } else {
    out.color2 = color;
    out.dist2 = dist;
  }
  return out;
}
`;
