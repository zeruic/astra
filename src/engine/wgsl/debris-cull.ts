/* GPU culling and expansion of the rock population.

   The vertex shaders were evaluating the cluster occupancy gates (two
   filtered 3D noise fetches plus hash math) for every one of ~10.6M vertex
   invocations, although the gates are constant per cluster, time-invariant
   in co-moving material space, and mostly dead. Now the cull pass grades
   each shared cluster once per frame (12,288 per unit of rock population);
   the two expansion passes run the member placement once per member of a
   live cluster and append one record per surviving rock that the raster
   could draw at all (rockDrawn); the finalize pass writes both tiers'
   indirect draw arguments. The raster reads one record
   per instance. Member randoms key on virtual instance ids, so the
   population is the same whatever order the records land in. */

export const DEBRIS_CLUSTER_COUNT = 12288;

const DEBRIS_CULL_SHARED_W = /* wgsl */ `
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
const PI: f32 = 3.141592653589793;
const CLUSTER_ID_SALT: u32 = 0x51ed270bu;
/* Prograde Keplerian rate; motion.z = spin, jitter.z = charge squared. The
   Kerr-Newman form replaces sqrt(r) by sqrt(r - q^2); q = 0 keeps the Kerr
   expression bit for bit. */
fn debrisKepler(rho: f32) -> f32 {
  if (U.jitter.z > 0.0) {
    let s = sqrt(max(rho - U.jitter.z, 1e-6));
    return s / (rho * rho + U.motion.z * s);
  }
  return 1.0 / (rho * sqrt(rho) + U.motion.z);
}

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
fn debrisDensityShape(radius: f32) -> f32 {
  let referenceScale = 25.0/max(U.disk.y,1e-5);
  let r = radius*referenceScale;
  let inner = U.disk.x*referenceScale;
  let x = clamp((r-inner)/max(25.0-inner,1e-6),0.0,1.0);
  let curve = max(1.0,(25.0-inner)/10.0);
  var effective = x;
  if (abs(curve-1.0) >= 1e-5) {
    effective = clamp((-1.0+sqrt(max(
      0.0,1.0+4.0*curve*curve*x-4.0*x*curve)))
      /(2.0*curve-2.0),0.0,1.0);
  }
  let alpha = 0.9;
  let beta = 1.5;
  let norm = pow(alpha+beta,alpha+beta)
    /max(pow(alpha,alpha)*pow(beta,beta),1e-8);
  return norm*pow(max(effective,1e-8),alpha)
    *pow(max(1.0-effective,1e-8),beta);
}
fn debrisBaseHalfHeight(radius: f32, densityShape: f32) -> f32 {
  let referenceScale = 25.0/max(U.disk.y,1e-5);
  let referenceRadius = radius*referenceScale;
  let thicknessScale = U.disk.z/0.055;
  let thin = 0.75*thicknessScale;
  let hopper = 0.40*thicknessScale;
  let geometricThin = thin+max(0.0,(referenceRadius-3.0)*hopper);
  return max(0.008,geometricThin*densityShape/referenceScale);
}
/* False for a rock the raster's vertex shader (debris.ts, vs) leaves without
   a single fragment: faded out completely (closer than the near fade, beyond
   the hole's depth, or a direct image that is not valid in the strong
   field), behind the camera, or outside the view. The fade tests repeat the
   vertex shader's expressions with each threshold moved slightly to the
   drawn side; the view test bounds the rock by a sphere of twice its
   largest half extent plus the two pixels a small rock's quad is inflated
   to. */
fn rockDrawn(center: vec3f, scale: vec3f) -> bool {
  let relative = center-U.camPosTan.xyz;
  let observerDistance = length(relative);
  if (observerDistance <= 0.33) { return false; }
  let view = vec3f(dot(relative,U.rightAspect.xyz),dot(relative,U.upNear.xyz),
    dot(relative,U.forwardFar.xyz));
  let blackHoleDepth = dot(-U.camPosTan.xyz,U.forwardFar.xyz);
  let foregroundWidth = max(0.8,0.08*U.disk.y);
  if (view.z >= blackHoleDepth+0.35*foregroundWidth+0.001) { return false; }
  let sight = relative/max(observerDistance,1e-4);
  let sightClosest = max(dot(-U.camPosTan.xyz,sight),0.0);
  let sightImpact = length(U.camPosTan.xyz+sightClosest*sight);
  if (length(center) <= 4.79 && sightImpact <= 5.79 && observerDistance >= 2.61) { return false; }
  let tanY = U.camPosTan.w;
  let tanX = tanY*U.rightAspect.w;
  let depth = max(view.z,0.0);
  let bound = 2.0*max(scale.x,max(scale.y,scale.z))+2.0*depth*tanY/(0.5*U.viewport.y);
  if (view.z+bound <= U.upNear.w) { return false; }
  if (abs(view.x) > depth*tanX+bound*(1.0+tanX)) { return false; }
  if (abs(view.y) > depth*tanY+bound*(1.0+tanY)) { return false; }
  return true;
}
`;

export const DEBRIS_CULL_W = /* wgsl */ `
${DEBRIS_CULL_SHARED_W}
@group(0) @binding(1) var debrisNoise: texture_3d<f32>;
@group(0) @binding(2) var debrisNoiseSampler: sampler;
// Per cluster: alive flag, stream weight, crust darkness.
@group(0) @binding(3) var<storage, read_write> clusterInfo: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let cluster = gid.x+gid.y*groups.x*64u;
  if (cluster >= u32(U.extra.x)) { return; }
  let inner = U.disk.x;
  let outer = U.disk.y;
  let clusterRadiusMix = clusterRandom(cluster, 1u);
  let clusterAngle0 = 2.0 * PI * clusterRandom(cluster, 2u);
  let clusterZUnit = (clusterRandom(cluster, 3u) + clusterRandom(cluster, 4u)
    + clusterRandom(cluster, 5u) - 1.5) / 1.5;
  let clusterRadius = sqrt(mix(inner * inner, outer * outer, clusterRadiusMix));
  let clusterShape = debrisDensityShape(clusterRadius);
  let clusterHalf = debrisBaseHalfHeight(clusterRadius, clusterShape);
  let p = vec3f(
    0.075 * clusterRadius,
    clusterAngle0 / (2.0 * PI) + 0.11 * log(max(clusterRadius, 1.0)),
    0.35 * clusterZUnit * clusterHalf);
  let field = textureSampleLevel(debrisNoise, debrisNoiseSampler, p, 0.0);
  let raw = clamp(0.52 * field.x + 0.30 * field.y
    + 0.18 * field.z, 0.0, 1.0);
  let streamWeight = smoothstep(0.30, 0.72, raw);
  let crustPosition = vec3f(
    0.80 * clusterRadius,
    clusterAngle0 / (2.0 * PI) + 0.55 * log(max(clusterRadius, 1.0)),
    0.37);
  let crustField = textureSampleLevel(
    debrisNoise, debrisNoiseSampler, crustPosition, 0.0);
  let crust = clamp(0.80 * crustField.y + 0.20 * crustField.w, 0.0, 1.0);
  let outerness = smoothstep(0.30, 0.80, clusterRadiusMix);
  let clumpDark = smoothstep(mix(0.44, 0.29, outerness),
    mix(0.56, 0.41, outerness), crust);
  let streamOccupied = clusterRandom(cluster, 24u)
    < mix(0.34, 1.0, pow(streamWeight, 1.1))
      * mix(0.45, 1.0, clumpDark);
  let radialOccupied = clusterRandom(cluster, 25u)
    < pow(clamp(clusterShape, 0.0, 1.0), 0.9);
  let verticalOccupied = clusterRandom(cluster, 26u)
    < pow(max(0.0, 1.0 - abs(clusterZUnit)), 1.5);
  let alive = streamOccupied && radialOccupied && verticalOccupied;
  clusterInfo[cluster] = vec4f(
    select(0.0, 1.0, alive), streamWeight, clumpDark, 0.0);
}
`;

export const MICRO_MEMBER_BUDGET = 786432;

export const DEBRIS_EXPAND_MICRO_W = /* wgsl */ `
${DEBRIS_CULL_SHARED_W}
@group(0) @binding(1) var<storage, read> clusterInfo: array<vec4f>;
// Micro member records: r0 = centre + tint, r1 = quad half extents +
// virtual id, r2 = stream weight + crust darkness.
@group(0) @binding(2) var<storage, read_write> microRecords: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> microCount: atomic<u32>;

const MICRO_VIRTUAL_OFFSET: u32 = 98304u;
const MICRO_CLUSTER_MEMBERS: u32 = 64u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let localId = gid.x+gid.y*groups.x*64u;
  if (localId >= u32(U.extra.x)*64u) { return; }
  let cluster = localId / MICRO_CLUSTER_MEMBERS;
  let member = localId % MICRO_CLUSTER_MEMBERS;
  let info = clusterInfo[cluster];
  if (info.x < 0.5) { return; }
  let streamWeight = info.y;
  // Each further unit of rock population takes a fresh id range
  // (884736 = 98304 large + 786432 micro ids).
  let virtualInstance = MICRO_VIRTUAL_OFFSET+(localId%${MICRO_MEMBER_BUDGET}u)
    +(localId/${MICRO_MEMBER_BUDGET}u)*884736u;
  let fullness = mix(0.82, 1.0, clusterRandom(cluster, 28u));
  if (random01(virtualInstance, 22u) >= fullness) { return; }

  let inner = U.disk.x;
  let outer = U.disk.y;
  let clusterRadiusMix = clusterRandom(cluster, 1u);
  let clusterAngle0 = 2.0 * PI * clusterRandom(cluster, 2u);
  let clusterZUnit = (clusterRandom(cluster, 3u) + clusterRandom(cluster, 4u)
    + clusterRandom(cluster, 5u) - 1.5) / 1.5;
  let clusterRadius = sqrt(mix(inner * inner, outer * outer, clusterRadiusMix));

  let train = pow(clusterRandom(cluster, 27u), 1.6);
  let isField = clusterRandom(cluster, 29u) < 0.24;
  var tangentialHalf = mix(0.35, 2.20, train) * (0.6 + 0.8 * streamWeight);
  var radialHalf = 0.075 * tangentialHalf;
  var verticalSpread = 0.30;
  if (isField) {
    tangentialHalf *= 6.0;
    radialHalf *= 5.0;
    verticalSpread = 0.55;
  }
  tangentialHalf *= 1.3;
  radialHalf *= 1.4;
  let sizeClass = mix(0.62, 2.00, pow(clusterRandom(cluster, 30u), 2.2));

  let mT = random01(virtualInstance, 40u) + random01(virtualInstance, 41u) - 1.0;
  let mR = random01(virtualInstance, 42u) + random01(virtualInstance, 43u) - 1.0;
  let mZ = random01(virtualInstance, 44u) + random01(virtualInstance, 45u) - 1.0;
  let radius = clamp(clusterRadius + mR * radialHalf,
    inner + 0.05, outer - 0.02);
  let zUnit = clamp(
    clusterZUnit + mZ * verticalSpread * (1.0 - abs(clusterZUnit)),
    -1.0, 1.0);
  let deltaAngle = mT * tangentialHalf / max(clusterRadius, 1e-3);

  let omega = debrisKepler(clusterRadius);
  let rateScale = 0.70710678 * pow(U.disk.y / 25.0, 1.5);
  let debrisOmega = -rateScale * omega;
  let debrisPivot = -rateScale * U.motion.w;
  let angle = clusterAngle0 + deltaAngle + U.motion.y
    + (debrisOmega - debrisPivot) * U.motion.x;
  let radial = vec3f(cos(angle), sin(angle), 0.0);
  let logRadius = log(max(radius, 1.0));

  let radialDensity = debrisDensityShape(radius);
  let baseHalfHeight = debrisBaseHalfHeight(radius, radialDensity);
  let halfHeight = baseHalfHeight * mix(0.68, 1.30, streamWeight);
  let sheetHalf = 0.42 * halfHeight;
  let stratumShift = sheetHalf * (
    0.16 * sin(3.0 * angle + 4.6 * logRadius)
    + 0.10 * sin(7.0 * angle - 2.2 * logRadius));
  let center = vec3f(
    radial.xy * radius,
    zUnit * sheetHalf + stratumShift);

  let sizeSample = random01(virtualInstance, 6u);
  let baseSize = sqrt(sizeClass) * (0.0030 + 0.0105 * pow(sizeSample, 2.2));
  let scale = baseSize * vec3f(
    mix(0.52, 0.96, random01(virtualInstance, 8u)),
    mix(1.02, 1.92, random01(virtualInstance, 9u)),
    mix(0.66, 1.10, random01(virtualInstance, 10u)));
  if (!rockDrawn(center,scale)) { return; }

  let slot = atomicAdd(&microCount, 1u);
  // Validation can pin the record order (quality.w): atomic slots make the
  // raster draw order, and so its blending, differ from run to run.
  let base = select(slot, localId, U.quality.w > 0.5) * 3u;
  microRecords[base] = vec4f(center, random01(virtualInstance, 15u));
  microRecords[base + 1u] = vec4f(scale, f32(virtualInstance));
  microRecords[base + 2u] = vec4f(streamWeight, info.z, 0.0, 0.0);
}
`;

export const LARGE_MEMBER_BUDGET_TOTAL = 98304;

export const DEBRIS_EXPAND_LARGE_W = /* wgsl */ `
${DEBRIS_CULL_SHARED_W}
@group(0) @binding(1) var<storage, read> clusterInfo: array<vec4f>;
// Large member records: r0 = centre + tint, r1 = mesh scale + virtual id,
// r2 = stream weight, crust darkness, orbit angle (frame stored exactly —
// never reconstructed from the centre).
@group(0) @binding(2) var<storage, read_write> largeRecords: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> largeCount: atomic<u32>;

const LARGE_CLUSTER_MEMBERS_E: u32 = 8u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let localId = gid.x+gid.y*groups.x*64u;
  if (localId >= u32(U.extra.x)*8u) { return; }
  let cluster = localId / LARGE_CLUSTER_MEMBERS_E;
  let virtualInstance = (localId%${LARGE_MEMBER_BUDGET_TOTAL}u)
    +(localId/${LARGE_MEMBER_BUDGET_TOTAL}u)*884736u;
  let info = clusterInfo[cluster];
  if (info.x < 0.5) { return; }
  let streamWeight = info.y;
  let fullness = mix(0.82, 1.0, clusterRandom(cluster, 28u));
  if (random01(virtualInstance, 22u) >= fullness) { return; }

  let inner = U.disk.x;
  let outer = U.disk.y;
  let clusterRadiusMix = clusterRandom(cluster, 1u);
  let clusterAngle0 = 2.0 * PI * clusterRandom(cluster, 2u);
  let clusterZUnit = (clusterRandom(cluster, 3u) + clusterRandom(cluster, 4u)
    + clusterRandom(cluster, 5u) - 1.5) / 1.5;
  let clusterRadius = sqrt(mix(inner * inner, outer * outer, clusterRadiusMix));

  let train = pow(clusterRandom(cluster, 27u), 1.6);
  let isField = clusterRandom(cluster, 29u) < 0.24;
  var tangentialHalf = mix(0.35, 2.20, train) * (0.6 + 0.8 * streamWeight);
  var radialHalf = 0.075 * tangentialHalf;
  var verticalSpread = 0.20;
  if (isField) {
    tangentialHalf *= 6.0;
    radialHalf *= 5.0;
    verticalSpread = 0.55;
  }
  let sizeClass = mix(0.62, 2.00, pow(clusterRandom(cluster, 30u), 2.2));

  let mT = random01(virtualInstance, 40u) + random01(virtualInstance, 41u) - 1.0;
  let mR = random01(virtualInstance, 42u) + random01(virtualInstance, 43u) - 1.0;
  let mZ = random01(virtualInstance, 44u) + random01(virtualInstance, 45u) - 1.0;
  let radius = clamp(clusterRadius + mR * radialHalf,
    inner + 0.05, outer - 0.02);
  let zUnit = clamp(
    clusterZUnit + mZ * verticalSpread * (1.0 - abs(clusterZUnit)),
    -1.0, 1.0);
  let deltaAngle = mT * tangentialHalf / max(clusterRadius, 1e-3);

  let omega = debrisKepler(clusterRadius);
  let rateScale = 0.70710678 * pow(U.disk.y / 25.0, 1.5);
  let debrisOmega = -rateScale * omega;
  let debrisPivot = -rateScale * U.motion.w;
  let angle = clusterAngle0 + deltaAngle + U.motion.y
    + (debrisOmega - debrisPivot) * U.motion.x;
  let radial = vec3f(cos(angle), sin(angle), 0.0);
  let logRadius = log(max(radius, 1.0));

  let radialDensity = debrisDensityShape(radius);
  let baseHalfHeight = debrisBaseHalfHeight(radius, radialDensity);
  let halfHeight = baseHalfHeight * mix(0.68, 1.30, streamWeight);
  let sheetHalf = 0.42 * halfHeight;
  let stratumShift = sheetHalf * (
    0.16 * sin(3.0 * angle + 4.6 * logRadius)
    + 0.10 * sin(7.0 * angle - 2.2 * logRadius));
  let center = vec3f(
    radial.xy * radius,
    zUnit * sheetHalf + stratumShift);

  let sizeSample = random01(virtualInstance, 6u);
  let rareSample = random01(virtualInstance, 7u);
  let baseSize = sizeClass * (0.0042 + 0.0165 * pow(sizeSample, 2.6)
    + 0.028 * smoothstep(0.985, 1.0, rareSample));
  let scale = baseSize * vec3f(
    mix(0.55, 1.18, random01(virtualInstance, 8u)),
    mix(0.80, 1.85, random01(virtualInstance, 9u)),
    mix(0.48, 1.05, random01(virtualInstance, 10u)));
  if (!rockDrawn(center,scale)) { return; }

  let slot = atomicAdd(&largeCount, 1u);
  // Validation can pin the record order (quality.w): atomic slots make the
  // raster draw order, and so its blending, differ from run to run.
  let base = select(slot, localId, U.quality.w > 0.5) * 3u;
  largeRecords[base] = vec4f(center, random01(virtualInstance, 15u));
  largeRecords[base + 1u] = vec4f(scale, f32(virtualInstance));
  largeRecords[base + 2u] = vec4f(streamWeight, info.z, angle, 0.0);
}
`;

export const DEBRIS_CULL_FINALIZE_W = /* wgsl */ `
// [vertexCount, instanceCount, firstVertex, firstInstance], large then micro.
@group(0) @binding(0) var<storage, read_write> drawArgs: array<u32, 8>;
// The last two vec4s of the rock uniform.
struct DrawMode { padding: array<vec4f,8>, extra: vec4f, quality: vec4f }
@group(0) @binding(1) var<uniform> drawMode: DrawMode;
@group(0) @binding(2) var<storage, read_write> largeCount: atomic<u32>;
@group(0) @binding(3) var<storage, read_write> microCount: atomic<u32>;

@compute @workgroup_size(1)
fn main() {
  // 60 mesh vertices, plus the 6 of the silhouette quad a large rock
  // crossfades to (quality.y).
  drawArgs[0] = select(60u,66u,drawMode.quality.y>0.5);
  let ordered = drawMode.quality.w > 0.5;
  drawArgs[1] = select(atomicLoad(&largeCount), u32(drawMode.extra.x) * 8u, ordered);
  drawArgs[2] = 0u;
  drawArgs[3] = 0u;
  drawArgs[4] = 6u;
  drawArgs[5] = select(atomicLoad(&microCount), u32(drawMode.extra.x) * 64u, ordered);
  drawArgs[6] = 0u;
  drawArgs[7] = 0u;
}
`;
