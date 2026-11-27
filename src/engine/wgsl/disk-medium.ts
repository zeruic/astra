// SPDX-License-Identifier: GPL-3.0-only
/*
 * The disk medium: the procedural accretion disk that the march
 * (wgsl/inline-volume.ts) integrates inside every geodesic chord, and the
 * envelope the rocks share with it.
 *
 * ADAPTED FROM NPGS. The medium is a WGSL adaptation of the disk shader of
 * NPGS, https://github.com/baopinshui/NPGS (file
 * NPGS/Sources/Engine/Shaders/BlackHole_common.glsl: DiskColor,
 * GenerateAccretionDiskNoise, PerlinNoise, Shape, SoftSaturate; read at
 * commit c45907c and again at master on 2026-11-27). NPGS is licensed under
 * the GNU General Public License, version 3. This file and
 * wgsl/noise-bake.ts are therefore under GPL-3.0 only, and so is the
 * application as a whole; the other source files are also offered under
 * the MIT licence (see README.md, LICENSE and LICENSE-MIT).
 *
 * From NPGS, with its tuned constants: the funnel envelope
 * 0.75 + 0.40 (r - 3) and the inner cloud bound; the effective radius and
 * the density shape x^0.9 (1 - x)^1.5; the noise-perturbed thickness; the
 * spiral inflow angle that keeps the pattern from winding up; the body
 * noise, its seam blend and the outer density wave; the separately rotating
 * inner cloud; the brightness, boost and inner-brightening terms; and the
 * chroma-weighted accumulation with per-channel extinction. The functions
 * named npgs* and the constants named NPGS_* mark them.
 *
 * Changed or added for Astra, from 2026-07-31 on: translated from GLSL to
 * WGSL (spin axis z, M = 1); every disk size mapped onto the reference's
 * 25-unit domain; the eleven-octave noise product replaced by a
 * reconstruction from textures baked at start-up, filtered by the ray
 * footprint (npgsDiskNoise, wgsl/noise-bake.ts); the octave window moved
 * coarser near the critical curve; each step integrated analytically with
 * the transmission carried through its logarithm (npgsAccumulate); the
 * coupling to the debris stream field and to the rock depth buckets
 * (inlineMaterialStep, from "ringNoiseLod > 0" on); the substep march with
 * its culls and its jittered phase (inlineMarchChord); and the relativistic
 * transfer factors, which come from Astra's own tracer.
 */

/* The medium, as one block of the march shader (between the geodesic code
   and the output stage: see INLINE_VOLUME_W). */
export const DISK_MEDIUM_W = /* wgsl */ `
const NPGS_PI = 3.141592653589793;
const NPGS_REFERENCE_OUTER = 25.0;
const NPGS_REFERENCE_THIN = 0.75;
const NPGS_REFERENCE_HOPPER = 0.40;
const NPGS_SHAPE_NORM: f32 = 4.8927365644105745;
fn materialSpectral(logT: f32) -> vec3f {
  return exp(logT*vec3f(1.0,1.6,2.5));
}
// NPGS's custom display mapping suppresses low radiance more strongly than
// Astra's ACES path. These are display-pipeline unit conversions: they retain
// the reference density topology and opacity ordering rather than retuning the
// procedural field to compensate for the host tone mapper.
const NPGS_TO_ASTRA_RADIANCE = 0.24;
const NPGS_TO_ASTRA_OPACITY = 0.34;

fn npgsWrapAngle(a: f32) -> f32 {
  return atan2(sin(a),cos(a));
}
fn npgsSoftSaturate(x: f32) -> f32 {
  return 1.0-1.0/(max(x,0.0)+1.0);
}
fn npgsShape(x0: f32, alpha: f32, beta: f32) -> f32 {
  let x = clamp(x0,0.0,1.0);
  return NPGS_SHAPE_NORM*pow(max(x,1e-8),alpha)*pow(max(1.0-x,1e-8),beta);
}
fn bakedLevelWeight(l: f32, s: f32, e: f32) -> f32 {
  return max(0.0, min(e, l+1.0)-max(s, l));
}
fn npgsDiskNoise(p: vec3f, s: f32, e: f32, contrast: f32) -> f32 {
  // Log-domain reconstruction of the eleven-octave product from the startup
  // bake (see wgsl/noise-bake.ts): the per-octave ln(1+0.1v) terms sum with
  // the original window weights, and ln(10) cancels against the 0.1 of the
  // reference's display transform. Two to three fetches replace ~33 lattice
  // evaluations per call. Levels 7+ carry zero weight for every reachable
  // window and are dropped.
  var accLog = 0.0;
  var accVariance = 0.0;
  let wm2 = bakedLevelWeight(-2.0,s,e); let wm1 = bakedLevelWeight(-1.0,s,e);
  if (wm2+wm1 > 0.0) {
    let lod = noiseMip(96.0/81.0);
    let t = textureSampleLevel(bakedOctavesLo,inlineNoiseSampler,p/81.0,lod);
    accLog += wm2*t.r+wm1*t.g;
    if (lod > 0.0) {
      let second = textureSampleLevel(octaveSecondLo,inlineNoiseSampler,p/81.0,lod);
      let variance = max(second-t*t,vec4f(0.0))*min(lod,1.0);
      let weights = vec4f(wm2,wm1,0.0,0.0);
      accVariance += dot(variance,weights*weights);
    }
  }
  let w0 = bakedLevelWeight(0.0,s,e); let w1 = bakedLevelWeight(1.0,s,e);
  if (w0+w1 > 0.0) {
    let lod = noiseMip(128.0/27.0);
    let t = textureSampleLevel(bakedOctavesMid,inlineNoiseSampler,p/27.0,lod);
    accLog += w0*t.r+w1*t.g;
    if (lod > 0.0) {
      let second = textureSampleLevel(octaveSecondMid,inlineNoiseSampler,p/27.0,lod);
      let variance = max(second-t*t,vec4f(0.0))*min(lod,1.0);
      let weights = vec4f(w0,w1,0.0,0.0);
      accVariance += dot(variance,weights*weights);
    }
  }
  let w2 = bakedLevelWeight(2.0,s,e); let w3 = bakedLevelWeight(3.0,s,e);
  if (w2+w3 > 0.0) {
    let lod = noiseMip(128.0/3.0);
    let t = textureSampleLevel(bakedOctavesHi,inlineNoiseSampler,p/3.0,lod);
    accLog += w2*t.r+w3*t.g;
    if (lod > 0.0) {
      let second = textureSampleLevel(octaveSecondHi,inlineNoiseSampler,p/3.0,lod);
      let variance = max(second-t*t,vec4f(0.0))*min(lod,1.0);
      let weights = vec4f(w2,w3,0.0,0.0);
      accVariance += dot(variance,weights*weights);
    }
  }
  let w4 = bakedLevelWeight(4.0,s,e); let w5 = bakedLevelWeight(5.0,s,e);
  if (w4+w5 > 0.0) {
    let lod = noiseMip(96.0*9.0);
    let t = textureSampleLevel(bakedOctavesLo,inlineNoiseSampler,p*9.0,lod);
    accLog += w4*t.b+w5*t.a;
    if (lod > 0.0) {
      let second = textureSampleLevel(octaveSecondLo,inlineNoiseSampler,p*9.0,lod);
      let variance = max(second-t*t,vec4f(0.0))*min(lod,1.0);
      let weights = vec4f(0.0,0.0,w4,w5);
      accVariance += dot(variance,weights*weights);
    }
  }
  let w6 = bakedLevelWeight(6.0,s,e);
  if (w6 > 0.0) {
    let lod = noiseMip(128.0*27.0);
    let t = textureSampleLevel(bakedOctavesMid,inlineNoiseSampler,p*27.0,lod);
    accLog += w6*t.b;
    if (lod > 0.0) {
      let second = textureSampleLevel(octaveSecondMid,inlineNoiseSampler,p*27.0,lod);
      let variance = max(second-t*t,vec4f(0.0))*min(lod,1.0);
      let weights = vec4f(0.0,0.0,w6,0.0);
      accVariance += dot(variance,weights*weights);
    }
  }
  if (accVariance > 0.0) {
    // Match the low-frequency mean after the convex contrast transform.
    // Logistic-normal moment approximation prevents log-mip Jensen darkening.
    let spread = sqrt(1.0+0.39269908*contrast*contrast*accVariance);
    let v = max(accLog,log(1e-6))*contrast/spread;
    return spread*(max(v,0.0)+log(1.0+exp(-abs(v))));
  }
  let v = max(accLog,log(1e-6))*contrast;
  return max(v,0.0)+log(1.0+exp(-abs(v)));
}
fn npgsEffectiveRadius(r: f32, inner: f32, outer: f32) -> f32 {
  let x = clamp((r-inner)/max(outer-inner,1e-6),0.0,1.0);
  let curve = max(1.0,(outer-inner)/10.0);
  if (abs(curve-1.0) < 1e-5) { return x; }
  return clamp((-1.0+sqrt(max(0.0,1.0+4.0*curve*curve*x
    -4.0*x*curve)))/(2.0*curve-2.0),0.0,1.0);
}
fn npgsSpiralIntegral(r: f32, spin: f32) -> f32 {
  let u = sqrt(max(r,1e-6));
  let k3 = spin*0.70710678;
  if (abs(k3) < 0.001*u*u*u) {
    let invU = 1.0/u;
    let eps3 = k3*invU*invU*invU;
    return -16.9705627*invU
      *(1.0-0.25*eps3+0.142857*eps3*eps3);
  }
  let k = sign(k3)*pow(abs(k3),0.33333333);
  let logTerm = (r-k*u+k*k)/max((u+k)*(u+k),1e-9);
  return (5.6568542/k)*(0.5*log(max(logTerm,1e-9))
    +1.7320508*(atan2(2.0*u-k,1.7320508*k)-1.5707963));
}
fn npgsSeamedBodyNoise(r: f32, z: f32, theta: f32,
                       outer: f32, noiseLevel: f32,
                       levelMut: f32, contrastMut: f32,
                       materialTime: f32) -> f32 {
  let rotR = r+materialTime/12.0;
  let angularScale = 0.02*pow(outer,0.7);
  var result = npgsDiskNoise(
    vec3f(0.1*rotR,0.1*z,angularScale*theta),
    noiseLevel+2.0-levelMut,noiseLevel+4.0-levelMut,
    80.0-contrastMut);
  let seam = theta+NPGS_PI;
  if (seam < 0.1*NPGS_PI) {
    let wrapped = theta+2.0*NPGS_PI;
    let other = npgsDiskNoise(
      vec3f(0.1*rotR,0.1*z,angularScale*wrapped),
      noiseLevel+2.0-levelMut,noiseLevel+4.0-levelMut,
      80.0-contrastMut);
    result = mix(other,result,clamp(seam/(0.1*NPGS_PI),0.0,1.0));
  }
  return result;
}
fn npgsSeamedOuterWave(r: f32, z: f32, theta: f32,
                       outer: f32, noiseLevel: f32,
                       levelMut: f32, contrastMut: f32,
                       materialTime: f32) -> f32 {
  let radialTime = r*4.65114e-6-materialTime/30.0;
  let angularScale = 0.02*pow(outer,0.7);
  var result = npgsDiskNoise(
    vec3f(0.1*(radialTime-0.08*outer*theta),0.1*z,
          angularScale*theta),
    noiseLevel+2.0-levelMut,noiseLevel+3.0-levelMut,
    80.0-contrastMut);
  let seam = theta+NPGS_PI;
  if (seam < 0.1*NPGS_PI) {
    let wrapped = theta+2.0*NPGS_PI;
    let other = npgsDiskNoise(
      vec3f(0.1*(radialTime-0.08*outer*wrapped),0.1*z,
            angularScale*wrapped),
      noiseLevel+2.0-levelMut,noiseLevel+3.0-levelMut,
      80.0-contrastMut);
    result = mix(other,result,clamp(seam/(0.1*NPGS_PI),0.0,1.0));
  }
  return result;
}
fn inlineTemperature(r: f32) -> f32 {
  let x = max(r/U.diskIn,1.0001);
  return I.tempK*pow(x,-0.75)
    *pow(max(1.0-sqrt(0.97/x),0.0),0.25)*2.0;
}
fn inlineTransferFactor(r: f32, full: f32) -> f32 {
  // Reissner-Nordstrom-form lapse proxy; q = 0 adds an exact zero.
  let grav = sqrt(max(1.0-2.0/r+U.q2/(r*r),0.001))/max(I.camLapse,1e-5);
  let doppler = full/max(grav,1e-5);
  return mix(1.0,doppler,I.beam)*mix(1.0,grav,I.grav);
}
fn npgsAccumulate(h: ptr<function,Hits>, sampleRgb: vec3f,
                  sampleAlpha: f32, stepLength: f32) {
  let stepRgb = max(sampleRgb,vec3f(0.0))*stepLength;
  let stepAlpha = max(sampleAlpha,0.0)*stepLength;
  let remaining = clamp((*h).inlineTrans.r,0.0,1.0);
  // Integrate the scalar source weight across the step analytically, then
  // evaluate the chromatic transfer at its equivalent optical position.
  let analyticStart = log(max(remaining,1e-30));
  let opticalGreen = 1.6*stepAlpha;
  var averageGreen = 1.0-0.5*opticalGreen+opticalGreen*opticalGreen/6.0;
  if (opticalGreen > 0.001) { averageGreen=(1.0-exp(-opticalGreen))/opticalGreen; }
  let effectiveLog = analyticStart+log(max(averageGreen,1e-30))/1.6;
  let attenuation = materialSpectral(effectiveLog);
  let weighted = stepRgb*attenuation;
  let denominator = weighted.r+weighted.g+weighted.b;
  if (denominator > 1e-7) {
    let middle = attenuation.g;
    let sumRgb = (stepRgb.r+stepRgb.g+stepRgb.b)*middle;
    var contribution = sumRgb*weighted/denominator;
    let contributionSum = max(
      contribution.r+contribution.g+contribution.b,1e-7);
    let chroma = max(3.0*contribution/contributionSum,vec3f(1e-6));
    contribution *= sqrt(chroma);
    (*h).inlineRadiance += contribution;
  }
  // Transmission is carried through its logarithm.
  (*h).inlineTrans = materialSpectral(analyticStart-stepAlpha);
  if ((*h).inlineTrans.r<0.01) { (*h).tauStop = 1u; }
}

fn inlineMaterialStep(h: ptr<function,Hits>, x: vec3f,
                      localDir: vec3f, stepLength: f32) {
  if ((*h).tauStop != 0u || U.hr <= 1e-5) { return; }
  bucketCross(h,distance(U.camPos,x));
  let worldR = ksr(x,U.a*U.a);
  if (worldR <= U.diskIn || worldR >= U.diskOut) { return; }

  // Normalize Astra's user-selected extent into the reference disk's 25-unit
  // material domain. This preserves the reference feature count and its
  // default 0.75 + 0.40(r-3) volumetric thickness at any outer-radius setting.
  let referenceScale = NPGS_REFERENCE_OUTER/max(U.diskOut,1e-5);
  let r = worldR*referenceScale;
  let rho = length(x.xy)*referenceScale;
  let z = x.z*referenceScale;
  let inner = U.diskIn*referenceScale;
  let outer = NPGS_REFERENCE_OUTER;
  let thicknessScale = U.hr/0.055;
  let thin = NPGS_REFERENCE_THIN*thicknessScale;
  let hopper = NPGS_REFERENCE_HOPPER*thicknessScale;
  let geometricThin = thin+max(0.0,(rho-3.0)*hopper);
  let innerCloudRadius = (r-inner)/min(outer-inner,12.0);
  let innerCloudBound = max(geometricThin,thin)
    *max(0.0,1.0-5.0*innerCloudRadius*innerCloudRadius);
  let effective = npgsEffectiveRadius(r,inner,outer);
  let densityShape = npgsShape(effective,0.9,1.5);
  if (densityShape <= 1e-6) { return; }

  let phi = kerrSchildPhi(x,worldR,U.a);
  // Post-dip samples are imaged at extreme compression near the critical
  // curve — that regime extends well outside the photon sphere at high
  // spin. Shift the entire procedural octave window coarser there so the
  // base medium AND the noise-perturbed disk-edge cutoff stay band-limited;
  // sub-pixel jitter cannot integrate static cross-pixel decorrelation, so
  // the fix has to happen at the source field.
  let ringNoiseLod = 1.0-smoothstep(9.0,18.0,rayRingPath);
  let noiseLevel = max(0.0,2.0-0.6*geometricThin)
    -2.2*(1.0-ringNoiseLod);
  let logTheta = npgsWrapAngle(phi+2.0*log(max(r,1e-6)));
  let viewDistance = distance(U.camPos,x);
  noiseLogFootprint = -32.0;
  if (viewDistance > I.filterDistance) {
    let filterWeight = smoothstep(I.filterDistance,I.filterDistance+I.filterWidth,viewDistance);
    noiseLogFootprint = log2(max(viewDistance*rayConeAngle*referenceScale*filterWeight,1e-9));
  }
  let thickBase = 0.4+0.6*clamp(geometricThin-0.5,0.0,2.5)/2.5;
  var thicknessModulation = 1.0;
  if (thickBase!=1.0) {
    let thicknessNoise = npgsDiskNoise(
      vec3f(1.5*logTheta,r+I.materialTime/12.0,0.0),
      noiseLevel-0.7,noiseLevel+1.3,80.0);
    thicknessModulation = thickBase+(1.0-thickBase)*npgsSoftSaturate(thicknessNoise);
  }
  let perturbedThickness = max(1e-6,geometricThin*densityShape*thicknessModulation);
  if (abs(z) >= max(perturbedThickness,innerCloudBound)) { return; }

  noiseLogFootprint -= 3.3219281;
  let spiral = npgsSpiralIntegral(r,0.5*U.a);
  let inflowTheta = npgsWrapAngle(phi-spiral);
  let levelMut = 0.91*log(1.0+(0.06/0.91)
    *max(0.0,min(1000.0,r)-10.0));
  let contrastMut = 80.0*log(1.0+0.006
    *max(0.0,min(1000000.0,r)-10.0));

  var sampleValue = 0.0;
  var density = densityShape;
  if (abs(z) < perturbedThickness) {
    sampleValue = npgsSeamedBodyNoise(
      r,z,inflowTheta,outer,noiseLevel,levelMut,contrastMut,I.materialTime);
    if (r > max(0.15379*outer,0.15379*64.0)) {
      let outerWave = npgsSeamedOuterWave(
        r,z,logTheta,outer,noiseLevel,levelMut,contrastMut,I.materialTime);
      let waveBlend = 0.5+0.5*max(-1.0,
        1.0-exp(-0.15*(100.0*r/max(outer,64.0)-20.0)));
      sampleValue *= mix(1.0,clamp(1.05*outerWave-0.5,0.0,3.0),
                         waveBlend);
    }
    let vertical = max(0.0,1.0-abs(z)/perturbedThickness);
    density *= 0.7*vertical*density;
  }

  var sampleRgb = vec3f(sampleValue*density*1.4);
  var sampleAlpha = sampleValue*density*density/0.3;
  if (abs(z) < perturbedThickness) {
    let relativeHeight = clamp(abs(z)/perturbedThickness,0.0,1.0);
    sampleRgb *= max(0.0,0.2+2.0*sqrt(relativeHeight*relativeHeight+0.001));
  }

  // The separately rotating inner cloud is a real second volumetric component,
  // not a painted layer. It survives where the main spiral body thins out.
  if (abs(z) < innerCloudBound) {
    let innerOmega = 1.0/(pow(max(3.0,inner),1.5)+0.5*U.a);
    let timePhase = innerOmega*I.materialTime;
    let innerTheta = npgsWrapAngle(phi-0.666666*timePhase);
    let dustIntensity = max(1.0-pow(z/max(geometricThin
      *max(1.0-5.0*innerCloudRadius*innerCloudRadius,0.0001),1e-6),2.0),0.0);
    if (dustIntensity > 0.0) {
      let angular = 1.5*fract((1.5*innerTheta+timePhase)
        /(2.0*NPGS_PI))*2.0*NPGS_PI;
      let dust = npgsDiskNoise(vec3f(angular,r,z),0.0,6.0,80.0)
        *dustIntensity;
      let edgeOn = sqrt(max(0.0,1.0001-localDir.z*localDir.z));
      sampleRgb += vec3f(0.02*dust*edgeOn);
      sampleAlpha += 0.004*dust*edgeOn;
    }
  }

  let shift = chordShift;
  let temperature = chordTemperature;
  let visionTemperature = temperature*shift;
  let viewFactor = mix(0.2+0.8*abs(localDir.z),1.0,
                       clamp(geometricThin-0.8,0.2,1.0));
  var brightness = (0.05*min(outer/1000.0,1000.0/outer)
    +0.55/exp(5.0*effective)*viewFactor)
    *pow(max(temperature/max(I.tempK,1e-5),1e-5),1.0);
  sampleRgb *= brightness*bb(visionTemperature)
    *min(pow(shift,4.0),1.0)
    *min(1.0,1.3*(outer-r)/max(outer-inner,1e-6));
  sampleAlpha *= 0.125;

  let dilutionOuter = mix(min(outer,25.0),outer,
    smoothstep(6.0,max(0.05*outer,12.0),r));
  let thinBoost = 5.0/max(thin+0.5*hopper*dilutionOuter,0.2);
  let thickBoost = 100.0/max(dilutionOuter,1e-4);
  let boost = max(thinBoost,thickBoost);
  sampleRgb *= boost;
  sampleAlpha *= boost;

  let innerBrighten = mix(3.0,2.0,
    clamp((outer-50.0)/50.0,0.0,1.0));
  var innerRatio = 1.0-clamp(6.0*(r-inner)
    /max(outer-inner,1e-6),0.0,1.0);
  innerRatio *= innerRatio;
  sampleRgb *= NPGS_TO_ASTRA_RADIANCE*I.bright
    *(1.0+innerBrighten*innerRatio);
  sampleAlpha *= NPGS_TO_ASTRA_OPACITY*0.5
    *(1.0+(1.0+innerBrighten)*innerRatio);

  if (ringNoiseLod > 0.0) {
    // The debris layer itself is composited between the depth buckets
    // (bucketCross) as the march crosses them; the medium needs no
    // reciprocal suppression or reconstructed particle cells. What the smoke
    // does need is the same author: the co-moving stream field that decides
    // which debris clusters exist makes the smoke dustier inside those lanes
    // (more extinction, less emission) and cleaner between them, so unresolved
    // far matter keeps the granular lane texture the near field established.
    // No term here depends on observer distance — nothing can sweep a shell
    // or ring through the disk as the camera moves.
    let particleRadius = length(x.xy);
    let particlePhi = atan2(x.y,x.x);
    let rateScale = 0.70710678*pow(U.diskOut/25.0,1.5);
    let localOmega = keplerOmega(max(particleRadius,1e-6));
    let localDebrisOmega = -rateScale*localOmega;
    let debrisPivot = -rateScale*I.pivotOmega;
    let sourceAngle = particlePhi-I.debrisPhase
      -(localDebrisOmega-debrisPivot)*I.materialTime;
    let streamWeight = chordStreamWeight;
    // Strand-anisotropic columnar crust: high radial frequency with long
    // tangential coherence, fetched once at a fixed texture height (integer
    // angular multiplier, seam-free at the atan2 wrap). Differentially
    // sheared ring strands are what the reference shows as near-solid flow
    // lines; the fine channel breaks each strand into grain without
    // severing it.
    let crustPosition = vec3f(
      0.80*particleRadius,
      sourceAngle/(2.0*NPGS_PI)+0.55*log(max(particleRadius,1.0)),
      0.37);
    // Footprint-driven LOD: one pixel spans ever more source space with
    // distance and lensing compression; sampling the crust at its matching
    // mip lets the thresholded strand pattern converge to its mean tone
    // instead of aliasing into sand across the far disk and arcs.
    let sampleFootprint = distance(U.camPos,x)*I.pixelAngle;
    let crustLod = clamp(log2(max(sampleFootprint*51.2,1.0)),0.0,
      f32(textureNumLevels(inlineNoiseTex)-1u));
    let crustField = textureSampleLevel(
      inlineNoiseTex,inlineNoiseSampler,crustPosition,crustLod);
    let strand = crustField.y;
    let crust = clamp(0.80*strand+0.20*crustField.w,0.0,1.0);
    // Grain reaches everywhere (soft floor); real darkening and haze
    // thinning start only outside the luminous inner sheet, and the dark
    // phase grows from minority strands at mid radii to majority crust far
    // out — the reference keeps a glowing sheet under the grain until the
    // outer body.
    let emberZone = 0.30+0.70*smoothstep(0.12,0.36,effective);
    let darkZone = smoothstep(0.16,0.42,effective);
    let outerness = smoothstep(0.35,0.85,effective);
    // The dark particulate phase lives in the same thin equatorial sheet as
    // the raster debris. Grazing rays then cross one strand layer instead of
    // integrating many clump columns into murk, and the flared smoke above
    // remains haze.
    let sheet = 1.0-smoothstep(0.42,0.85,
      abs(z)/max(perturbedThickness,1e-5));
    // Samples taken after the ray has dipped near the photon sphere image
    // at far-beyond-Nyquist compression: fade the strand/grain modulation
    // there so the ring shows the smooth base medium instead of speckle.
    // Foreground material is sampled before the dip and keeps full texture.
    let ringLod = ringNoiseLod;
    var clumpDark = smoothstep(mix(0.44,0.29,outerness),
      mix(0.56,0.41,outerness),crust);
    if (crustLod > 0.5 && I.crustStrength > 0.0) {
      let moments = textureSampleLevel(crustMoments,inlineNoiseSampler,crustPosition,crustLod).xy;
      let variance = max(0.0,moments.y-moments.x*moments.x);
      let threshold = mix(0.50,0.35,outerness);
      let zScore = (moments.x-threshold)/sqrt(max(variance+0.00072,1e-6));
      let coverage = 0.5+0.5*sign(zScore)*sqrt(1.0-exp(-0.63661977*zScore*zScore));
      clumpDark = mix(clumpDark,coverage,
        clamp(I.crustStrength*smoothstep(0.5,2.5,crustLod),0.0,1.0));
    }
    let grain = clamp(0.55*crustField.x+0.45*crustField.z,0.0,1.0);
    // Strand AUTHORSHIP, not modulation: multiplying the strongly patterned
    // silky base field by strands still reads as silk. Inside the ember
    // sheet the base pattern is divided out at matched scale and the
    // strand/grain field becomes the luminance structure itself — dark
    // strand bodies against bright thin cracks, broken by grain — which is
    // what the reference shows as dense, near-solid flow lines. The base
    // field keeps authoring the luminous inner sheet and the off-sheet
    // haze; deep debris lanes press authorship harder.
    let authorship = darkZone*sheet*ringLod
      *(0.72+0.20*streamWeight);
    let crackPattern = 1.0-clumpDark;
    var strandLum = mix(0.10,1.55,crackPattern)*(0.55+0.45*grain);
    strandLum *= 1.0+0.18*smoothstep(0.55,0.95,effective);
    let carrier = sampleRgb/max(sampleValue,0.12);
    sampleRgb = mix(sampleRgb,carrier*strandLum*0.80,authorship);
    sampleAlpha *= mix(1.0,mix(0.75,3.40,clumpDark),authorship);
    // Non-authored phases keep a granular stipple of the same field so no
    // region of the medium reverts to silk.
    let grainZone = emberZone*(0.45+0.55*sheet)*ringLod*(1.0-authorship);
    sampleRgb *= mix(1.0,mix(0.62,1.42,grain),grainZone);
    sampleAlpha *= mix(1.0,mix(1.20,0.86,grain),grainZone);
    // Off-sheet haze thins in the ember zone so the disk reads as a compact
    // granular sheet rather than a fat torus of smoke. The retention target
    // is the live "Debris haze" knob: 1 keeps the full B haze around the
    // debris, lower values thin it harder.
    sampleRgb *= mix(1.0,I.hazeKeep,darkZone*(1.0-sheet));
  }
  if (ringNoiseLod <= 0.0) {
    let darkZone = smoothstep(0.16,0.42,effective);
    let sheet = 1.0-smoothstep(0.42,0.85,abs(z)/max(perturbedThickness,1e-5));
    sampleRgb *= mix(1.0,I.hazeKeep,darkZone*(1.0-sheet));
  }
  if (U.smokeOpacity > 1.0) { sampleAlpha *= U.smokeOpacity; }
  // A sample with neither emission nor opacity leaves the transfer state
  // (and the rock layers' medium depth span) untouched.
  if (sampleAlpha<=0.0 && max(sampleRgb.r,max(sampleRgb.g,sampleRgb.b))<=0.0) { return; }
  // The depth span of the medium along this ray places the next frame's
  // rock buckets (bucketInfoOut layer 0).
  let d = distance(U.camPos,x);
  volumeDepthMin = min(volumeDepthMin,d);
  volumeDepthMax = max(volumeDepthMax,d);
  if (TEMPORAL_REFRESH) {
    // Scattering point: the visibility-weighted mean position of the medium,
    // the world anchor of the history reprojection (written in writeOut).
    let opacity = max(sampleAlpha*stepLength,0.0);
    let weight = clamp((*h).inlineTrans.r,0.0,1.0)
      *(1.0-exp(-opacity));
    let radius = max(length(x.xy),1e-6);
    scatteringPointSum += weight*vec3f(x.xy/radius,x.z);
    scatteringRadiusSum += weight*radius;
    scatteringPointWeight += weight;
  }
  npgsAccumulate(h,sampleRgb,sampleAlpha,stepLength);
}
fn inlineMarchChord(h: ptr<function,Hits>, x0: vec3f, x1: vec3f,
                    Er: f32, Lz: f32, lc: f32,
                    phase: ptr<function,f32>) {
  if ((*h).tauStop != 0u || U.hr <= 1e-5) { return; }
  let referenceScale = NPGS_REFERENCE_OUTER/max(U.diskOut,1e-5);
  let thicknessScale = U.hr/0.055;
  let maxReferenceHalf = NPGS_REFERENCE_THIN*thicknessScale
    +NPGS_REFERENCE_HOPPER*thicknessScale*NPGS_REFERENCE_OUTER+2.0;
  let maxWorldHalf = maxReferenceHalf/referenceScale;
  if ((x0.z > maxWorldHalf && x1.z > maxWorldHalf)
      || (x0.z < -maxWorldHalf && x1.z < -maxWorldHalf)) { return; }
  // Local flare bound: the global slab test above uses the widest possible
  // disk, but most grazing chords sit in the empty wedge far above the
  // local sheet. The beta density shape peaks at exactly 1, so the local
  // geometric flare (plus margin) bounds every perturbed thickness and the
  // inner cloud alike.
  let rhoRefMax = max(length(x0.xy),length(x1.xy))*referenceScale;
  let localFlare = (NPGS_REFERENCE_THIN
    +max(0.0,(rhoRefMax-3.0)*NPGS_REFERENCE_HOPPER))*thicknessScale;
  let localBound = (max(localFlare,NPGS_REFERENCE_THIN*thicknessScale)
    *1.06+0.4)/referenceScale;
  if ((x0.z > localBound && x1.z > localBound)
      || (x0.z < -localBound && x1.z < -localBound)) { return; }
  let chord = x1-x0;
  let chordLength = length(chord);
  if (chordLength <= 1e-7) { return; }
  let xy = chord.xy;
  let closest = clamp(-dot(x0.xy,xy)/max(dot(xy,xy),1e-9),0.0,1.0);
  if (length(x0.xy+closest*xy) > U.diskOut*1.10) { return; }
  // Inner-cavity cull: r_BL <= |x| always and |x| is convex along the
  // linear chord, so both endpoints inside diskIn keep every point in the
  // cavity where the material is exactly zero. Shadow-adjacent rays were
  // burning full substep loops there for nothing.
  if (max(dot(x0,x0),dot(x1,x1)) < U.diskIn*U.diskIn*0.9025) { return; }

  // Constant-coordinate-time Kerr–Schild spatial proper length, evaluated at
  // the chord midpoint exactly as the reference does for each geodesic step.
  let mid = 0.5*(x0+x1);
  let r = ksr(mid,U.a*U.a);
  let r2 = r*r;
  let denominator = r2*r2+U.a*U.a*mid.z*mid.z+1e-9;
  let metricF = (2.0*r-U.q2)*r2/denominator;
  let q = r2+U.a*U.a;
  let principal = vec3f(
    (r*mid.x+U.a*mid.y)/q,
    (r*mid.y-U.a*mid.x)/q,
    mid.z/r);
  let properWorld = sqrt(max(dot(chord,chord)
    +metricF*pow(dot(principal,chord),2.0),1e-9));
  let totalDistance = properWorld*referenceScale;
  let localDir = normalize(chord);
  // One broad stream fetch per chord (see the private declarations): the
  // field's texel pitch is several substeps wide, so the chord midpoint
  // represents every sample in it.
  let midRadius = length(mid.xy);
  let midPhi = atan2(mid.y,mid.x);
  let rateScale = 0.70710678*pow(U.diskOut/25.0,1.5);
  let localOmega = keplerOmega(max(midRadius,1e-6));
  let midSourceAngle = midPhi-I.debrisPhase
    -(-rateScale*localOmega-(-rateScale*I.pivotOmega))*I.materialTime;
  let streamPosition = vec3f(
    0.075*midRadius,
    midSourceAngle/(2.0*NPGS_PI)+0.11*log(max(midRadius,1.0)),
    0.35*mid.z);
  let chordFootprint = distance(U.camPos,mid)*I.pixelAngle;
  let streamLod = clamp(log2(max(chordFootprint*4.76,1.0)),0.0,
    f32(textureNumLevels(inlineNoiseTex)-1u));
  let streamField = textureSampleLevel(
    inlineNoiseTex,inlineNoiseSampler,streamPosition,streamLod);
  let streamRaw = clamp(0.52*streamField.x+0.30*streamField.y
    +0.18*streamField.z,0.0,1.0);
  chordStreamWeight = smoothstep(0.30,0.72,streamRaw);
  let midWorldR = ksr(mid,U.a*U.a);
  chordShift = clamp(inlineTransferFactor(
    midWorldR,kerrGAt(midWorldR,Er,Lz,lc)),0.03,32.0);
  chordTemperature = inlineTemperature(midWorldR);

  // Adaptive quadrature: heavily veiled samples and far-from-camera chords
  // contribute little per unit length, so the step stretches there (up to
  // ~3x). The per-ray phase jitter plus temporal accumulation hide the
  // coarser quadrature; optical depth stays correct because the true step
  // length is what enters the accumulator.
  let farBoost = 1.35*smoothstep(5.0,15.0,distance(U.camPos,x0));
  if (!stablePhaseChosen) {
    stablePhaseChosen = true;
    let farWeight = smoothstep(I.stableDistance,I.stableDistance+I.stableWidth,
      distance(U.camPos,x0));
    (*phase) = mix((*phase),stableRayPhase,farWeight);
  }
  var traveled = 0.0;
  for (var sampleIndex = 0u; sampleIndex < 192u; sampleIndex++) {
    if (traveled >= totalDistance || (*h).tauStop != 0u) { break; }
    let veil = smoothstep(0.60,0.15,(*h).inlineTrans.r);
    let materialStep = 0.17*I.materialScale
      *(1.0+1.2*veil+farBoost);
    let advance = (*phase)*materialStep;
    let next = min(totalDistance,traveled+advance);
    if (next >= totalDistance-1e-7) {
      (*phase) = max(0.0,(*phase)
        -(totalDistance-traveled)/materialStep);
      traveled = totalDistance;
      break;
    }
    traveled = next;
    (*phase) = 1.0;
    inlineMaterialStep(h,mix(x0,x1,traveled/totalDistance),
                       localDir,materialStep);
  }
}
`;

/* The envelope of the medium for the rock passes (wgsl/debris.ts): the same
   density shape and funnel, so that rocks occupy the volume the smoke
   does. */
export const DEBRIS_ENVELOPE_W = /* wgsl */ `fn debrisDensityShape(radius: f32) -> f32 {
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
  // Match the NPGS carrier's 0.75 + 0.40(r-3) reference flare and its radial
  // density collapse so debris occupies the same envelope as the smoke.
  let referenceScale = 25.0/max(U.disk.y,1e-5);
  let referenceRadius = radius*referenceScale;
  let thicknessScale = U.disk.z/0.055;
  let thin = 0.75*thicknessScale;
  let hopper = 0.40*thicknessScale;
  let geometricThin = thin+max(0.0,(referenceRadius-3.0)*hopper);
  return max(0.008,geometricThin*densityShape/referenceScale);
}`;
