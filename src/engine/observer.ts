/* Physical camera frames in ingoing Cartesian Kerr-Schild coordinates.
   The realtime shaders receive lowered frame vectors so each screen sample
   can form one covector without solving a second null-cone quadratic.

   Convention: signature (-,+,+,+), spin along +z, and a local pinhole
   direction n points from the observer toward the source.  The corresponding
   future-directed photon received by the observer is

       p_mu = u_mu - n^i e_(i)mu,

   normalized by -p_mu u^mu = 1.  Production integrates that state backward
   with negative affine parameter in the physical +a spacetime. */

export type Vec3 = readonly [number, number, number];
export type Vec4 = readonly [number, number, number, number];

export interface CameraAxes {
  right: Vec3;
  up: Vec3;
  forward: Vec3;
}

export interface ObserverResiduals {
  timelike: number;
  restOrthogonality: number;
  spatialOrthonormality: number;
  max: number;
}

export interface StaticObserverFrame {
  lapse: number;
  contravariant: {
    observer: Vec4;
    right: Vec4;
    up: Vec4;
    forward: Vec4;
  };
  covariant: {
    observer: Vec4;
    right: Vec4;
    up: Vec4;
    forward: Vec4;
  };
  residuals: ObserverResiduals;
  uploadedF32Residuals: ObserverResiduals;
}

type MutableVec4 = [number, number, number, number];
type Metric4 = Float64Array;

const dot3 = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

export const kerrSchildRadius = (position: Vec3, spin: number) => {
  const [x, y, z] = position;
  const a2 = spin * spin;
  const b = x * x + y * y + z * z - a2;
  const r2 = 0.5 * (b + Math.sqrt(b * b + 4 * a2 * z * z));
  return Math.sqrt(Math.max(r2, Number.MIN_VALUE));
};

/** Kerr-Newman Kerr-Schild scalar f = (2r − q²) r² / (r⁴ + a² z²); q = 0 is
    the pure-Kerr 2r³/(r⁴ + a²z²) bit for bit. */
const kerrSchildScalar = (r: number, a2: number, z: number, charge: number) => {
  const r2 = r * r;
  return (2 * r - charge * charge) * r2 / (r2 * r2 + a2 * z * z);
};

/** Covariant g_mu,nu = eta_mu,nu + f l_mu l_nu, row-major. */
export const kerrSchildMetric = (position: Vec3, spin: number, charge = 0): Metric4 => {
  const [x, y, z] = position;
  const r = kerrSchildRadius(position, spin);
  const r2 = r * r;
  const a2 = spin * spin;
  const q = r2 + a2;
  const l: Vec4 = [
    1,
    (r * x + spin * y) / q,
    (r * y - spin * x) / q,
    z / r,
  ];
  const f = kerrSchildScalar(r, a2, z, charge);
  const metric = new Float64Array(16);
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 4; column++) {
      const flat = row * 4 + column;
      metric[flat] = (row === column ? (row === 0 ? -1 : 1) : 0)
        + f * l[row]! * l[column]!;
    }
  }
  return metric;
};

/** Analytic inverse g^mu,nu = eta^mu,nu - f l^mu l^nu, row-major. */
export const kerrSchildInverseMetric = (position: Vec3, spin: number, charge = 0): Metric4 => {
  const [x, y, z] = position;
  const r = kerrSchildRadius(position, spin);
  const r2 = r * r;
  const a2 = spin * spin;
  const q = r2 + a2;
  const l: Vec4 = [
    -1,
    (r * x + spin * y) / q,
    (r * y - spin * x) / q,
    z / r,
  ];
  const f = kerrSchildScalar(r, a2, z, charge);
  const inverse = new Float64Array(16);
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 4; column++) {
      const flat = row * 4 + column;
      inverse[flat] = (row === column ? (row === 0 ? -1 : 1) : 0)
        - f * l[row]! * l[column]!;
    }
  }
  return inverse;
};

const metricDot = (metric: Metric4, a: Vec4, b: Vec4) => {
  let sum = 0;
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 4; column++) {
      sum += a[row]! * metric[row * 4 + column]! * b[column]!;
    }
  }
  return sum;
};

const lower = (metric: Metric4, vector: Vec4): Vec4 => {
  const out: MutableVec4 = [0, 0, 0, 0];
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 4; column++) {
      out[row] += metric[row * 4 + column]! * vector[column]!;
    }
  }
  return out;
};

const raise = (inverseMetric: Metric4, covector: Vec4): Vec4 => {
  const out: MutableVec4 = [0, 0, 0, 0];
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 4; column++) {
      out[row] += inverseMetric[row * 4 + column]! * covector[column]!;
    }
  }
  return out;
};

const addScaled = (target: MutableVec4, source: Vec4, scale: number) => {
  for (let component = 0; component < 4; component++) {
    target[component] += scale * source[component]!;
  }
};

const spatialSeed = (seed: Vec3): MutableVec4 => [0, seed[0], seed[1], seed[2]];

/** Reorthogonalized metric Gram-Schmidt in the observer rest space. */
const orthonormalizeSpatial = (
  metric: Metric4,
  observer: Vec4,
  seed: Vec3,
  previous: readonly Vec4[],
): Vec4 => {
  const vector = spatialSeed(seed);
  // Two passes keep the frame near machine precision even for strongly
  // shifted Kerr-Schild coordinates and near-polar camera axes.
  for (let pass = 0; pass < 2; pass++) {
    addScaled(vector, observer, metricDot(metric, observer, vector));
    for (const basis of previous) {
      addScaled(vector, basis, -metricDot(metric, basis, vector));
    }
  }
  const length2 = metricDot(metric, vector, vector);
  if (!(length2 > 1e-24) || !Number.isFinite(length2)) {
    throw new Error('Camera seed is degenerate in the static observer rest space.');
  }
  const inverseLength = 1 / Math.sqrt(length2);
  for (let component = 0; component < 4; component++) vector[component] *= inverseLength;
  const spatial: Vec3 = [vector[1], vector[2], vector[3]];
  if (dot3(spatial, seed) < 0) {
    for (let component = 0; component < 4; component++) vector[component] *= -1;
  }
  return vector;
};

const frameResiduals = (
  metric: Metric4,
  observer: Vec4,
  axes: readonly [Vec4, Vec4, Vec4],
): ObserverResiduals => {
  const timelike = Math.abs(metricDot(metric, observer, observer) + 1);
  let restOrthogonality = 0;
  let spatialOrthonormality = 0;
  for (let i = 0; i < axes.length; i++) {
    restOrthogonality = Math.max(
      restOrthogonality,
      Math.abs(metricDot(metric, observer, axes[i]!)),
    );
    for (let j = 0; j < axes.length; j++) {
      spatialOrthonormality = Math.max(
        spatialOrthonormality,
        Math.abs(metricDot(metric, axes[i]!, axes[j]!) - (i === j ? 1 : 0)),
      );
    }
  }
  return {
    timelike,
    restOrthogonality,
    spatialOrthonormality,
    max: Math.max(timelike, restOrthogonality, spatialOrthonormality),
  };
};

const f32Vec4 = (value: Vec4): Vec4 => [
  Math.fround(value[0]), Math.fround(value[1]), Math.fround(value[2]), Math.fround(value[3]),
];

export const buildStaticObserverFrame = (
  position: Vec3,
  spin: number,
  axes: CameraAxes,
  charge = 0,
): StaticObserverFrame => {
  const metric = kerrSchildMetric(position, spin, charge);
  const minusGtt = -metric[0]!;
  if (!(minusGtt > 0) || !Number.isFinite(minusGtt)) {
    throw new Error('A coordinate-static camera is undefined inside the Kerr ergoregion.');
  }
  const lapse = Math.sqrt(minusGtt);
  const observer: Vec4 = [1 / lapse, 0, 0, 0];
  const right = orthonormalizeSpatial(metric, observer, axes.right, []);
  const up = orthonormalizeSpatial(metric, observer, axes.up, [right]);
  let forward = orthonormalizeSpatial(metric, observer, axes.forward, [right, up]);

  // The renderer's camera convention is R x U = -F.  Preserve that sign
  // after metric projection so yaw wrap and near-polar frames cannot mirror.
  const handedness = dot3(
    cross3([right[1], right[2], right[3]], [up[1], up[2], up[3]]),
    [forward[1], forward[2], forward[3]],
  );
  if (handedness > 0) forward = forward.map((component) => -component) as MutableVec4;

  const covariant = {
    observer: lower(metric, observer),
    right: lower(metric, right),
    up: lower(metric, up),
    forward: lower(metric, forward),
  };
  const residuals = frameResiduals(metric, observer, [right, up, forward]);

  const uploadedPosition: Vec3 = [
    Math.fround(position[0]), Math.fround(position[1]), Math.fround(position[2]),
  ];
  const uploadedSpin = Math.fround(spin);
  const uploadedCharge = Math.fround(charge);
  const uploadedMetric = kerrSchildMetric(uploadedPosition, uploadedSpin, uploadedCharge);
  const uploadedInverseMetric = kerrSchildInverseMetric(uploadedPosition, uploadedSpin, uploadedCharge);
  const uploadedCovectors = [
    f32Vec4(covariant.observer), f32Vec4(covariant.right),
    f32Vec4(covariant.up), f32Vec4(covariant.forward),
  ] as const;
  const uploadedObserver = raise(uploadedInverseMetric, uploadedCovectors[0]);
  const uploadedAxes: [Vec4, Vec4, Vec4] = [
    raise(uploadedInverseMetric, uploadedCovectors[1]),
    raise(uploadedInverseMetric, uploadedCovectors[2]),
    raise(uploadedInverseMetric, uploadedCovectors[3]),
  ];
  return {
    lapse,
    contravariant: { observer, right, up, forward },
    covariant,
    residuals,
    uploadedF32Residuals: frameResiduals(uploadedMetric, uploadedObserver, uploadedAxes),
  };
};

export const receivedPhotonCovector = (
  frame: StaticObserverFrame,
  localDirection: Vec3,
): Vec4 => {
  const length = Math.hypot(...localDirection);
  if (!(length > 0) || !Number.isFinite(length)) throw new Error('Photon direction must be finite.');
  const n: Vec3 = [
    localDirection[0] / length,
    localDirection[1] / length,
    localDirection[2] / length,
  ];
  const { observer, right, up, forward } = frame.covariant;
  return observer.map((component, index) => component
    - n[0] * right[index]!
    - n[1] * up[index]!
    - n[2] * forward[index]!) as MutableVec4;
};
