import type { Vec4 } from './observer';

/** Pull current local directions into the reference observer's rest frame.

    Entry (i, j) of the 3×3 block contracts reference axis i with current
    frame axis j, after turning the current axis by the yaw offset about the
    symmetry axis. Entries 12 and 13 carry that yaw's cosine and sine, which
    the shader uses to turn the stored escape directions the same way. */
export function starProjection(
  referenceAxes: readonly Vec4[],
  geometry: Float32Array,
  yaw: number,
) {
  const cosYaw = Math.cos(yaw);
  const sinYaw = Math.sin(yaw);
  const matrix = new Float32Array(16);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      // The current frame's axes start at geometry[8], one vec4 each.
      const axis = 8 + 4 * j;
      const old = referenceAxes[i];
      matrix[4 * i + j] = old[0] * geometry[axis]
        + old[1] * (cosYaw * geometry[axis + 1] + sinYaw * geometry[axis + 2])
        + old[2] * (-sinYaw * geometry[axis + 1] + cosYaw * geometry[axis + 2])
        + old[3] * geometry[axis + 3];
    }
  }
  matrix[12] = cosYaw;
  matrix[13] = sinYaw;
  return matrix;
}
