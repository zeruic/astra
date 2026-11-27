import type { Vec4 } from './observer';
import { starProjection } from './star-projection';

/** One frame's inputs to the stable star field, all owned by the renderer. */
interface StableStarFieldInput {
  /** Changes whenever the reference field must be re-traced (height, distance, size…). */
  key: string;
  referenceGeometry: Float32Array;
  referenceAxes: readonly Vec4[];
  geometry: Float32Array;
  material: Float32Array;
  /** Current yaw minus the reference yaw: the symmetry rotation between the two. */
  yaw: number;
  /** The view is the reference view up to that rotation; skip interpolation. */
  direct: boolean;
  /** Take the freshly traced field as the new reference instead of reprojecting. */
  adopt?: boolean;
  target: GPUTexture;
  rawRay: GPUTexture;
  layout: GPUBindGroupLayout;
  entries: GPUBindGroupEntry[];
  build: GPUComputePipeline;
  reuse: GPUComputePipeline;
  stamp: (name: string) => GPUComputePassTimestampWrites | undefined;
}

/** Star directions that stay consistent under motion.

    A reference field of escape directions is traced for a centred camera at
    the current height and distance, then mapped to the actual view every
    frame by the exact observer-frame pullback. The reference never receives
    resampled history, preventing cumulative blur. */
export class StableStarField {
  readonly layout: GPUBindGroupLayout;
  private reference: GPUTexture | null = null;
  private referenceGeometry: GPUBuffer;
  private currentGeometry: GPUBuffer;
  private material: GPUBuffer;
  private projection: GPUBuffer;
  private referenceGroup: GPUBindGroup | null = null;
  private currentGroup: GPUBindGroup | null = null;
  private sampleGroup: GPUBindGroup | null = null;
  private entries: GPUBindGroupEntry[] | null = null;
  private target: GPUTexture | null = null;
  private key = '';
  private builds = 0;
  private axes: readonly Vec4[] = [];
  private adoptions = 0;
  private adopted = false;

  constructor(private device: GPUDevice) {
    const uniformBuffer = (size: number) => device.createBuffer({
      size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.referenceGeometry = uniformBuffer(192);
    this.currentGeometry = uniformBuffer(192);
    this.material = uniformBuffer(96);
    this.projection = uniformBuffer(64);
    this.layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'uint' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ] });
  }

  /** The march's geometry uniform with trace mode, disk height, jitter, the
      topology overlays, ring glow and width, CTC tint and smoke opacity pinned
      to fixed values: the reference is not keyed on them, so they must not
      change what it traces. */
  private geometry(input: Float32Array) {
    const g = input.slice();
    g[25] = 0;
    g[26] = .055;
    g[29] = g[30] = 0;
    for (const i of [34, 35, 36, 37, 38, 40]) g[i] = 0;
    g[39] = .02;
    g[44] = 1;
    return g;
  }

  /** Rebuild the reference when its key changed (or adopt a fresh full trace),
      then map it onto the current view into `input.target`. */
  run(encoder: GPUCommandEncoder, input: StableStarFieldInput) {
    const width = input.target.width;
    const height = input.target.height;
    if (this.reference?.width !== width || this.reference?.height !== height) {
      this.release();
      this.reference = this.device.createTexture({
        label: 'centered star reference',
        size: [width, height],
        format: 'rg32uint',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING
          | GPUTextureUsage.COPY_DST,
      });
    }
    if (!this.referenceGroup || this.entries !== input.entries || this.target !== input.target) {
      // The march's bind group with this pass's geometry, ray output and
      // material swapped in, plus the raw current rays for the reveal test.
      const group = (reference: boolean) => this.device.createBindGroup({
        layout: input.layout,
        entries: input.entries.map((entry) => {
          if (entry.binding === 0) {
            const buffer = reference ? this.referenceGeometry : this.currentGeometry;
            return { binding: 0, resource: { buffer } };
          }
          if (entry.binding === 4) {
            const output = reference ? this.reference! : input.target;
            return { binding: 4, resource: output.createView() };
          }
          if (entry.binding === 11) return { binding: 11, resource: { buffer: this.material } };
          if (entry.binding === 27) return { binding: 27, resource: input.rawRay.createView() };
          return entry;
        }),
      });
      this.referenceGroup = group(true);
      this.currentGroup = group(false);
      this.sampleGroup = this.device.createBindGroup({
        layout: this.layout,
        entries: [
          { binding: 0, resource: this.reference!.createView() },
          { binding: 1, resource: { buffer: this.projection } },
        ],
      });
      this.entries = input.entries;
      this.target = input.target;
    }
    // A centered full-refresh zoom already traced every current ray. Adopt
    // that fresh field, never resampled history, and keep its observer frame
    // after zoom stops. This avoids both a second trace and a reference jump.
    if (input.adopt) {
      encoder.copyTextureToTexture(
        { texture: input.target }, { texture: this.reference! }, [width, height]);
      this.key = input.key;
      this.axes = input.referenceAxes;
      this.adoptions++;
      this.adopted = true;
      return;
    }
    this.device.queue.writeBuffer(this.material, 0, input.material);
    if (this.key !== input.key) {
      this.device.queue.writeBuffer(
        this.referenceGeometry, 0, this.geometry(input.referenceGeometry));
      const pass = encoder.beginComputePass({ timestampWrites: input.stamp('star-reference') });
      pass.setPipeline(input.build);
      pass.setBindGroup(0, this.referenceGroup);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
      pass.end();
      this.key = input.key;
      this.axes = input.referenceAxes;
      this.builds++;
      this.adopted = false;
    }
    const matrix = starProjection(this.axes, input.geometry, input.yaw);
    // Free .w slots of the projection rows: the direct-rotation switch, the
    // reveal test after an adopted zoom, then tan(fov/2) and the aspect.
    matrix[3] = input.direct ? 1 : 0;
    matrix[7] = this.adopted ? 1 : 0;
    matrix[14] = input.referenceGeometry[3];
    matrix[15] = input.referenceGeometry[27] / input.referenceGeometry[28];
    this.device.queue.writeBuffer(this.projection, 0, matrix);
    this.device.queue.writeBuffer(this.currentGeometry, 0, this.geometry(input.geometry));
    const pass = encoder.beginComputePass({ timestampWrites: input.stamp('star-reprojection') });
    pass.setPipeline(input.reuse);
    pass.setBindGroup(0, this.currentGroup!);
    pass.setBindGroup(1, this.sampleGroup!);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    pass.end();
  }

  report() {
    return {
      bytes: this.reference ? this.reference.width * this.reference.height * 8 : 0,
      builds: this.builds,
      adoptions: this.adoptions,
      ready: !!this.key,
    };
  }

  release() {
    this.reference?.destroy();
    this.reference = null;
    this.referenceGroup = this.currentGroup = this.sampleGroup = null;
    this.entries = null;
    this.target = null;
    this.key = '';
    this.axes = [];
    this.adopted = false;
  }

  dispose() {
    this.release();
    this.referenceGeometry.destroy();
    this.currentGeometry.destroy();
    this.material.destroy();
    this.projection.destroy();
  }
}
