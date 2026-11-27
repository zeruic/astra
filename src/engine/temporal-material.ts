import { MATERIAL_REPROJECT_W } from './wgsl/material-reproject';

/** The targets of the reprojection: last frame's medium (`previous…`), this
    frame's march (`current…`) and the reprojected output (`warped…`). The
    prefixes are the medium in front of each rock layer (debris-depth.ts). */
export interface TemporalTextures {
  previousFront: GPUTexture;
  previousPoint: GPUTexture;
  currentFront: GPUTexture;
  currentPoint: GPUTexture;
  currentPrefix: GPUTexture;
  warpedFront: GPUTexture;
  warpedPoint: GPUTexture;
  warpedPrefix: GPUTexture;
  currentRay: GPUTexture;
  previousRay: GPUTexture;
}

/** World-space reprojection of the medium history (wgsl/material-reproject.ts).

    Every pixel the temporal march did not refresh takes last frame's medium
    from where its scattering point was; critical rays and pixels whose
    history does not fit are appended to the repair queue. Also owns the
    class counters that the validation hook `historyCounts` reads. */
export class TemporalMaterial {
  readonly layout: GPUBindGroupLayout;
  /** Compiled asynchronously; null until ready, and `run` does nothing until then. */
  pipeline: GPUComputePipeline | null = null;
  private uniform: GPUBuffer;
  readonly counters: GPUBuffer;
  private group: GPUBindGroup | null = null;
  private boundQueue: GPUBuffer | null = null;
  private boundPoint: GPUTexture | null = null;

  constructor(private device: GPUDevice, onError: (error: unknown) => void) {
    const compute = GPUShaderStage.COMPUTE;
    this.layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: compute, buffer: { type: 'uniform' } },
      ...[1, 4].map((binding) => ({
        binding,
        visibility: compute,
        texture: { sampleType: 'float' as const },
      })),
      ...[3, 6].map((binding) => ({
        binding,
        visibility: compute,
        texture: { sampleType: 'unfilterable-float' as const },
      })),
      ...[7, 16].map((binding) => ({
        binding,
        visibility: compute,
        texture: { sampleType: 'uint' as const },
      })),
      {
        binding: 8,
        visibility: compute,
        storageTexture: { access: 'write-only', format: 'rgba16float' },
      },
      {
        binding: 10,
        visibility: compute,
        storageTexture: { access: 'write-only', format: 'rgba32float' },
      },
      { binding: 11, visibility: compute, sampler: { type: 'filtering' } },
      ...[12, 13].map((binding) => ({
        binding,
        visibility: compute,
        buffer: { type: 'storage' as const },
      })),
      {
        binding: 17,
        visibility: compute,
        texture: { sampleType: 'float', viewDimension: '2d-array' },
      },
      {
        binding: 18,
        visibility: compute,
        storageTexture: {
          access: 'write-only', format: 'rgba16float', viewDimension: '2d-array',
        },
      },
    ] });
    this.uniform = device.createBuffer({
      size: 144,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.counters = device.createBuffer({
      size: 224,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    void device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout] }),
      compute: {
        module: device.createShaderModule({ code: MATERIAL_REPROJECT_W }),
        entryPoint: 'main',
      },
    }).then((pipeline) => {
      this.pipeline = pipeline;
    }, onError);
  }

  /** Reproject the medium and its layer prefixes into the warped targets and
      queue the rejected pixels. Returns false while the pipeline is still
      compiling. */
  run(encoder: GPUCommandEncoder, input: {
    textures: TemporalTextures;
    queue: GPUBuffer;
    sampler: GPUSampler;
    uniform: ArrayBuffer;
    stamp: () => GPUComputePassTimestampWrites | undefined;
  }) {
    const textures = input.textures;
    if (!this.pipeline) return false;
    if (this.boundQueue !== input.queue || this.boundPoint !== textures.currentPoint
      || !this.group) {
      const tex = (binding: number, texture: GPUTexture, array = false) =>
        ({ binding, resource: texture.createView({ dimension: array ? '2d-array' : '2d' }) });
      const entries: GPUBindGroupEntry[] = [
        { binding: 0, resource: { buffer: this.uniform } },
        tex(1, textures.previousFront),
        tex(3, textures.previousPoint),
        tex(4, textures.currentFront),
        tex(6, textures.currentPoint),
        tex(7, textures.currentRay),
        tex(8, textures.warpedFront),
        tex(10, textures.warpedPoint),
        { binding: 11, resource: input.sampler },
        { binding: 12, resource: { buffer: input.queue } },
        { binding: 13, resource: { buffer: this.counters } },
        tex(16, textures.previousRay),
        tex(17, textures.currentPrefix, true),
        tex(18, textures.warpedPrefix, true),
      ];
      this.group = this.device.createBindGroup({ layout: this.layout, entries });
      this.boundQueue = input.queue;
      this.boundPoint = textures.currentPoint;
    }
    this.device.queue.writeBuffer(this.uniform, 0, input.uniform);
    const pass = encoder.beginComputePass({ timestampWrites: input.stamp() });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(
      Math.ceil(textures.currentFront.width / 8),
      Math.ceil(textures.currentFront.height / 8),
    );
    pass.end();
    return true;
  }

  resetCounters() {
    this.device.queue.writeBuffer(this.counters, 0, new Uint32Array(56));
  }

  /** Validation: read the counters back. Words 0–2 count fresh, reprojected
      and sky pixels, 3–15 rejections by reason (12: not finite, 13: a
      critical ray), 16–23 the unrefreshed pixels by critical-ray reason
      (0: none), and 24–55 the rejections again, split by geometry anchors
      (24 + reason) and the rest (40 + reason). */
  async counts() {
    const buffer = this.device.createBuffer({
      size: 224,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.counters, 0, buffer, 0, 224);
    this.device.queue.submit([enc.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const words = Array.from(new Uint32Array(buffer.getMappedRange()));
    buffer.unmap();
    buffer.destroy();
    return {
      fresh: words[0],
      reprojected: words[1],
      sky: words[2],
      repaired: words.slice(3, 16).reduce((a, b) => a + b, 0),
      reasons: words.slice(3, 16),
      criticalReasons: words.slice(16, 24),
      geometryReasons: words.slice(27, 40),
      otherReasons: words.slice(43, 56),
    };
  }

  dispose() {
    this.uniform.destroy();
    this.counters.destroy();
    this.pipeline = null;
    this.group = null;
  }
}
