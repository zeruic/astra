import { BUCKET_COMPOSE_W } from './wgsl/debris-depth';

/** Render targets the rock layers read and write; the layered ones have one
    array layer per depth bucket (near, within the disk, far). */
export interface DebrisDepthTargets {
  /** Rock radiance and coverage per layer. */
  colors: GPUTexture;
  /** Coverage-weighted rock distance per layer. */
  distances: GPUTexture;
  /** Medium radiance and transmittance in front of each layer. */
  prefix: GPUTexture;
  /** The whole medium. */
  total: GPUTexture;
  /** Escape-direction field, for the sky behind everything. */
  ray: GPUTexture;
  /** Bucket metadata written by the march: depth span, sky LOD, capture, coverage. */
  metadata: GPUTexture;
  /** The composed HDR frame. */
  output: GPUTexture;
}

/** Rocks in three depth layers, composed with the medium in front of each.

    Every rock is rasterized into all three layers and a fragment keeps only
    its own layer, so each layer can be veiled by exactly the medium the march
    measured in front of it (see wgsl/debris-depth.ts). This class owns the
    per-layer raster uniforms and the compose pass. */
export class DebrisDepth {
  private uniforms: GPUBuffer[];
  private composeUniform: GPUBuffer;
  renderGroups: GPUBindGroup[] = [];
  colorViews: GPUTextureView[] = [];
  distanceViews: GPUTextureView[] = [];
  private composeLayout: GPUBindGroupLayout;
  private composePipeline: GPUComputePipeline;
  private composeGroup!: GPUBindGroup;
  private width = 1;
  private height = 1;

  constructor(private device: GPUDevice) {
    const compute = GPUShaderStage.COMPUTE;
    const uniformBuffer = (size: number) => device.createBuffer({
      size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniforms = [uniformBuffer(160), uniformBuffer(160), uniformBuffer(160)];
    this.composeUniform = uniformBuffer(16);
    const tex = (binding: number, array = false, uint = false): GPUBindGroupLayoutEntry => ({
      binding,
      visibility: compute,
      texture: { sampleType: uint ? 'uint' : 'float', viewDimension: array ? '2d-array' : '2d' },
    });
    const out = (binding: number, format: GPUTextureFormat): GPUBindGroupLayoutEntry => ({
      binding,
      visibility: compute,
      storageTexture: { access: 'write-only', format },
    });
    this.composeLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: compute, buffer: { type: 'uniform' } },
      tex(1), tex(2, true), tex(3, true), tex(4, true), tex(5, false, true), tex(6, true, true),
      { binding: 7, visibility: compute, texture: { sampleType: 'float', viewDimension: 'cube' } },
      { binding: 8, visibility: compute, sampler: { type: 'filtering' } },
      out(9, 'rgba16float'),
    ] });
    this.composePipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.composeLayout] }),
      compute: { module: device.createShaderModule({ code: BUCKET_COMPOSE_W }), entryPoint: 'main' },
    });
  }

  /** (Re)create every view and bind group for new targets. Each layer's raster
      group is the shared rock group with that layer's own uniform buffer. */
  bind(targets: DebrisDepthTargets, rasterLayout: GPUBindGroupLayout,
    rasterEntries: GPUBindGroupEntry[], sky: GPUTextureView, sampler: GPUSampler) {
    this.width = targets.output.width;
    this.height = targets.output.height;
    const view = (texture: GPUTexture, array = false) =>
      texture.createView({ dimension: array ? '2d-array' : '2d' });
    this.colorViews = [0, 1, 2].map((baseArrayLayer) => targets.colors.createView({
      dimension: '2d',
      baseArrayLayer,
      arrayLayerCount: 1,
    }));
    this.distanceViews = [0, 1, 2].map((baseArrayLayer) => targets.distances.createView({
      dimension: '2d',
      baseArrayLayer,
      arrayLayerCount: 1,
    }));
    this.renderGroups = this.uniforms.map((uniform) => this.device.createBindGroup({
      layout: rasterLayout,
      entries: rasterEntries.map((entry) =>
        entry.binding === 0 ? { binding: 0, resource: { buffer: uniform } } : entry),
    }));
    const textureEntry = (binding: number, texture: GPUTexture, array = false) =>
      ({ binding, resource: view(texture, array) });
    this.composeGroup = this.device.createBindGroup({ layout: this.composeLayout, entries: [
      { binding: 0, resource: { buffer: this.composeUniform } },
      textureEntry(1, targets.total),
      textureEntry(2, targets.prefix, true),
      textureEntry(3, targets.colors, true),
      textureEntry(4, targets.distances, true),
      textureEntry(5, targets.ray),
      textureEntry(6, targets.metadata, true),
      { binding: 7, resource: sky },
      { binding: 8, resource: sampler },
      textureEntry(9, targets.output),
    ] });
  }

  /** One copy of the rock uniforms per layer, differing only in slot 33,
      the layer index the fragment shader keeps. */
  writeRasterUniforms(data: Float32Array) {
    for (let i = 0; i < 3; i++) {
      const copy = data.slice(0, 40);
      copy[33] = i;
      this.device.queue.writeBuffer(this.uniforms[i], 0, copy);
    }
  }

  /** Interleave the three rock layers with the medium and the sky. `distance`
      and `horizon` decide which rocks a captured ray can still see. */
  compose(encoder: GPUCommandEncoder, distance: number, horizon: number,
    stamp?: GPUComputePassTimestampWrites) {
    this.device.queue.writeBuffer(this.composeUniform, 0, new Float32Array([distance, horizon]));
    const pass = encoder.beginComputePass({ timestampWrites: stamp });
    pass.setPipeline(this.composePipeline);
    pass.setBindGroup(0, this.composeGroup);
    pass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8));
    pass.end();
  }

  dispose() {
    this.uniforms.forEach((buffer) => buffer.destroy());
    this.composeUniform.destroy();
  }
}
