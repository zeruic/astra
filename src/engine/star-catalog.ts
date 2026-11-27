import { STAR_CATALOG_BUILD_W, STAR_CATALOG_MIP_W } from './wgsl/star-catalog';

/** Linear stellar radiance; every catalogue source contributes at every mip.

    One cube per sky region (8 regions × 6 faces = 48 layers). The composite
    samples it at the pixel's lensed footprint to add the integrated light of
    stars too small to resolve, so the total must not depend on the level. */
export class StarCatalog {
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
  readonly sampler: GPUSampler;
  private readonly size: number;
  private readonly mipCount: number;
  /** Fixed-point RGB energy per texel, then per-region totals and star counts. */
  private words: GPUBuffer;
  private uniform: GPUBuffer;
  private group: GPUBindGroup;
  private collect: GPUComputePipeline;
  private resolve: GPUComputePipeline;
  private mip: GPUComputePipeline;
  private mipGroups: GPUBindGroup[] = [];
  private density = -1;
  private builds = 0;

  constructor(private device: GPUDevice) {
    // 512² faces need a 151 MB accumulation buffer, above the default 128 MiB
    // binding limit; use 256² where the device does not offer that much.
    this.size = device.limits.maxStorageBufferBindingSize >= 512 * 512 * 48 * 3 * 4 + 128
      ? 512
      : 256;
    this.mipCount = Math.log2(this.size) + 1;
    const edge = this.size;
    this.texture = device.createTexture({
      label: 'integrated star radiance',
      size: [edge, edge, 48],
      format: 'rgba16float',
      mipLevelCount: this.mipCount,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING
        | GPUTextureUsage.COPY_SRC,
    });
    this.view = this.texture.createView({ dimension: 'cube-array' });
    this.sampler = device.createSampler({
      minFilter: 'linear',
      magFilter: 'linear',
      mipmapFilter: 'linear',
    });
    this.words = device.createBuffer({
      size: edge * edge * 48 * 3 * 4 + 128,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.uniform = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const compute = GPUShaderStage.COMPUTE;
    const layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: compute, buffer: { type: 'uniform' } },
      { binding: 1, visibility: compute, buffer: { type: 'storage' } },
      {
        binding: 2,
        visibility: compute,
        storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' },
      },
    ] });
    const module = device.createShaderModule({ code: STAR_CATALOG_BUILD_W });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    this.collect = device.createComputePipeline({
      layout: pipelineLayout,
      compute: { module, entryPoint: 'collect' },
    });
    this.resolve = device.createComputePipeline({
      layout: pipelineLayout,
      compute: { module, entryPoint: 'resolve' },
    });
    const view = (level: number) => this.texture.createView({
      dimension: '2d-array',
      baseMipLevel: level,
      mipLevelCount: 1,
    });
    this.group = device.createBindGroup({ layout, entries: [
      { binding: 0, resource: { buffer: this.uniform } },
      { binding: 1, resource: { buffer: this.words } },
      { binding: 2, resource: view(0) },
    ] });
    const mipLayout = device.createBindGroupLayout({ entries: [
      {
        binding: 0,
        visibility: compute,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' },
      },
      {
        binding: 1,
        visibility: compute,
        storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' },
      },
    ] });
    this.mip = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [mipLayout] }),
      compute: {
        module: device.createShaderModule({ code: STAR_CATALOG_MIP_W }),
        entryPoint: 'main',
      },
    });
    for (let level = 1; level < this.mipCount; level++) {
      this.mipGroups.push(device.createBindGroup({ layout: mipLayout, entries: [
        { binding: 0, resource: view(level - 1) },
        { binding: 1, resource: view(level) },
      ] }));
    }
  }

  /** Rebuild only when the star density changed: deposit every selected
      star's flux, convert the sums to radiance, then average down the mips. */
  update(enc: GPUCommandEncoder, density: number,
    stamp: (name: string) => GPUComputePassTimestampWrites | undefined) {
    if (this.density === density) return;
    this.device.queue.writeBuffer(this.uniform, 0, new Float32Array([density, this.size, 0, 0]));
    enc.clearBuffer(this.words);
    // One invocation per cell of the 130³ star lattice, for each of the 8 regions.
    let pass = enc.beginComputePass({ timestampWrites: stamp('star-catalogue-build') });
    pass.setPipeline(this.collect);
    pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(Math.ceil(2197000 / 64), 8);
    pass.end();
    pass = enc.beginComputePass({ timestampWrites: stamp('star-catalogue-resolve') });
    pass.setPipeline(this.resolve);
    pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(this.size / 8, this.size / 8, 48);
    pass.end();
    pass = enc.beginComputePass({ timestampWrites: stamp('star-catalogue-mips') });
    pass.setPipeline(this.mip);
    for (let level = 1; level < this.mipCount; level++) {
      pass.setBindGroup(0, this.mipGroups[level - 1]);
      pass.dispatchWorkgroups(
        Math.ceil((this.size >> level) / 8), Math.ceil((this.size >> level) / 8), 48);
    }
    pass.end();
    this.density = density;
    this.builds++;
  }

  report() {
    return {
      ready: this.density >= 0,
      density: this.density,
      builds: this.builds,
      resolution: this.size,
      bytes: this.words.size + 48 * ((this.size * this.size * 4 - 1) / 3) * 8,
      representation: 'linear-radiance',
    };
  }

  /** Validation: sum every mip level's flux per region on the GPU and compare
      it with the totals the build recorded, so a star lost or counted twice
      at some level shows up as a relative error. */
  async audit() {
    const device = this.device;
    const count = this.mipCount;
    const sums = device.createBuffer({
      size: count * 256 + 128,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const read = device.createBuffer({
      size: sums.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        entryPoint: 'main',
        module: device.createShaderModule({ code: `
      @group(0) @binding(0) var light: texture_2d_array<f32>;
      @group(0) @binding(1) var<storage,read_write> sums: array<atomic<u32>>;
      // Per region (four words): fixed-point flux (radiance × solid angle)
      // and the count of non-finite or out-of-range texels.
      @compute @workgroup_size(8,8)
      fn main(@builtin(global_invocation_id) id: vec3u) {
        let n = textureDimensions(light);
        if (any(id.xy>=n) || id.z>=48u) { return; }
        let v = textureLoad(light,id.xy,i32(id.z),0);
        let k = (id.z/6u)*4u;
        if (!all(v>=vec4f(0.0)) || !all(v<vec4f(65504.0))) {
          atomicAdd(&sums[k+3u],1u);
          return;
        }
        let e = vec3u(round(v.rgb*v.a*(4.0/f32(n.x*n.y))*4294967296.0));
        if (e.x>0u) { atomicAdd(&sums[k],e.x); }
        if (e.y>0u) { atomicAdd(&sums[k+1u],e.y); }
        if (e.z>0u) { atomicAdd(&sums[k+2u],e.z); }
      }` }),
      },
    });
    const enc = device.createCommandEncoder();
    for (let level = 0; level < count; level++) {
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        {
          binding: 0,
          resource: this.texture.createView({
            dimension: '2d-array',
            baseMipLevel: level,
            mipLevelCount: 1,
          }),
        },
        { binding: 1, resource: { buffer: sums, offset: level * 256, size: 128 } },
      ] });
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(
        Math.ceil((this.size >> level) / 8), Math.ceil((this.size >> level) / 8), 48);
      pass.end();
    }
    enc.copyBufferToBuffer(this.words, this.size * this.size * 48 * 3 * 4, sums, count * 256, 128);
    enc.copyBufferToBuffer(sums, 0, read, 0, sums.size);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(read.getMappedRange());
    const expected = Array.from({ length: 8 }, (_, region) => Array.from(
      words.subarray(count * 64 + region * 4, count * 64 + region * 4 + 3),
      (word) => word / 4294967296,
    ));
    const starCounts = Array.from({ length: 8 }, (_, region) => words[count * 64 + region * 4 + 3]);
    let errors = 0, maxRelativeError = 0;
    const levels = Array.from({ length: count }, (_, level) => ({
      level,
      flux: Array.from({ length: 8 }, (_, region) => {
        errors += words[level * 64 + region * 4 + 3];
        return Array.from(
          words.subarray(level * 64 + region * 4, level * 64 + region * 4 + 3),
          (word, channel) => {
            const flux = word / 4294967296;
            maxRelativeError = Math.max(
              maxRelativeError,
              Math.abs(flux - expected[region][channel])
                / Math.max(expected[region][channel], 1e-12),
            );
            return flux;
          },
        );
      }),
    }));
    read.unmap();
    read.destroy();
    sums.destroy();
    return { ...this.report(), expected, starCounts, levels, errors, maxRelativeError };
  }

  dispose() {
    this.texture.destroy();
    this.words.destroy();
    this.uniform.destroy();
  }
}
