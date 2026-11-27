const MIP_W = /* wgsl */ `
@group(0) @binding(0) var source: texture_3d<f32>;
@group(0) @binding(1) var mipOut: texture_storage_3d<rgba16float,write>;
@compute @workgroup_size(4,4,4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let dst = textureDimensions(mipOut);
  if (any(id >= dst)) { return; }
  let src = textureDimensions(source);
  // Include every source texel, including the 3 -> 1 level of a 96³ chain.
  let lo = id*src/dst;
  let hi = (id+vec3u(1))*src/dst;
  var sum = vec4f(0.0);
  for (var z = lo.z; z < hi.z; z++) {
    for (var y = lo.y; y < hi.y; y++) {
      for (var x = lo.x; x < hi.x; x++) {
        let value = textureLoad(source,vec3i(i32(x),i32(y),i32(z)),0);
        sum += value;
      }
    }
  }
  let span = hi-lo;
  textureStore(mipOut,id,sum/f32(span.x*span.y*span.z));
}`;

const MOMENTS_W = /* wgsl */ `
@group(0) @binding(0) var source: texture_3d<f32>;
@group(0) @binding(1) var mipOut: texture_storage_3d<rgba16float,write>;
@compute @workgroup_size(4,4,4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(mipOut))) { return; }
  let v = textureLoad(source,vec3i(id),0);
  let crust = 0.8*v.y+0.2*v.w;
  textureStore(mipOut,id,vec4f(crust,crust*crust,0.0,0.0));
}`;

/** Shared mip generator. Each dispatch binds disjoint one-level views, so
 * WebGPU can validate the read/write subresources without hidden aliasing. */
export class VolumeMips {
  private layout: GPUBindGroupLayout;
  private mip: GPUComputePipeline;
  private moments: GPUComputePipeline;
  private squared: GPUComputePipeline;

  constructor(private device: GPUDevice) {
    this.layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { viewDimension: '3d' } },
      {
        binding: 1,
        visibility: GPUShaderStage.COMPUTE,
        storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
      },
    ] });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const pipeline = (code: string) => device.createComputePipeline({
      layout,
      compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    });
    this.mip = pipeline(MIP_W);
    this.moments = pipeline(MOMENTS_W);
    // The same pass storing every channel's square instead of the crust moments.
    this.squared = pipeline(MOMENTS_W.replace('vec4f(crust,crust*crust,0.0,0.0)', 'v*v'));
  }

  private dispatch(enc: GPUCommandEncoder, pipeline: GPUComputePipeline,
    src: GPUTexture, srcLevel: number, dst: GPUTexture, dstLevel: number) {
    const view = (tex: GPUTexture, level: number) =>
      tex.createView({ dimension: '3d', baseMipLevel: level, mipLevelCount: 1 });
    const bg = this.device.createBindGroup({ layout: this.layout, entries: [
      { binding: 0, resource: view(src, srcLevel) },
      { binding: 1, resource: view(dst, dstLevel) },
    ] });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(...[dst.width, dst.height, dst.depthOrArrayLayers]
      .map((size) => Math.ceil(Math.max(1, size >> dstLevel) / 4)) as [number, number, number]);
    pass.end();
  }

  /** Box-filter every level of `texture` from the one above it. */
  generate(enc: GPUCommandEncoder, texture: GPUTexture) {
    for (let level = 1; level < texture.mipLevelCount; level++) {
      this.dispatch(enc, this.mip, texture, level - 1, texture, level);
    }
  }

  /** A mipped texture of first and second moments, so a filtered fetch at any
      level also gives the variance under the filter footprint. By default the
      moments of the crust field (crustMoments in the march); `squared` stores
      every channel's square instead (the baked octaves' octaveSecond…). */
  crustMoments(enc: GPUCommandEncoder, noise: GPUTexture, squared = false) {
    const texture = this.device.createTexture({
      size: [noise.width, noise.height, noise.depthOrArrayLayers],
      dimension: '3d',
      format: 'rgba16float',
      mipLevelCount: noise.mipLevelCount,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.dispatch(enc, squared ? this.squared : this.moments, noise, 0, texture, 0);
    this.generate(enc, texture);
    return texture;
  }
}
