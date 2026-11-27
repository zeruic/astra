import { MINIFIED_STARS_W, STAR_CATALOG_BUILD_W, STAR_CATALOG_MIP_W } from './wgsl/star-catalog';

/** Development-only photometry fixture using the production bake and filter.

    Puts one or two stars' worth of flux into a 2×2 texel block at the centre
    of the +z face of a small catalogue cube, resolves and mips it with the
    production shaders, then renders the composite's integrated-starlight
    filter over a range of pixel footprints, anisotropies and sub-pixel
    phases. Integrating the rendered radiance over solid angle must give back
    the flux that went in, at every footprint. */
export async function validateStarFilter(device: GPUDevice) {
  // faceSize: cube face edge in texels; width: rendered image edge in pixels.
  const faceSize = 64, width = 256, levels = 7, scale = 4294967296, flux = 1e-4;
  const texture = device.createTexture({
    size: [faceSize, faceSize, 6],
    format: 'rgba16float',
    mipLevelCount: levels,
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });
  const words = device.createBuffer({
    size: faceSize * faceSize * 6 * 3 * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const buildUniform = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buildUniform, 0, new Float32Array([0, faceSize, 0, 0]));
  const build = device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code: STAR_CATALOG_BUILD_W }),
      entryPoint: 'resolve',
    },
  });
  const mip = device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code: STAR_CATALOG_MIP_W }),
      entryPoint: 'main',
    },
  });
  const view = (level: number) => texture.createView({
    dimension: '2d-array',
    baseMipLevel: level,
    mipLevelCount: 1,
  });
  const group = device.createBindGroup({ layout: build.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: buildUniform } },
    { binding: 1, resource: { buffer: words } },
    { binding: 2, resource: view(0) },
  ] });
  const mips = Array.from({ length: levels - 1 }, (_, level) => device.createBindGroup({
    layout: mip.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: view(level) },
      { binding: 1, resource: view(level + 1) },
    ],
  }));
  const out = device.createTexture({
    size: [width, width],
    format: 'rgba32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const read = device.createBuffer({
    size: width * width * 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const filterUniform = device.createBuffer({
    size: 48,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  // A camera looking down +z: starC0.xy is the view's extent on the tangent
  // plane, starC0.zw the sub-pixel phase.
  const module = device.createShaderModule({ code: `
    struct CU { starC0: vec4f, starC1: vec4f, starC2: vec4f }
    @group(0) @binding(4) var<uniform> C: CU;
    ${MINIFIED_STARS_W}
    @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
      return vec4f(vec2f(f32((i<<1u)&2u),f32(i&2u))*2.0-vec2f(1.0),0.0,1.0);
    }
    @fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
      let pixel = C.starC0.xy/${width}.0;
      let xy = (p.xy-vec2f(${width / 2}.0)+C.starC0.zw)*pixel;
      let v = vec3f(xy,1.0);
      let lengthV = length(v);
      let direction = v/lengthV;
      let dx = (vec3f(pixel.x,0.0,0.0)-direction*direction.x*pixel.x)/lengthV;
      let dy = (vec3f(0.0,pixel.y,0.0)-direction*direction.y*pixel.y)/lengthV;
      return vec4f(integratedStars(direction,dx,dy,0u),1.0);
    }` });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba32float' }] },
    primitive: { topology: 'triangle-list' },
  });
  const sampler = device.createSampler({
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
  });
  const sample = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
    { binding: 4, resource: { buffer: filterUniform } },
    { binding: 5, resource: texture.createView({ dimension: 'cube-array' }) },
    { binding: 6, resource: sampler },
  ] });
  const rows = [];
  try {
    for (const sources of [1, 2]) {
      const energy = new Uint32Array(faceSize * faceSize * 6 * 3);
      for (let y = 31; y <= 32; y++) {
        for (let x = 31; x <= 32; x++) {
          for (let channel = 0; channel < 3; channel++) {
            energy[((4 * faceSize + y) * faceSize + x) * 3 + channel] =
              Math.round(flux * sources * .25 * [1, .5, .25][channel] * scale);
          }
        }
      }
      device.queue.writeBuffer(words, 0, energy);
      const enc = device.createCommandEncoder();
      let pass = enc.beginComputePass();
      pass.setPipeline(build);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(faceSize / 8, faceSize / 8, 6);
      pass.end();
      pass = enc.beginComputePass();
      pass.setPipeline(mip);
      for (let level = 1; level < levels; level++) {
        pass.setBindGroup(0, mips[level - 1]);
        pass.dispatchWorkgroups(
          Math.ceil((faceSize >> level) / 8), Math.ceil((faceSize >> level) / 8), 6);
      }
      pass.end();
      device.queue.submit([enc.finish()]);
      for (const anisotropy of [1, 8, 16]) {
        for (const span of [1, 4, 16, 32]) {
          for (const phase of [0, .37]) {
            const extentX = span * anisotropy, extentY = span;
            device.queue.writeBuffer(filterUniform, 0, new Float32Array([
              extentX, extentY, phase, phase, 0, 0, 0, 1, 0, 0, 0, 1,
            ]));
            const encoder = device.createCommandEncoder();
            const render = encoder.beginRenderPass({ colorAttachments: [{
              view: out.createView(),
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0, g: 0, b: 0, a: 0 },
            }] });
            render.setPipeline(pipeline);
            render.setBindGroup(0, sample);
            render.draw(3);
            render.end();
            encoder.copyTextureToBuffer(
              { texture: out }, { buffer: read, bytesPerRow: width * 16 }, [width, width]);
            device.queue.submit([encoder.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            const values = new Float32Array(read.getMappedRange());
            let integrated = 0, sum = 0, peak = 0, nonfinite = 0;
            for (let y = 0; y < width; y++) {
              for (let x = 0; x < width; x++) {
                // The pixel's position on the tangent plane; its solid angle
                // is its plane area over (1 + x² + y²)^1.5.
                const value = values[(y * width + x) * 4];
                const planeX = (x + .5 - width / 2 + phase) * extentX / width;
                const planeY = (y + .5 - width / 2 + phase) * extentY / width;
                if (!Number.isFinite(value) || value < 0) nonfinite++;
                integrated += value * (extentX * extentY / (width * width))
                  / Math.pow(1 + planeX * planeX + planeY * planeY, 1.5);
                sum += value;
                peak = Math.max(peak, value);
              }
            }
            read.unmap();
            rows.push({
              sources,
              span,
              anisotropy,
              phase,
              integrated,
              relativeError: Math.abs(integrated - flux * sources) / (flux * sources),
              sum,
              peak,
              projectedCellPixels: 2 / faceSize * width / span,
              nonfinite,
            });
          }
        }
      }
    }
    return { rows, expectedFluxPerSource: flux };
  } finally {
    texture.destroy();
    words.destroy();
    buildUniform.destroy();
    out.destroy();
    read.destroy();
    filterUniform.destroy();
  }
}
