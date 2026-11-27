import { WORK_QUEUE_STRUCT_W } from './wgsl/work-queue';

/* Counting sort of a work queue by spatial tile: count the pixels per tile,
   prefix-sum the counts, scatter every pixel into its tile's range. */
const SHADER = /* wgsl */ `
${WORK_QUEUE_STRUCT_W}
struct SortUni {
  width: u32, height: u32, columns: u32, buckets: u32,
  span: u32, tile: u32, pad0: u32, pad1: u32
}
struct Bucket { count: atomic<u32>, cursor: atomic<u32>, start: u32, pad: u32 }
@group(0) @binding(0) var<storage,read> source: WorkQueueRead;
@group(0) @binding(1) var<storage,read_write> output: WorkQueueWrite;
@group(0) @binding(2) var<storage,read_write> bins: array<Bucket>;
@group(0) @binding(3) var<uniform> S: SortUni;
const SORT_GROUP_SIZE: u32 = 64u;
// The queue item of this lane under the queue's 2-D indirect dispatch.
fn itemIndex(group: vec3u, groups: vec3u, lane: u32) -> u32 {
  return (group.y*groups.x+group.x)*SORT_GROUP_SIZE+lane;
}
// Row-major index of the tile that holds a pixel.
fn bucket(pixel: u32) -> u32 {
  return ((pixel/S.width)/S.tile)*S.columns+(pixel%S.width)/S.tile;
}
@compute @workgroup_size(SORT_GROUP_SIZE)
fn count(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u,
         @builtin(local_invocation_index) lane: u32) {
  let index = itemIndex(group,groups,lane);
  if (index>=min(source.count,source.capacity)) { return; }
  atomicAdd(&bins[bucket(source.items[index])].count,1u);
}
var<workgroup> sums: array<u32,256>;
// One workgroup: each lane sums a run of S.span tiles, the lanes scan those
// sums, then each lane hands out its tiles' start offsets.
@compute @workgroup_size(256)
fn prefix(@builtin(local_invocation_index) lane: u32) {
  let begin = lane*S.span;
  let end = min(begin+S.span,S.buckets);
  var sum = 0u;
  for (var i = begin; i < end; i++) { sum += atomicLoad(&bins[i].count); }
  sums[lane] = sum;
  workgroupBarrier();
  for (var offset = 1u; offset < 256u; offset *= 2u) {
    var add = 0u;
    if (lane>=offset) { add = sums[lane-offset]; }
    workgroupBarrier();
    sums[lane] += add;
    workgroupBarrier();
  }
  var start = 0u;
  if (lane>0u) { start = sums[lane-1u]; }
  for (var i = begin; i < end; i++) {
    bins[i].start = start;
    atomicStore(&bins[i].cursor,0u);
    start += atomicLoad(&bins[i].count);
  }
}
@compute @workgroup_size(SORT_GROUP_SIZE)
fn scatter(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u,
           @builtin(local_invocation_index) lane: u32) {
  let index = itemIndex(group,groups,lane);
  if (index>=min(source.count,source.capacity)) { return; }
  let pixel = source.items[index];
  let bin = bucket(pixel);
  let rank = atomicAdd(&bins[bin].cursor,1u);
  output.items[bins[bin].start+rank] = pixel;
}
`;

/** Preserve the request set while grouping indirect work into spatial tiles.

    Sorts the repair queue in place, so each workgroup of the exact repairs
    takes neighbouring pixels instead of the reprojection's append order. */
export class OrderedRepairs {
  private layout: GPUBindGroupLayout;
  private count: GPUComputePipeline;
  private scatter: GPUComputePipeline;
  private prefix: GPUComputePipeline;
  private uniform: GPUBuffer;
  /** Indirect dispatch size of count and scatter, copied from the queue header. */
  private args: GPUBuffer;
  private bins: GPUBuffer | null = null;
  private output: GPUBuffer | null = null;
  private group: GPUBindGroup | null = null;
  private input: GPUBuffer | null = null;
  private key = '';
  private width = 0;
  private height = 0;
  private tile = 16;
  private spatialBuckets = 0;

  constructor(private device: GPUDevice) {
    const compute = GPUShaderStage.COMPUTE;
    this.layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: compute, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: compute, buffer: { type: 'storage' } },
      { binding: 2, visibility: compute, buffer: { type: 'storage' } },
      { binding: 3, visibility: compute, buffer: { type: 'uniform' } },
    ] });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const module = device.createShaderModule({ code: SHADER });
    const pipeline = (entryPoint: string) =>
      device.createComputePipeline({ layout, compute: { module, entryPoint } });
    this.count = pipeline('count');
    this.scatter = pipeline('scatter');
    this.prefix = pipeline('prefix');
    this.uniform = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.args = device.createBuffer({
      size: 12,
      usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });
  }

  /** Allocate the tile bins and the sorted copy for this queue, size and tile. */
  prepare(input: GPUBuffer, width: number, height: number, tile: number) {
    const key = [width, height, tile].join('/');
    if (this.input === input && key === this.key) return;
    this.release();
    this.input = input;
    this.key = key;
    this.width = width;
    this.height = height;
    this.tile = tile;
    const columns = Math.ceil(width / tile);
    this.spatialBuckets = columns * Math.ceil(height / tile);
    const buckets = this.spatialBuckets;
    this.bins = this.device.createBuffer({
      size: buckets * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.output = this.device.createBuffer({
      size: input.size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.group = this.device.createBindGroup({ layout: this.layout, entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: this.output } },
      { binding: 2, resource: { buffer: this.bins } },
      { binding: 3, resource: { buffer: this.uniform } },
    ] });
    // span: tiles per lane of the 256-lane prefix pass.
    this.device.queue.writeBuffer(this.uniform, 0, new Uint32Array([
      width, height, columns, buckets, Math.ceil(buckets / 256), tile, 0, 0,
    ]));
  }

  /** Sort the queue: count, prefix-sum and scatter into the copy, then copy
      it back over the queue. The 24-byte header is carried over unchanged. */
  run(encoder: GPUCommandEncoder,
    stamp: (name: string) => GPUComputePassTimestampWrites | undefined) {
    if (!this.input || !this.output || !this.bins || !this.group) return;
    encoder.clearBuffer(this.bins);
    encoder.copyBufferToBuffer(this.input, 0, this.output, 0, 24);
    encoder.copyBufferToBuffer(this.input, 8, this.args, 0, 12);
    for (const [name, pipeline] of [
      ['count', this.count],
      ['prefix', this.prefix],
      ['scatter', this.scatter],
    ] as const) {
      const pass = encoder.beginComputePass({ timestampWrites: stamp('ordered-' + name) });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.group);
      if (name === 'prefix') pass.dispatchWorkgroups(1);
      else pass.dispatchWorkgroupsIndirect(this.args, 0);
      pass.end();
    }
    encoder.copyBufferToBuffer(this.output, 0, this.input, 0, this.input.size);
  }

  /** Validation: read the sorted queue back and count pixels out of range,
      pixels queued twice, and pixels filed under the wrong tile. */
  async audit() {
    if (!this.input || !this.bins) {
      return { active: false, count: 0, invalid: 0, duplicates: 0, inversions: 0 };
    }
    const read = this.device.createBuffer({
      size: this.input.size + this.bins.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.input, 0, read, 0, this.input.size);
    encoder.copyBufferToBuffer(this.bins, 0, read, this.input.size, this.bins.size);
    this.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    // Queue header: word 0 count, word 5 capacity; the pixels start at word 6.
    const words = new Uint32Array(read.getMappedRange());
    const count = Math.min(words[0], words[5]);
    const seen = new Set<number>();
    const columns = Math.ceil(this.width / this.tile);
    let invalid = 0, duplicates = 0, inversions = 0;
    for (let i = 0; i < count; i++) {
      const pixel = words[6 + i];
      if (pixel >= this.width * this.height) invalid++;
      if (seen.has(pixel)) duplicates++;
      seen.add(pixel);
    }
    // The bins follow the queue, four words each: count, cursor, start, pad.
    const first = this.input.size / 4;
    for (let bin = 0; bin < this.bins.size / 16; bin++) {
      const start = words[first + bin * 4 + 2], end = start + words[first + bin * 4];
      for (let i = start; i < Math.min(end, count); i++) {
        const pixel = words[6 + i];
        const key = Math.floor(Math.floor(pixel / this.width) / this.tile) * columns
          + Math.floor((pixel % this.width) / this.tile);
        if (key !== bin % this.spatialBuckets) inversions++;
      }
    }
    read.unmap();
    read.destroy();
    return {
      active: true,
      count,
      invalid,
      duplicates,
      inversions,
      tile: this.tile,
      bytes: this.input.size + (this.bins?.size ?? 0),
    };
  }

  release() {
    this.bins?.destroy();
    this.output?.destroy();
    this.bins = this.output = null;
    this.group = null;
    this.input = null;
    this.key = '';
  }

  dispose() {
    this.release();
    this.uniform.destroy();
    this.args.destroy();
  }
}
