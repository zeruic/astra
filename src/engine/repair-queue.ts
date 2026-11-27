import {
  WORK_QUEUE_FINALIZE_W, WORK_QUEUE_INDIRECT_OFFSET, workQueueBytes,
} from './wgsl/work-queue';
import { OrderedRepairs } from './ordered-repairs';

/** The exact-repair queue of the temporal march: the pixels the history
    reprojection rejects (critical rays included), sorted into spatial tiles
    (ordered-repairs.ts) and re-marched exactly through an indirect dispatch
    of the march kernel in queue mode (traceMode 3). */
export class RepairQueue {
  readonly refineGeometryUniform: GPUBuffer;
  readonly refineMaterialUniform: GPUBuffer;
  refineQueue!: GPUBuffer;
  private queueCapacity = 1;
  private finalizeLayout: GPUBindGroupLayout;
  private finalizePipeline: GPUComputePipeline;
  private finalizeGroup!: GPUBindGroup;
  /** Where the repair dispatch reads its size (bytes 32–43) when set. */
  private indirectBuffer: GPUBuffer | null = null;
  private ordered: OrderedRepairs | null = null;
  private orderEnabled = false;

  constructor(private device: GPUDevice) {
    const uniformBuffer = (size: number) => device.createBuffer({
      size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.refineGeometryUniform = uniformBuffer(192);
    this.refineMaterialUniform = uniformBuffer(96);
    this.finalizeLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ] });
    this.finalizePipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.finalizeLayout] }),
      compute: {
        module: device.createShaderModule({ code: WORK_QUEUE_FINALIZE_W }),
        entryPoint: 'main',
      },
    });
    this.allocateQueue(1);
  }

  private allocateQueue(capacity: number) {
    if (this.refineQueue && this.queueCapacity === capacity) return;
    this.refineQueue?.destroy();
    this.queueCapacity = capacity;
    this.refineQueue = this.device.createBuffer({
      size: workQueueBytes(capacity),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT
        | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.finalizeGroup = this.device.createBindGroup({ layout: this.finalizeLayout, entries: [
      { binding: 0, resource: { buffer: this.refineQueue } },
    ] });
  }

  /** Size the queue for this frame (one slot per pixel on temporal frames)
      and reset its header. Repairs of the temporal queue are always grouped
      into orderTile tiles. */
  prepare(input: { width: number; height: number; temporal: boolean; orderTile: number }) {
    this.allocateQueue(input.temporal ? input.width * input.height : 1);
    this.orderEnabled = input.temporal;
    if (this.orderEnabled) {
      this.ordered ??= new OrderedRepairs(this.device);
      this.ordered.prepare(this.refineQueue, input.width, input.height, input.orderTile);
    } else this.ordered?.release();
    // Header: count, overflow, dispatch x/y/z, capacity.
    this.device.queue.writeBuffer(
      this.refineQueue, 0, new Uint32Array([0, 0, 0, 1, 1, this.queueCapacity]));
  }

  /** The march's bind group for the repairs: it reads the queue (binding 1)
      and the repair uniforms. */
  refineGroup(layout: GPUBindGroupLayout, entries: GPUBindGroupEntry[]) {
    return this.device.createBindGroup({
      layout,
      entries: entries.map((entry) => {
        if (entry.binding === 0) {
          return { binding: 0, resource: { buffer: this.refineGeometryUniform } };
        }
        if (entry.binding === 1) return { binding: 1, resource: { buffer: this.refineQueue } };
        if (entry.binding === 11) {
          return { binding: 11, resource: { buffer: this.refineMaterialUniform } };
        }
        return entry;
      }),
    });
  }

  setIndirectBuffer(buffer: GPUBuffer) {
    this.indirectBuffer = buffer;
  }

  orderedAudit() {
    return this.ordered?.audit();
  }

  /** The frame's march uniforms with traceMode 3 (read pixels from the queue)
      and exact = 1 (march every queued pixel fully). */
  refinementUniforms(geometry: Float32Array, material: Float32Array) {
    const geo = geometry.slice();
    geo[25] = 3;
    const mat = material.slice();
    mat[11] = 1;
    this.device.queue.writeBuffer(this.refineGeometryUniform, 0, geo);
    this.device.queue.writeBuffer(this.refineMaterialUniform, 0, mat);
  }

  /** Finalize the queue's dispatch size, sort it into tiles (`sort`) and
      re-march every queued pixel. */
  refine(encoder: GPUCommandEncoder, pipeline: GPUComputePipeline, group: GPUBindGroup,
    sort: boolean, stamp: (name: string) => GPUComputePassTimestampWrites | undefined) {
    let pass = encoder.beginComputePass({ timestampWrites: stamp('refine-queue') });
    pass.setPipeline(this.finalizePipeline);
    pass.setBindGroup(0, this.finalizeGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    if (this.orderEnabled && sort) this.ordered!.run(encoder, stamp);
    const indirect = this.indirectBuffer ?? this.refineQueue;
    if (this.indirectBuffer) {
      encoder.copyBufferToBuffer(
        this.refineQueue, WORK_QUEUE_INDIRECT_OFFSET, this.indirectBuffer, 32, 12);
    }
    pass = encoder.beginComputePass({ timestampWrites: stamp('geodesic-refine') });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroupsIndirect(
      indirect, this.indirectBuffer ? 32 : WORK_QUEUE_INDIRECT_OFFSET);
    pass.end();
  }

  dispose() {
    this.ordered?.dispose();
    this.refineQueue.destroy();
    this.refineGeometryUniform.destroy();
    this.refineMaterialUniform.destroy();
  }
}
