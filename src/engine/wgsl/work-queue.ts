/* Core-WebGPU pixel work queue of the exact repairs (repair-queue.ts,
   ordered-repairs.ts) and the history reprojection. The indirect
   argument triple deliberately begins at byte 8 and consists of three scalar
   u32 members, so dispatchWorkgroupsIndirect(buffer, 8) sees the required
   tightly packed {x,y,z} words without WGSL vec3 alignment padding. */
export const WORK_QUEUE_HEADER_BYTES = 24;
export const WORK_QUEUE_INDIRECT_OFFSET = 8;
export const WORK_QUEUE_CAPACITY_OFFSET = 20;
export const WORK_QUEUE_LOCAL_SIZE = 64;

export const workQueueBytes = (capacity: number) =>
  WORK_QUEUE_HEADER_BYTES + Math.max(1, capacity) * Uint32Array.BYTES_PER_ELEMENT;

export const WORK_QUEUE_STRUCT_W = /* wgsl */ `
struct WorkQueueWrite {
  count: atomic<u32>,
  overflow: atomic<u32>,
  dispatchX: u32,
  dispatchY: u32,
  dispatchZ: u32,
  capacity: u32,
  items: array<u32>,
}
struct WorkQueueRead {
  count: u32,
  overflow: u32,
  dispatchX: u32,
  dispatchY: u32,
  dispatchZ: u32,
  capacity: u32,
  items: array<u32>,
}
`;

/* Indirect dimensions are finalized in a separate dispatch after all atomic
   producers have completed. A 2-D decomposition remains valid even for a
   queue whose one-dimensional group count exceeds core WebGPU's guaranteed
   65,535 workgroups per dimension. */
export const WORK_QUEUE_FINALIZE_W = /* wgsl */ `
${WORK_QUEUE_STRUCT_W}
@group(0) @binding(0) var<storage, read_write> queue: WorkQueueWrite;
const LOCAL_SIZE = ${WORK_QUEUE_LOCAL_SIZE}u;
const MAX_GROUPS_PER_DIMENSION = 65535u;

fn finalizeDispatch() {
  let count = min(atomicLoad(&queue.count),queue.capacity);
  let groups = (count+LOCAL_SIZE-1u)/LOCAL_SIZE;
  queue.dispatchX = min(groups,MAX_GROUPS_PER_DIMENSION);
  queue.dispatchY = select(1u,(groups+MAX_GROUPS_PER_DIMENSION-1u)
    /MAX_GROUPS_PER_DIMENSION,groups > 0u);
  queue.dispatchZ = 1u;
  // After finalization count is executable work, not attempted work. The
  // separate overflow word keeps the number of rejected appends; nothing
  // reads it now that a temporal frame's queue has a slot for every pixel.
  atomicStore(&queue.count,count);
}

@compute @workgroup_size(1)
fn main() { finalizeDispatch(); }
`;
