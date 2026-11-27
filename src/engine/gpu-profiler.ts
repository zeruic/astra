export interface GpuSample {
  frameMs: number;
  passes: Record<string, number>;
  /** The render-scale governor's regime when the frame was rendered. */
  moving: boolean;
  scale: number;
  /** A regular frame (not exact, not a capture): evidence for the governor. */
  eligible: boolean;
}

/** Timestamp readbacks never block rendering. A generation rejects evidence
 * from before a reset (a cost-changing parameter edit, a resize, a new
 * device). Frame time is the full timestamp span, since Metal render-pass
 * intervals can include dependencies. */
export class GpuProfiler {
  private query: GPUQuerySet;
  private resolve: GPUBuffer;
  /** Readback buffers, so a frame can be measured while earlier ones still
      map: with one, every other frame went unmeasured. */
  private reads: GPUBuffer[];
  private busy: boolean[];
  private slot = -1;
  private active = false;
  private labels: string[] = [];
  private generation = 0;
  private samples: GpuSample[] = [];
  private moving = false;
  private scale = 1;
  private eligible = true;
  /** Called with every frame measured (bake frames excluded). */
  onSample: ((sample: GpuSample) => void) | undefined;
  constructor(device: GPUDevice) {
    this.query = device.createQuerySet({ type: 'timestamp', count: 128 });
    this.resolve = device.createBuffer({
      size: 1024,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    this.reads = [0, 1, 2].map(() =>
      device.createBuffer({ size: 1024, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
    this.busy = this.reads.map(() => false);
  }
  reset() { this.generation++; this.samples = []; }
  begin(moving: boolean, scale: number, eligible = true) {
    this.slot = this.busy.indexOf(false);
    this.active = this.slot >= 0;
    this.labels = [];
    this.moving = moving;
    this.scale = scale;
    this.eligible = eligible;
  }
  stamp(label: string): GPUComputePassTimestampWrites | undefined {
    if (!this.active || this.labels.length >= 64) return undefined;
    const n = this.labels.length;
    this.labels.push(label);
    return { querySet: this.query, beginningOfPassWriteIndex: 2 * n, endOfPassWriteIndex: 2 * n + 1 };
  }
  resolveFrame(encoder: GPUCommandEncoder): (() => void) | undefined {
    if (!this.active || !this.labels.length) return;
    const labels = [...this.labels], generation = this.generation;
    const moving = this.moving, scale = this.scale, eligible = this.eligible;
    const slot = this.slot, read = this.reads[slot]!;
    encoder.resolveQuerySet(this.query, 0, labels.length * 2, this.resolve, 0);
    encoder.copyBufferToBuffer(this.resolve, 0, read, 0, labels.length * 16);
    this.busy[slot] = true;
    this.active = false;
    return () => {
      void read.mapAsync(GPUMapMode.READ).then(() => {
        const values = new BigUint64Array(read.getMappedRange());
        const passes: Record<string, number> = {};
        let first: bigint | null = null, last = 0n;
        labels.forEach((label, i) => {
          const a = values[2 * i]!, b = values[2 * i + 1]!;
          // Metal can leave an end query stale for a render pass containing
          // only clears. Such a pair is not a duration and must be excluded.
          if (b < a || a === 0n || Number(b - a) / 1e6 >= 1000) return;
          if (first === null || a < first) first = a;
          if (b > last) last = b;
          passes[label] = Number(b - a) / 1e6;
        });
        read.unmap();
        const frameMs = first === null ? 0 : Number(last - first) / 1e6;
        if (generation === this.generation && frameMs > 0 && frameMs < 1000) {
          // Bake frames are startup/parameter work, never governor evidence.
          if (!('sky' in passes) && !('star-catalogue-build' in passes)) {
            const sample = { frameMs, passes, moving, scale, eligible };
            this.samples.push(sample);
            if (this.samples.length > 180) this.samples.shift();
            this.onSample?.(sample);
          }
        }
        this.busy[slot] = false;
      }, () => { this.busy[slot] = false; });
    };
  }
  report() {
    const samples = this.samples;
    const median = (v: number[]) => v.sort((a, b) => a - b)[v.length >> 1] ?? 0;
    const passes: Record<string, number> = {};
    for (const s of samples) for (const name of Object.keys(s.passes)) passes[name] = 0;
    for (const name of Object.keys(passes)) passes[name] = median(samples.map(s => s.passes[name] ?? 0));
    return {
      count: samples.length,
      frameMs: median(samples.map(s => s.frameMs)),
      passes,
      samples: [...samples],
    };
  }
  dispose() {
    this.generation++;
    this.query.destroy(); this.resolve.destroy();
    for (const read of this.reads) read.destroy();
  }
}
