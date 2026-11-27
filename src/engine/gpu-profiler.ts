export interface GpuSample {
  frameMs: number;
  passes: Record<string, number>;
  moving: boolean;
  scale: number;
  eligible: boolean;
}

/** Timestamp readbacks never block rendering. A generation rejects evidence
 * from before a reset (a cost-changing parameter edit, a resize, a new
 * device). Frame time is the full timestamp span, since Metal render-pass
 * intervals can include dependencies. */
export class GpuProfiler {
  private query: GPUQuerySet;
  private resolve: GPUBuffer;
  private read: GPUBuffer;
  private busy = false;
  private active = false;
  private labels: string[] = [];
  private generation = 0;
  private samples: GpuSample[] = [];
  private moving = false;
  private scale = 1;
  private eligible = true;
  constructor(device: GPUDevice) {
    this.query = device.createQuerySet({ type: 'timestamp', count: 128 });
    this.resolve = device.createBuffer({
      size: 1024,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    this.read = device.createBuffer({ size: 1024, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }
  reset() { this.generation++; this.samples = []; }
  begin(moving: boolean, scale: number, eligible = true) {
    this.active = !this.busy;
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
    encoder.resolveQuerySet(this.query, 0, labels.length * 2, this.resolve, 0);
    encoder.copyBufferToBuffer(this.resolve, 0, this.read, 0, labels.length * 16);
    this.busy = true;
    this.active = false;
    return () => {
      void this.read.mapAsync(GPUMapMode.READ).then(() => {
        const values = new BigUint64Array(this.read.getMappedRange());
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
        this.read.unmap();
        const frameMs = first === null ? 0 : Number(last - first) / 1e6;
        if (generation === this.generation && frameMs > 0 && frameMs < 1000) {
          // Bake frames are startup/parameter work, never governor evidence.
          if (!('sky' in passes) && !('star-catalogue-build' in passes)) {
            this.samples.push({ frameMs, passes, moving, scale, eligible });
            if (this.samples.length > 180) this.samples.shift();
          }
        }
        this.busy = false;
      }, () => { this.busy = false; });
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
  budgetSample(moving: boolean, scale: number) {
    const samples = this.samples
      .filter(s => s.eligible && s.moving === moving && s.scale === scale)
      .slice(-16);
    if (samples.length < 8) return 0;
    return samples.map(s => s.frameMs).sort((a, b) => a - b)[samples.length >> 1]!;
  }
  dispose() {
    this.generation++;
    this.query.destroy(); this.resolve.destroy(); this.read.destroy();
  }
}
