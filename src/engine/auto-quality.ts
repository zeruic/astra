/* Render-scale governor.

   One question: at which internal resolution does a frame fit the frame
   period? Two kinds of frame cost very different amounts, so each gets its
   own scale: IDLE (nobody drives the camera; auto-orbit is idle) and MOVING
   (a drag, a pinch, the wheel, and the coast after a release). The user's
   input decides which, not the camera's speed, so an orbit at an uneven
   speed stays one regime at one scale.

   COST MODEL. The GPU time of a frame is close to affine in the pixels
   rendered,

       T(s) = F + K s²        (s: the render scale),

   F a floor that does not shrink with the scale (the composite at native
   resolution, and the latency of the longest rays, which is what the trace
   passes cost when few pixels are traced), K the part that does. Measured
   2026-11-27 on an M3 Max at 3024×1890, five views, scales 0.4 to 0.8: F 5 to
   7 ms, and near 0 close to the horizon; K 10 to 37 ms idle and 19 to 180 ms
   dragging (1.9 to 7.5 times idle, by view and motion). In a 900×560 window
   the pixels grow sixfold from scale 0.4 to 1.0 and the time only from 6.3
   to 8.5 ms: almost all floor. A frame time is therefore no measure of the
   room left; the model is.

   K is measured from the frames at the current scale. F comes from two idle
   scales in one view, or a prior until then. A decision is a prediction of
   the rung that fits, made in one step, not a search.

   DECISIONS, on the median of a few frames (idle: only on a steady window).
   · Up when the model puts a higher rung under 85% of the period, straight
     to the highest such rung.
   · Down on a miss (the median over 97% of the period; idle, in two windows
     running), straight to the rung the model fits. Between the two nothing
     happens: that band is what keeps the scale still.
   · After an idle miss, the missed rung stays barred until the view is
     clearly cheaper, and any step up waits until the room has lasted 3 s.
     Other work on the GPU comes and goes; following it is hunting.
   · A gesture starts at the moving scale the previous one measured (the
     first from the idle K times a prior) and only steps down while it lasts,
     to 0.2 at the lowest (a still view: 0.33). 300 ms after the input stops,
     the idle scale returns.
   Every change rebuilds the render targets and traces one exact frame, a
   visible stall: changes have to be rare.

   The governor this replaced, measured the same day on a 3500×2646 canvas:
   51 changes in 60 idle seconds, between 0.50 and 0.62. This one, same
   canvas and time: one, at startup. Each gesture costs two (its start and
   its end); a gesture into a dearer view one or two more.

   MEASUREMENTS. GPU timestamps where the browser has them. Without them
   (Safari): the time from when the GPU could start a frame (its submit, or
   the previous frame's completion if later) to its completion, which is the
   GPU time plus the completion callback's delay, so a little high.

   Apple GPUs can lower their clocks under a light load, which makes a light
   frame look dearer than it is. This machine showed no such effect (the
   same GPU time capped at 30, at 60 and uncapped); it is unmeasured on
   phones. Where it happens, the model sees too little room and steps up a
   rung at a time as the clocks rise with the load, instead of in one step. */

export type QualityDecisionReason =
  | 'none'
  | 'deadline-miss'
  | 'headroom'
  | 'gesture-start'
  | 'gesture-end';

export interface QualityDecision {
  changed: boolean;
  scale: number;
  reason: QualityDecisionReason;
  /** Frame period the governor budgets for (ms). */
  targetMs: number;
  /** What the decision was made on: the median frame (ms) at the scale it
      left, and the floor it assumed. */
  basis?: { ms: number; floorMs: number };
}

/** The GPU time of one rendered frame, with what it was rendered at. */
export interface QualitySample {
  ms: number;
  scale: number;
  moving: boolean;
}

export interface QualityTick {
  now: number;
  /** The scale the renderer is at. */
  scale: number;
  fpsCap: number;
  /** Auto quality is on and no capture is running. */
  enabled: boolean;
  /** The user drives the camera, or it still coasts after a gesture. */
  moving: boolean;
}

/** What the governor learned, to start the next visit where this one ended. */
export interface QualityMemory {
  idleScale?: number;
  movingScale?: number;
  floorMs?: number;
}

export const AUTO_SCALE_MIN = 0.33;
export const AUTO_SCALE_MAX = 1;
/** The lowest scale while the user moves the camera. At 0.33 a drag with
    pitch ran at 24 to 28 fps on a 3500×2646 canvas and zooms at 43 to 52 on
    3024×1890: a soft image while moving was the user's choice over a slow
    one. A still view never goes below AUTO_SCALE_MIN. */
export const MOVING_SCALE_MIN = 0.2;
/** The scales the governor chooses from, about 8% apart (17% in pixels).
    A finer ladder only adds changes nobody can see. The rungs below 0.33
    are for moving frames only. */
export const SCALE_LADDER: readonly number[] = [
  1, 0.92, 0.85, 0.78, 0.72, 0.66, 0.61, 0.56, 0.52, 0.48, 0.44, 0.41, 0.38, 0.35, 0.33,
  0.3, 0.28, 0.26, 0.24, 0.22, 0.2,
] as const;

/** Share of the frame period a chosen scale is predicted to use. */
const TARGET_FRACTION = 0.85;
/** Frames measured at a scale before a decision. Idle frames cost the same
    every time; moving frames vary with the motion, so fewer, and only ever
    used to step down. */
const IDLE_SAMPLES = 6;
const MOVING_SAMPLES = 5;
/** Frames dropped after a change: the first ones still rebuild history. */
const SETTLE_SAMPLES = 2;
/** And the time measurements are dropped for after a gesture: the history
    takes a few hundred milliseconds to catch up with the camera, and those
    frames cost far more than the view will once it has. Read as a miss, they
    sent the scale down by three rungs and then back up one at a time. */
const SETTLE_AFTER_GESTURE_MS = 300;
/** Idle decisions are made only on a steady window: the newer half within
    this share of the older half. A cost still falling (history catching up
    after a large move, which can take a second) or rising is not yet the
    cost of the view. Auto-orbit changes the cost far more slowly than this. */
const STEADY_TOLERANCE = 0.1;
/** A median frame above this share of the period is a miss. Below the
    period, because the browser's own compositing shares the GPU. */
const MISS_FRACTION = 0.97;
/** A rung that missed stays out of reach until the view gets this much
    cheaper, or a reset. Cheaper than the lowest K measured in the first
    CEILING_BASELINE_MS after the fall-back, and for CEILING_HOLD_MS on end:
    other work on the GPU (another tab, another app) only ever raises K, so
    its comings and goings cannot lift the bar. With the first measurement as
    the baseline they did, under load: 8 changes in 20 idle seconds. Not a
    timeout and not the end of a gesture either: each is a scheduled retry,
    and retrying a rung that misses again is the hunting this replaces. */
const CEILING_RELEASE = 0.75;
const CEILING_BASELINE_MS = 2000;
const CEILING_HOLD_MS = 8000;
/** Within MISS_MEMORY_MS of an idle miss, a step up waits until there has
    been room for it for UP_HOLD_MS: a miss under load lands on the scale
    that fits the load, and climbing back in every lull follows the load. */
const MISS_MEMORY_MS = 30000;
const UP_HOLD_MS = 3000;
/** Time without camera input before the idle scale returns. */
const RETURN_MS = 300;
/** F before it has been measured, as a share of the measured frame or of
    the target, whichever is less. F belongs to the device, not to the frame:
    as a share of a missed frame (24.7 ms) it came out at 9.9 ms against a
    measured 3.6, and the miss dropped to 0.35 where 0.44 fit. */
const FLOOR_PRIOR = 0.4;
/** K of moving frames over K of idle frames before any gesture was
    measured (1.9 to 7.5 in the measurements above, by view and motion;
    too high only costs the first gesture some resolution). */
const MOVING_K_PRIOR = 5;
/** Two measurements count as one view for the floor fit within this time. */
const FLOOR_PAIR_MS = 4000;
/** Smallest relative scale difference the floor is fitted from: closer
    scales leave it at the mercy of noise (±0.3 ms of noise between 0.44 and
    0.48 moves it by ±2 ms). */
const FLOOR_PAIR_SPREAD = 0.12;

const MIN_PERIOD_MS = 1000 / 240;
const VALID_RAF_MIN_MS = 2;
const VALID_RAF_MAX_MS = 100;
const RAF_WINDOW = 48;

const median = (values: readonly number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[sorted.length >> 1] ?? 0;
};

/** The highest rung at or below s (the lowest rung if none is). */
export const snapScale = (s: number) =>
  SCALE_LADDER.find((rung) => rung <= s + 1e-6) ?? MOVING_SCALE_MIN;

const rungIndex = (s: number) => {
  const i = SCALE_LADDER.findIndex((rung) => Math.abs(rung - s) < 0.005);
  return i < 0 ? SCALE_LADDER.indexOf(snapScale(s)) : i;
};

interface Point { scale: number; ms: number; at: number }

export class AutoScaleGovernor {
  private displayPeriodMs = 1000 / 60;
  private rafWindow: number[] = [];
  private slowerCadenceRun: number[] = [];
  private slowerCadenceEvidence: boolean[] = [];

  /** F (ms), once measured or seeded. */
  private floorMs: number | undefined;
  private kIdle: number | undefined;
  /** The floor K was computed with (measured, or the prior). */
  private kIdleFloor = 0;
  private idleScale: number | undefined;
  private movingScale: number | undefined;

  private moving = false;
  private stillSince: number | undefined;
  /** The scale the samples describe; anything else is discarded. */
  private sampleScale = Number.NaN;
  private samples: number[] = [];
  private settle = 0;
  private settleUntil = 0;
  /** Moving samples of the current gesture at its current scale. */
  private gestureSamples: number[] = [];
  /** The last idle measurement before a change, for the floor fit. */
  private lastIdlePoint: Point | undefined;
  /** The idle rung that missed (index), when, the lowest K measured in the
      baseline window after it, and since when K has been under the release
      line (NaN while it is not). */
  private ceiling = -1;
  private ceilingAt = 0;
  private ceilingK = Number.POSITIVE_INFINITY;
  private releaseSince = Number.NaN;
  private lastMissAt = Number.NEGATIVE_INFINITY;
  /** An idle window missed; the next one decides. */
  private missPending = false;
  /** A gesture ended since the last idle decision: the view may be new. */
  private afterGesture = false;
  /** Since when the model has seen room for a step up (NaN: no room). */
  private roomSince = Number.NaN;
  private lastCap = Number.NaN;

  /**
   * Observe every browser rAF, including cap-rejected and skipped callbacks,
   * to learn the display's refresh period. A faster cadence is accepted
   * quickly. A slower one only from a tight run of consistently spaced
   * callbacks WITH uncongested evidence, so a GPU stall cannot masquerade as
   * a ProMotion 120 -> 60 switch and quietly halve the frame budget.
   */
  observeRaf(deltaMs: number, uncongested: boolean): void {
    if (!(deltaMs >= VALID_RAF_MIN_MS && deltaMs <= VALID_RAF_MAX_MS)) return;
    this.rafWindow.push(deltaMs);
    if (this.rafWindow.length > RAF_WINDOW) this.rafWindow.shift();

    if (deltaMs > this.displayPeriodMs * 1.12) {
      const runMean = this.slowerCadenceRun.length
        ? this.slowerCadenceRun.reduce((a, b) => a + b, 0) / this.slowerCadenceRun.length
        : deltaMs;
      if (Math.abs(deltaMs - runMean) > Math.max(0.8, runMean * 0.09)) {
        this.slowerCadenceRun = [deltaMs];
        this.slowerCadenceEvidence = [uncongested];
      } else {
        this.slowerCadenceRun.push(deltaMs);
        this.slowerCadenceEvidence.push(uncongested);
        if (this.slowerCadenceRun.length > 20) {
          this.slowerCadenceRun.shift();
          this.slowerCadenceEvidence.shift();
        }
      }
      const recentEvidence = this.slowerCadenceEvidence.slice(-3);
      const freshlyUncongested = uncongested
        && recentEvidence.filter(Boolean).length >= 2;
      if (this.slowerCadenceRun.length >= 5 && freshlyUncongested) {
        const sortedRun = [...this.slowerCadenceRun].sort((a, b) => a - b);
        this.displayPeriodMs = Math.max(MIN_PERIOD_MS, sortedRun[Math.floor(sortedRun.length / 2)]);
        this.rafWindow = [...this.slowerCadenceRun];
        this.slowerCadenceRun = [];
        this.slowerCadenceEvidence = [];
      }
      return;
    }
    this.slowerCadenceRun = [];
    this.slowerCadenceEvidence = [];
    if (this.rafWindow.length < 6) return;

    // Median, not a low percentile: vsync deltas cluster tightly at the true
    // period and a p20 estimate skimmed compositor jitter — it read a 120 Hz
    // display as ~131, and the controller then downscaled chasing a frame
    // rate the display cannot present.
    const sorted = [...this.rafWindow].sort((a, b) => a - b);
    const candidate = sorted[sorted.length >> 1];
    if (candidate < this.displayPeriodMs * 0.92) {
      this.displayPeriodMs = Math.max(MIN_PERIOD_MS, candidate);
    }
  }

  /** The frame period: the app's cap, or the display's when it is slower. */
  targetFrameMs(fpsCap: number): number {
    const capMs = fpsCap > 0 && fpsCap < 240 ? 1000 / fpsCap : 0;
    return Math.max(MIN_PERIOD_MS, this.displayPeriodMs, capMs);
  }

  /** Start from what an earlier visit learned. */
  seed(memory: QualityMemory): void {
    if (memory.idleScale) this.idleScale = snapScale(memory.idleScale);
    if (memory.movingScale) this.movingScale = snapScale(memory.movingScale);
    if (memory.floorMs && memory.floorMs > 0) this.floorMs = memory.floorMs;
  }

  memory(): QualityMemory {
    return { idleScale: this.idleScale, movingScale: this.movingScale, floorMs: this.floorMs };
  }

  /** The scale to start at: the remembered idle scale, if any. */
  startScale(fallback: number): number {
    return this.idleScale ?? snapScale(fallback);
  }

  /** The cost regime changed (a resize, a cap change, a parameter that
      changes what a frame costs, the end of a capture): what was measured
      no longer holds. The scales reached stay as starting points; a new
      canvas size also forgets the floor, which grows with the canvas. */
  reset(canvasChanged = false): void {
    this.samples = [];
    this.gestureSamples = [];
    this.sampleScale = Number.NaN;
    this.settle = SETTLE_SAMPLES;
    this.lastIdlePoint = undefined;
    this.kIdle = undefined;
    this.ceiling = -1;
    this.lastMissAt = Number.NEGATIVE_INFINITY;
    this.roomSince = Number.NaN;
    this.missPending = false;
    if (canvasChanged) this.floorMs = undefined;
  }

  /** A measured frame. Frames of another scale or regime are dropped. */
  observe(sample: QualitySample, now = performance.now()): void {
    if (!(sample.ms > 0 && sample.ms < 1000)) return;
    if (sample.moving !== this.moving || Math.abs(sample.scale - this.sampleScale) > 1e-6) return;
    if (this.settle > 0) { this.settle--; return; }
    if (now < this.settleUntil) return;
    this.samples.push(sample.ms);
    if (this.samples.length > 16) this.samples.shift();
    if (this.moving) {
      this.gestureSamples.push(sample.ms);
      if (this.gestureSamples.length > 64) this.gestureSamples.shift();
    }
  }

  tick(input: QualityTick): QualityDecision {
    const periodMs = this.targetFrameMs(input.fpsCap);
    const targetMs = periodMs * TARGET_FRACTION;
    const none = (): QualityDecision => ({ changed: false, scale: input.scale, reason: 'none', targetMs: periodMs });
    if (input.fpsCap !== this.lastCap) {
      if (Number.isFinite(this.lastCap)) this.reset();
      this.lastCap = input.fpsCap;
    }
    if (Math.abs(input.scale - this.sampleScale) > 1e-6) {
      // A change made elsewhere (start, manual quality, capture): measure anew.
      this.sampleScale = input.scale;
      this.samples = [];
      this.settle = SETTLE_SAMPLES;
    }
    if (!input.enabled) {
      this.moving = false;
      this.stillSince = undefined;
      return none();
    }
    const step = (scale: number, reason: QualityDecisionReason): QualityDecision => {
      const lowest = this.moving ? MOVING_SCALE_MIN : AUTO_SCALE_MIN;
      const next = snapScale(Math.min(AUTO_SCALE_MAX, Math.max(lowest, scale)));
      if (Math.abs(next - input.scale) < 0.005) return none();
      this.sampleScale = next;
      this.samples = [];
      this.settle = SETTLE_SAMPLES;
      if (this.moving) this.gestureSamples = [];
      return { changed: true, scale: next, reason, targetMs: periodMs };
    };
    const fit = (floor: number, k: number) =>
      Math.sqrt(Math.max(0, targetMs - floor) / Math.max(k, 1e-6));

    // ——— regime changes ———
    if (input.moving && !this.moving) {
      this.moving = true;
      this.stillSince = undefined;
      this.roomSince = Number.NaN;
      this.missPending = false;
      this.idleScale = input.scale;
      this.samples = [];
      this.gestureSamples = [];
      this.settle = SETTLE_SAMPLES;
      let start = this.movingScale;
      if (start === undefined && this.kIdle !== undefined) {
        start = fit(this.kIdleFloor, this.kIdle * MOVING_K_PRIOR);
      }
      start ??= input.scale * 0.6;
      return start < input.scale - 0.005 ? step(start, 'gesture-start') : none();
    }
    if (this.moving) {
      if (input.moving) {
        this.stillSince = undefined;
      } else {
        this.stillSince ??= input.now;
        if (input.now - this.stillSince < RETURN_MS) return none();
        // The gesture is over. What its frames cost at its scale decides
        // where the next one starts; then the idle scale returns.
        this.moving = false;
        this.stillSince = undefined;
        if (this.gestureSamples.length >= MOVING_SAMPLES) {
          const ms = median(this.gestureSamples);
          const floor = this.floorMs ?? Math.min(ms, targetMs) * FLOOR_PRIOR;
          const k = Math.max((ms - floor) / (input.scale * input.scale), 1e-6);
          this.movingScale = snapScale(Math.min(this.idleScale ?? 1, fit(floor, k)));
        }
        this.gestureSamples = [];
        this.kIdle = undefined;
        this.afterGesture = true;
        this.lastIdlePoint = undefined;
        const back = this.idleScale ?? input.scale;
        this.samples = [];
        this.settle = SETTLE_SAMPLES;
        this.settleUntil = input.now + SETTLE_AFTER_GESTURE_MS;
        return back > input.scale + 0.005 ? step(back, 'gesture-end') : none();
      }
    }

    // ——— within a regime ———
    const needed = this.moving ? MOVING_SAMPLES : IDLE_SAMPLES;
    if (this.samples.length < needed) return none();
    const window = this.samples.slice(-needed);
    if (!this.moving) {
      const half = needed >> 1;
      const older = median(window.slice(0, half)), newer = median(window.slice(-half));
      if (Math.abs(newer - older) > STEADY_TOLERANCE * older) {
        this.samples.shift();
        return none();
      }
    }
    const ms = median(window);
    const s = input.scale;
    if (!this.moving) {
      // Two idle scales in one view fix the floor.
      const p = this.lastIdlePoint;
      if (p && Math.abs(p.scale - s) >= FLOOR_PAIR_SPREAD * Math.max(p.scale, s)
        && input.now - p.at < FLOOR_PAIR_MS) {
        const s0 = p.scale * p.scale, s1 = s * s;
        const floor = (ms * s0 - p.ms * s1) / (s0 - s1);
        const bounded = Math.min(Math.max(floor, 0), 0.9 * Math.min(ms, p.ms));
        this.floorMs = this.floorMs === undefined ? bounded : 0.5 * (this.floorMs + bounded);
      }
      this.lastIdlePoint = undefined;
    }
    const floor = this.floorMs ?? Math.min(ms, targetMs) * FLOOR_PRIOR;
    const k = Math.max((ms - floor) / (s * s), 1e-6);
    const afterGesture = this.afterGesture;
    if (!this.moving) { this.kIdle = k; this.kIdleFloor = floor; this.afterGesture = false; }
    const best = snapScale(fit(floor, k));
    if (!this.moving && this.ceiling >= 0 && rungIndex(s) > this.ceiling) {
      if (afterGesture) {
        // A gesture changes the view and other work on the GPU does not
        // follow gestures: a view clearly cheaper than the one that missed
        // lifts the bar at once. Zooming out from the horizon kept the bar
        // set there, and a cheap view under it, otherwise.
        if (Number.isFinite(this.ceilingK) && k < CEILING_RELEASE * this.ceilingK) this.ceiling = -1;
      } else if (input.now - this.ceilingAt < CEILING_BASELINE_MS) {
        this.ceilingK = Math.min(this.ceilingK, k);
      } else if (k < CEILING_RELEASE * this.ceilingK) {
        if (Number.isNaN(this.releaseSince)) this.releaseSince = input.now;
        else if (input.now - this.releaseSince >= CEILING_HOLD_MS) this.ceiling = -1;
      } else {
        this.releaseSince = Number.NaN;
      }
    }

    const missed = ms > periodMs * MISS_FRACTION;
    if (missed && !this.moving && !this.missPending) {
      // An idle miss is acted on when a second window of fresh frames
      // confirms it: a cost still settling (the first frames after start-up
      // went 28, 19, 18, 17 ms at a scale that runs at 14) passes the steady
      // test on its tail, and a wrong drop costs seconds of lower quality
      // where waiting costs a tenth of a second of slightly slow frames.
      this.missPending = true;
      this.samples = [];
      return none();
    }
    this.missPending = false;
    if (missed) {
      // A real miss: down to the rung the model fits (at least one), and an
      // idle rung that missed is barred for a while.
      if (!this.moving) {
        // A miss at the barred rung or above keeps the lowest such bar.
        this.ceiling = this.ceiling >= 0 ? Math.max(this.ceiling, rungIndex(s)) : rungIndex(s);
        this.ceilingAt = input.now;
        this.ceilingK = Number.POSITIVE_INFINITY;
        this.releaseSince = Number.NaN;
        this.lastMissAt = input.now;
        this.roomSince = Number.NaN;
        this.lastIdlePoint = { scale: s, ms, at: input.now };
      }
      const down = Math.min(best, SCALE_LADDER[Math.min(rungIndex(s) + 1, SCALE_LADDER.length - 1)]);
      const decision = { ...step(down, 'deadline-miss'), basis: { ms, floorMs: floor } };
      if (decision.changed) {
        if (this.moving) this.movingScale = decision.scale;
        else this.idleScale = decision.scale;
      }
      return decision;
    }
    if (this.moving) return none();
    // Room for more: the highest rung the model fits, below any barred one.
    let up = best;
    const barred = this.ceiling;
    if (barred >= 0) up = Math.min(up, SCALE_LADDER[Math.min(barred + 1, SCALE_LADDER.length - 1)]);
    if (up <= s + 0.005) { this.roomSince = Number.NaN; return none(); }
    if (input.now - this.lastMissAt < MISS_MEMORY_MS) {
      if (Number.isNaN(this.roomSince)) this.roomSince = input.now;
      if (input.now - this.roomSince < UP_HOLD_MS) return none();
    }
    this.roomSince = Number.NaN;
    this.lastIdlePoint = { scale: s, ms, at: input.now };
    const decision = { ...step(up, 'headroom'), basis: { ms, floorMs: floor } };
    if (decision.changed) this.idleScale = decision.scale;
    return decision;
  }
}
