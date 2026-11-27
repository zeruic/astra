/* Dynamic internal-resolution governor, driven by GPU completions.

   Lesson from three failed rAF-statistics generations: browser callback
   intervals are vsync-quantized, compositor-polluted, and — at a pinned
   fps cap — carry NO information about GPU headroom, so every gate built
   on them (consecutive-stability accumulators, cadence heuristics,
   workload-eligibility filters) eventually wedged the scale wherever
   startup or the last gesture left it. The honest signals already exist
   for the fps counter and they drive this controller directly:

     · completions/sec  — frames the GPU actually finished. At or near the
       target rate with no skips, the renderer is HEALTHY: probe upward.
     · in-flight skips  — submissions withheld because two frames were
       already queued. A skip burst is the unambiguous GPU-BOUND
       signature, and during it completion intervals tick at true GPU
       frame cost, giving an exact measurement to rescale by (area law).

   rAF observation survives only to learn the display's refresh period,
   which sets the frame budget when the app cap is looser than vsync. */

export type QualityWorkload = 'full-trace' | 'interleaved-trace' | 'shade-only' | 'idle';

export type QualityDecisionReason =
  | 'none'
  | 'deadline-miss'
  | 'headroom'
  | 'gesture-start'
  | 'gesture-end'
  | 'probe';

export interface QualityDecision {
  changed: boolean;
  scale: number;
  reason: QualityDecisionReason;
  targetMs: number;
}

export interface QualityTick {
  now: number;
  scale: number;
  fpsCap: number;
  enabled: boolean;
  allowChanges: boolean;
  /** Continuous march frames are streaming (window data is meaningful). */
  streaming: boolean;
  interactive: boolean;
  /** The frame is in the cheapest regime: the lens map is fixed on screen
      (camera parked or in a slow orbit) and nothing is coasting. Absent
      counts as true. */
  calm?: boolean;
  /** The camera moved in a way that moves the lens map on screen (height,
      distance, head-look or a fast orbit): the expensive regime. */
  heavy?: boolean;
  /** Completed GPU frames per second over the recent window. */
  completedFps: number;
  /** Completion count backing completedFps (gates thin windows). */
  completedCount: number;
  /** Median completion interval (ms) over the window — true GPU frame
      cost while skips flow. */
  gpuFrameMs: number;
  /** In-flight-cap submission skips per second over the window. */
  skipsPerSec: number;
  /** Measured-GPU path (timestamp budget); absent uses completion evidence. */
  gpuBudgetMs?: number;
  timestampMs?: number;
}

export const AUTO_SCALE_MIN = 0.33;
export const AUTO_SCALE_MAX = 1;

const MIN_PERIOD_MS = 1000 / 240;
const VALID_RAF_MIN_MS = 2;
const VALID_RAF_MAX_MS = 100;
const RAF_WINDOW = 48;
/** Skip rate that marks the GPU-bound regime (a healthy renderer emits at
    most an occasional isolated skip at a cost boundary). */
const BOUND_SKIPS_PER_SEC = 6;
/** Completed-rate fraction of target that counts as saturated-at-cap. */
const HEALTHY_FPS_FRAC = 0.94;
const DOWN_COOLDOWN_MS = 220;
const UP_COOLDOWN_MS = 900;
/* ——— Measured-GPU path ———
   What its rules rest on (1920x1080, 60 fps cap, measured 2026-11-12):
   · Every scale step rebuilds the render targets and traces one exact
     frame, a stutter of 35 to 160 ms. Steps have to be rare.
   · For about two seconds after a step UP, frames measure a quarter longer
     than they settle at (16.9 ms against 13.5 ms at scale 0.85; a step down
     shows nothing of the kind). Judged in that time a sustainable step
     looks like a miss: the controller took it back, found headroom again
     and cycled without end, 29 to 51 steps in 40 idle seconds.
   · A gesture costs three to four times an idle frame, and a coast in
     height keeps that price for over a second after the release.
   · Under a frame cap the measured time is not proportional to the pixel
     count: 8.6 ms at scale 0.55, 10 ms at 0.70, 13.8 ms at 0.85, over
     16.5 ms at 0.90. The area law undershoots far below the budget and
     overshoots close to it. */
/** Largest and smallest measured up-step. A smaller gain is not worth its
    stutter; the former rule took steps of 6%. */
const UP_STEP_LIMIT = 2;
const UP_MIN_GAIN = 1.10;
/** Share of the budget an up-step aims at by the area law (a down-step aims
    at 0.92): lower, because the time rises faster than the area near the
    budget. */
const UP_AIM = 0.85;
/** Time at one scale before a measured up-step. */
const HEADROOM_COOLDOWN_MS = 2000;
/** After a step up, no down-step outside a gesture for this long. */
const UP_SETTLE_MS = 2500;
/** A scale that missed the budget outside a gesture stays out of reach for
    this long, so the same probe is not repeated every few seconds. */
const CEILING_TTL_MS = 30000;
/** How long the frames must have been calm after a gesture before the scale
    it lowered is restored. */
const GESTURE_RETURN_MS = 350;
/** If the frames have not calmed down this long after a gesture (a camera
    that keeps moving on its own), the restore is dropped and ordinary
    headroom steps take over, so the scale cannot stay low for good. */
const GESTURE_RESTORE_WINDOW_MS = 3000;
/** Frames of lens-map motion that make a gesture heavy. A click or a jump
    to a preset view has one. */
const HEAVY_GESTURE_FRAMES = 3;
/** Continuous health required before growing. */
const HEALTH_SUSTAIN_MS = 800;
/** A ceiling learned from a down-step expires: transient causes (gesture
    spikes, thermal moments) must not cap quality forever. */
const FAILURE_TTL_MS = 12000;

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const quantizeScale = (x: number) => Math.round(clamp(x, AUTO_SCALE_MIN, AUTO_SCALE_MAX) * 100) / 100;

export class AutoScaleGovernor {
  private displayPeriodMs = 1000 / 60;
  private rafWindow: number[] = [];
  private slowerCadenceRun: number[] = [];
  private slowerCadenceEvidence: boolean[] = [];

  private lastCap = Number.NaN;
  private lastScaleChange = -Infinity;
  private lastUnhealthyAt = -Infinity;
  private lastDownAt = -Infinity;
  private failedScale: number | undefined;
  private growthBlockedUntil = 0;
  private wasInteractive = false;
  /* Measured-GPU path. */
  /** The scale held when a gesture began, until a step restores it. The
      scale drops while a gesture lasts; climbing back by measurement took
      five or more steps 0.9 s apart. */
  private gestureScale: number | undefined;
  private gestureHeavyFrames = 0;
  /** The scale the last heavy gesture needed. The next one drops to it at
      once instead of descending through three or four steps at 30 fps. */
  private movingScale: number | undefined;
  private heavyCost = 0;
  private heavyCostScale = 0;
  private calmSince: number | undefined;
  private restoreDeadline = 0;
  private lastUpAt = -Infinity;
  private ceilingScale: number | undefined;
  private ceilingUntil = 0;

  constructor(_initialScale: number) {}

  /**
   * Observe every browser rAF, including cap-rejected and skipped callbacks.
   * A faster cadence is accepted quickly. A slower cadence is only accepted
   * from a tight run of consistently spaced callbacks WITH uncongested
   * evidence, so a GPU stall cannot masquerade as a ProMotion 120 -> 60
   * switch and quietly halve the frame budget.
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
    // display as ~131, and the uncapped controller then downscaled chasing a
    // frame rate the display cannot present.
    const sorted = [...this.rafWindow].sort((a, b) => a - b);
    const candidate = sorted[sorted.length >> 1];
    if (candidate < this.displayPeriodMs * 0.92) {
      this.displayPeriodMs = Math.max(MIN_PERIOD_MS, candidate);
    }
  }

  targetFrameMs(fpsCap: number): number {
    const capMs = fpsCap > 0 && fpsCap < 240 ? 1000 / fpsCap : 0;
    return Math.max(MIN_PERIOD_MS, this.displayPeriodMs, capMs);
  }

  /** Rebase response state after resizes, cap changes, mode switches or
      cost-changing parameter edits. Measurement windows are renderer-owned
      and cleared there; here only the pacing and the learned ceiling reset. */
  reset(now: number): void {
    this.lastScaleChange = now;
    this.lastUnhealthyAt = now;
    this.growthBlockedUntil = now + 350;
    this.failedScale = undefined;
    this.gestureScale = undefined;
    this.gestureHeavyFrames = 0;
    this.movingScale = undefined;
    this.ceilingScale = undefined;
  }

  tick(input: QualityTick): QualityDecision {
    const targetMs = Math.min(input.gpuBudgetMs ?? Infinity, this.targetFrameMs(input.fpsCap));
    const none = (): QualityDecision => ({
      changed: false, scale: input.scale, reason: 'none', targetMs,
    });

    if (input.fpsCap !== this.lastCap) {
      const capKnown = Number.isFinite(this.lastCap);
      this.lastCap = input.fpsCap;
      if (capKnown) this.reset(input.now);
    }
    if (this.wasInteractive && !input.interactive) {
      // A ceiling learned under gesture load says nothing about the lighter
      // steady state that follows — forget it on the falling edge so
      // post-gesture recovery can leap instead of waiting out the TTL.
      this.failedScale = undefined;
      this.restoreDeadline = input.now + GESTURE_RESTORE_WINDOW_MS;
    }
    if (input.interactive || input.calm === false) this.calmSince = undefined;
    else this.calmSince ??= input.now;
    if (!input.enabled) this.gestureScale = undefined;
    else if (!this.wasInteractive && input.interactive) {
      // A second gesture before the first one's scale was restored keeps it.
      if (this.gestureScale === undefined) {
        this.gestureHeavyFrames = 0;
        this.heavyCostScale = 0;
      }
      this.gestureScale = Math.max(this.gestureScale ?? 0, input.scale);
    }
    this.wasInteractive = input.interactive;
    if (!input.enabled || !input.allowChanges) return none();
    if (input.gpuBudgetMs !== undefined) {
      const measured = input.timestampMs ?? 0;
      const known = measured > 0 && Number.isFinite(measured);
      const age = input.now - this.lastScaleChange;
      const step = (target: number, reason: QualityDecisionReason): QualityDecision => {
        const next = quantizeScale(target);
        if (Math.abs(next - input.scale) < 0.005) return none();
        if (next > input.scale) this.lastUpAt = input.now;
        this.lastScaleChange = input.now;
        return { changed: true, scale: next, reason, targetMs };
      };

      if (input.interactive && input.heavy) {
        this.gestureHeavyFrames++;
        if (known) { this.heavyCost = measured; this.heavyCostScale = input.scale; }
      }
      const heavyGesture = this.gestureHeavyFrames >= HEAVY_GESTURE_FRAMES;
      if (!input.interactive && this.gestureScale !== undefined) {
        if (this.gestureScale <= input.scale + 0.005) {
          // The gesture lowered nothing: a heavy one needs no lower scale.
          if (heavyGesture) this.movingScale = undefined;
          this.gestureScale = undefined;
        } else if (input.now > this.restoreDeadline) {
          this.gestureScale = undefined; // the frames never calmed down
        }
      }

      // A heavy gesture is under way: drop at once to the scale the last
      // one needed.
      if (input.interactive && heavyGesture && this.movingScale !== undefined
        && this.movingScale < input.scale - 0.005) {
        return step(this.movingScale, 'gesture-start');
      }

      // The gesture is over and the frames have been calm for a while: go
      // back to the scale it started from in one step. A paused still has no
      // frame stream to measure and needs none; a stream must meet the
      // budget at the lowered scale first. If the new view cannot hold the
      // restored scale, a later measurement steps down again.
      const restore = this.gestureScale !== undefined && age >= UP_COOLDOWN_MS
        && this.calmSince !== undefined && input.now - this.calmSince >= GESTURE_RETURN_MS;
      const restored = () => {
        const target = this.gestureScale!;
        if (heavyGesture) {
          // What the next heavy gesture starts from: the scale this one
          // ended at, or a little more if its frames had a lot of room
          // there. Gestures differ in cost, and too low a start only costs
          // resolution while the image moves; too high costs frames.
          const roomy = this.heavyCostScale === input.scale && this.heavyCost > 0
            && Math.sqrt(targetMs * UP_AIM / this.heavyCost) >= 1.25;
          this.movingScale = quantizeScale(
            roomy ? Math.min(target, input.scale * UP_MIN_GAIN) : input.scale);
        }
        this.gestureScale = undefined;
        this.gestureHeavyFrames = 0;
        this.ceilingScale = undefined; // learned in another view
        return step(target, 'gesture-end');
      };
      if (!input.streaming) return restore ? restored() : none();
      if (!known) return none();

      if (measured > targetMs * 1.03) {
        const settling = !input.interactive && input.now - this.lastUpAt < UP_SETTLE_MS;
        if (settling || age < DOWN_COOLDOWN_MS) return none();
        if (!input.interactive) {
          this.ceilingScale = input.scale;
          this.ceilingUntil = input.now + CEILING_TTL_MS;
        }
        return step(Math.max(
          input.scale * 0.8, input.scale * Math.sqrt(targetMs * 0.92 / measured)), 'deadline-miss');
      }
      if (input.interactive) return none();
      if (this.gestureScale !== undefined) return restore ? restored() : none();
      if (age < HEADROOM_COOLDOWN_MS) return none();
      if (this.ceilingScale !== undefined && input.now > this.ceilingUntil) {
        this.ceilingScale = undefined;
      }
      let next = input.scale * Math.min(UP_STEP_LIMIT, Math.sqrt(targetMs * UP_AIM / measured));
      if (this.ceilingScale !== undefined) next = Math.min(next, this.ceilingScale * 0.94);
      return next >= input.scale * UP_MIN_GAIN ? step(next, 'headroom') : none();
    }
    // A thin window (idle resume, capture exit) carries no verdict either way.
    if (!input.streaming || input.completedCount < 8) return none();

    // The device never presents more than it attempts. Under rAF throttling
    // (Low Power Mode, occluded windows) the attempt rate — not the nominal
    // cap — is the reachable budget; and Safari's tardy completion
    // notifications inflate the skip count with phantoms while completions
    // prove the true delivered rate. Judging against min(cap, attempts)
    // absorbs both artifacts: attempts = completions + withheld submissions.
    const targetFps = 1000 / targetMs;
    const attemptsPerSec = input.completedFps + input.skipsPerSec;
    const effTargetFps = Math.min(targetFps, Math.max(attemptsPerSec, 1));
    const effTargetMs = 1000 / effTargetFps;

    // GPU-bound: the skip stream says submissions outpace the GPU, and the
    // completion cadence IS the per-frame cost. Rescale straight onto the
    // budget by the area law, with a floor so one step never craters.
    if (input.skipsPerSec >= BOUND_SKIPS_PER_SEC
      && input.gpuFrameMs > effTargetMs * 1.02
      && input.now - this.lastScaleChange >= DOWN_COOLDOWN_MS) {
      const ideal = input.scale * Math.sqrt((effTargetMs * 0.85) / input.gpuFrameMs);
      const next = quantizeScale(Math.max(ideal, input.scale * 0.66));
      if (next < input.scale - 0.005) {
        this.failedScale = input.scale;
        this.lastDownAt = input.now;
        this.lastScaleChange = input.now;
        this.growthBlockedUntil = input.now + (input.interactive ? 500 : 900);
        return { changed: true, scale: next, reason: 'deadline-miss', targetMs };
      }
    }

    const healthy = input.completedFps >= effTargetFps * HEALTHY_FPS_FRAC;
    if (!healthy) {
      this.lastUnhealthyAt = input.now;
      return none();
    }

    if (input.interactive
      || input.scale >= AUTO_SCALE_MAX - 0.005
      || input.now < this.growthBlockedUntil
      || input.now - this.lastUnhealthyAt < HEALTH_SUSTAIN_MS
      || input.now - this.lastScaleChange < UP_COOLDOWN_MS) return none();

    // Saturated with headroom hidden by vsync. Growth is deliberately
    // opportunistic: with no known ceiling, LEAP (up to double the area
    // budget) and let the measured down-step settle onto the true budget —
    // one overshoot converges in ~2 steps where 8% probing took ten. A
    // recent failure switches to bisection toward that ceiling, and the
    // failure expires so a transient (gesture spike, thermal moment) cannot
    // cap quality forever.
    if (this.failedScale !== undefined
      && input.now - this.lastDownAt > FAILURE_TTL_MS) {
      this.failedScale = undefined;
    }
    let next: number;
    if (this.failedScale === undefined) {
      next = quantizeScale(Math.min(AUTO_SCALE_MAX, input.scale * 2));
    } else if (this.failedScale <= input.scale + 0.015) {
      return none();
    } else {
      next = quantizeScale(Math.min(input.scale * 2, (input.scale + this.failedScale) / 2));
    }
    if (next <= input.scale + 0.005) return none();
    this.lastScaleChange = input.now;
    return { changed: true, scale: next, reason: 'probe', targetMs };
  }
}
