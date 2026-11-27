import { create } from 'zustand';
import { createJSONStorage, persist, type StateStorage } from 'zustand/middleware';
import type { SimParams, SimStats } from '../engine/types';
import { SPIN_CHARGE_CAP, maxChargeFor, maxSpinFor } from '../engine/physics';

export const DEFAULT_PARAMS: SimParams = {
  // mirrors the Eternal preset exactly so it highlights on first visit: the
  // Gargantua scene with the maximal extension switched on
  spin: 0.98, charge: 0, extension: true,
  diskOut: 15, diskH: 0.055, diskTemp: 5600,
  diskBright: 1.15, diskSpeed: 0.55, diskHaze: 0.62,
  diskFlare: 1.45, smokeOpacity: 1, smokeThickness: 1, rockPopulation: 4,
  playing: true, beaming: true, redshift: true,
  starDens: 0.8, windowStarlight: 1, starFilterWidth: 1,
  galBright: 0.75, galTilt: 14, nebDens: 1.4, nebSize: 2, nebCount: 3,
  quality: 0, fov: 55, taa: true,
  bloom: 0.7, exposure: 1.05, fpsCap: 60, autoOrbit: true,
  captureScale: 1, photoSamples: 64, clipSeconds: 5, clipFps: 30, clipSamples: 8,
  // Topology overlay: only the ring singularity glow is on by default; the
  // horizon and ergosurface shells and the time-machine tint are at 0. The
  // grid and edge values are the look the shells take when their sliders
  // are raised.
  topoHorizon: 0, topoErgo: 0, topoGrid: 0.6, topoEdge: 1.2,
  ringGlow: 1, ringWidth: 0.02, ctcTint: 0,
};

/* Bumped when a default changes in a way saved settings must follow once:
   merge() resets the affected parameters of a blob saved under an older
   revision. 3: the shells and the time-machine tint of the topology overlay
   are off by default, the ring glow stays on (2026-11-12). Revision 2 had
   the glow off as well; it was never published. */
const DEFAULTS_REVISION = 3;

/* Numeric knobs clamp to their slider ranges on load — a stale or corrupt
   blob must never resurrect an out-of-range value. */
const PARAM_RANGE: [keyof SimParams, number, number][] = [
  ['spin', 0, 0.98], ['charge', 0, 0.98],
  ['topoHorizon', 0, 1], ['topoErgo', 0, 1], ['topoGrid', 0, 2], ['topoEdge', 0, 3],
  ['ringGlow', 0, 4], ['ringWidth', 0.002, 0.2], ['ctcTint', 0, 1],
  ['diskFlare', 1, 2], ['smokeOpacity', 1, 3], ['smokeThickness', 1, 1.8], ['rockPopulation', 1, 8],
  ['windowStarlight', 0.25, 4], ['starFilterWidth', 0.5, 2],
];

/* The six parameters that replaced the experiment switches. Scripts (the
   validation hook's set) reach them without a slider, so set() clamps them
   to the same ranges merge() applies on load, and keeps the rock
   population, which multiplies GPU buffer sizes, a whole number. */
const TUNABLE_KEYS: ReadonlySet<keyof SimParams> = new Set<keyof SimParams>([
  'diskFlare', 'smokeOpacity', 'smokeThickness', 'rockPopulation',
  'windowStarlight', 'starFilterWidth',
]);
const TUNABLE_RANGE = PARAM_RANGE.filter(([key]) => TUNABLE_KEYS.has(key));

function clampTunables(params: SimParams): SimParams {
  const next = { ...params, rockPopulation: Math.round(params.rockPopulation) };
  const rec = next as unknown as Record<string, number>;
  for (const [key, lo, hi] of TUNABLE_RANGE) rec[key] = Math.min(hi, Math.max(lo, rec[key]));
  return next;
}

/** Spin and charge share one sub-extremality budget. The parameter being
    changed yields (its slider max already reflects the other one), so a
    preset that pins both, or a stale blob, still lands inside the cap. */
export function constrainSpinCharge(next: SimParams, patch: Partial<SimParams>): SimParams {
  if (next.spin * next.spin + next.charge * next.charge <= SPIN_CHARGE_CAP) return next;
  if ('charge' in patch && !('spin' in patch)) return { ...next, charge: maxChargeFor(next.spin) };
  return { ...next, spin: maxSpinFor(next.charge) };
}

export interface SecOpen {
  presets: boolean; space: boolean; disk: boolean; env: boolean; render: boolean;
}

/** Live progress of a running still/clip capture, driving the modal overlay. */
export interface CaptureStatus {
  kind: 'photo' | 'video';
  done: number;
  total: number;
  phase: 'render' | 'encode' | 'error';
  error?: string;
}

/** The last finished capture: an object URL of the file, kept until the next
    capture so that it can be saved again. */
export interface FinishedCapture {
  url: string;
  name: string;
  bytes: number;
}

const STORE_KEY = 'astra.params.v1';

/** Responsive layout mode, matching the prototype's breakpoints. */
export function layoutMode(w: number, h: number): 'desktop' | 'portrait' | 'landscape' {
  if (Math.min(w, h) >= 560) return 'desktop';
  return w > h ? 'landscape' : 'portrait';
}

/* First visit on a small screen: start with the panel closed and only the
   first section expanded, like the prototype — otherwise the bottom sheet
   buries the simulation before the user ever sees it. */
const firstVisitMobile = (() => {
  try {
    return !localStorage.getItem(STORE_KEY)
      && layoutMode(window.innerWidth, window.innerHeight) !== 'desktop';
  } catch { return false; }
})();

/* ——— volatile per-session state: never persisted, high update rate ——— */

interface VolatileStore {
  stats: SimStats;
  offCenter: boolean;
  hintDone: boolean;
  activeSec: string;
  /** Startup progress 0..1 driving the loading ring; 1 = first frame shown. */
  loadProgress: number;
  capture: CaptureStatus | null;
  lastCapture: FinishedCapture | null;
  setStats: (s: SimStats) => void;
  setOffCenter: (v: boolean) => void;
  setHintDone: () => void;
  setActiveSec: (v: string) => void;
  setLoadProgress: (v: number) => void;
  setCapture: (v: CaptureStatus | null) => void;
  setLastCapture: (v: FinishedCapture | null) => void;
}

export const useVolatile = create<VolatileStore>()((set, get) => ({
  stats: {
    fps: 0, p95Ms: 0, simW: 0, simH: 0, resScale: 0,
  },
  offCenter: false,
  hintDone: false,
  activeSec: 'presets',
  loadProgress: 0,
  capture: null,
  lastCapture: null,
  setStats: (stats) => {
    const p = get().stats;
    if (p.fps !== stats.fps || p.p95Ms !== stats.p95Ms
      || p.simW !== stats.simW || p.simH !== stats.simH
      || p.resScale !== stats.resScale || p.gpuFrameMs !== stats.gpuFrameMs
      || p.gpuMarchMs !== stats.gpuMarchMs) {
      set({ stats });
    }
  },
  setOffCenter: (offCenter) => { if (get().offCenter !== offCenter) set({ offCenter }); },
  setHintDone: () => { if (!get().hintDone) set({ hintDone: true }); },
  setActiveSec: (activeSec) => { if (get().activeSec !== activeSec) set({ activeSec }); },
  setLoadProgress: (v) => {
    const cur = get().loadProgress;
    // Monotonic within one startup; a large drop is a new cycle (device-loss
    // recovery restarts init and the ring honestly starts over).
    if (v > cur || v < cur - 0.5) set({ loadProgress: v });
  },
  setCapture: (capture) => set({ capture }),
  setLastCapture: (lastCapture) => set({ lastCapture }),
}));

/* ——— persisted state, written through a trailing-edge debounce ——— */

interface SimStore {
  params: SimParams;
  panelOpen: boolean;
  secOpen: SecOpen;
  set: (patch: Partial<SimParams>) => void;
  setPanelOpen: (v: boolean) => void;
  toggleSec: (k: keyof SecOpen) => void;
}

let saveTimer = 0;
let pendingSave: [string, string] | null = null;
const flushSave = () => {
  if (!pendingSave) return;
  try { localStorage.setItem(pendingSave[0], pendingSave[1]); } catch { /* quota */ }
  pendingSave = null;
};
window.addEventListener('pagehide', flushSave);
document.addEventListener('visibilitychange', () => { if (document.hidden) flushSave(); });

const debouncedStorage: StateStorage = {
  getItem: (n) => localStorage.getItem(n),
  removeItem: (n) => localStorage.removeItem(n),
  setItem: (n, v) => {
    pendingSave = [n, v];
    window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(flushSave, 400);
  },
};

export const useSim = create<SimStore>()(
  persist(
    (set) => ({
      params: DEFAULT_PARAMS,
      panelOpen: !firstVisitMobile,
      secOpen: firstVisitMobile
        ? { presets: true, space: false, disk: false, env: false, render: false }
        : { presets: true, space: true, disk: true, env: true, render: true },
      set: (patch) => set((s) => ({
        params: constrainSpinCharge(clampTunables({ ...s.params, ...patch }), patch),
      })),
      setPanelOpen: (v) => set({ panelOpen: v }),
      toggleSec: (k) => set((s) => ({ secOpen: { ...s.secOpen, [k]: !s.secOpen[k] } })),
    }),
    {
      name: STORE_KEY,
      // No persist version or migrations: the store ships public in this
      // shape, so there is no legacy user base to migrate (pre-launch dev
      // blobs version-mismatch and are simply discarded). Forward
      // compatibility lives entirely in merge(): unknown keys are dropped,
      // missing keys fall back to defaults, out-of-range values clamp.
      storage: createJSONStorage(() => debouncedStorage),
      partialize: (s) => ({
        params: s.params, panelOpen: s.panelOpen, secOpen: s.secOpen,
        defaults: DEFAULTS_REVISION,
      }),
      merge: (persisted, current) => {
        const p = persisted as (Partial<SimStore> & { defaults?: number }) | undefined;
        if (!p || typeof p !== 'object') return current;
        const params = { ...current.params };
        for (const k in p.params ?? {}) {
          const key = k as keyof SimParams;
          if (key in params && typeof p.params![key] === typeof params[key]) {
            (params as Record<string, unknown>)[key] = p.params![key];
          }
        }
        // One-time migration of the retired experiment knobs to the
        // parameters that replaced them, only where the new key is absent.
        // It serves development blobs only: no release ever saved exp* keys.
        const saved = (p.params && typeof p.params === 'object'
          ? p.params
          : {}) as Record<string, unknown>;
        const num = (v: unknown) => (typeof v === 'number' ? v : undefined);
        const migrate = (key: keyof SimParams, value: number | undefined) => {
          if (!(key in saved) && value !== undefined) {
            (params as Record<string, unknown>)[key] = value;
          }
        };
        migrate('diskFlare', saved.expFlare === false ? 1 : num(saved.expFlareScale));
        migrate('smokeOpacity', saved.expSmokeVeil === true ? num(saved.expSmokeOpacity) : 1);
        migrate('smokeThickness', saved.expSmokeVeil === true ? num(saved.expSmokeThickness) : 1);
        migrate('rockPopulation', saved.expMoreRocks === true ? num(saved.expRockPopulation) : 4);
        migrate('windowStarlight', num(saved.expWindowStarBrightness));
        migrate('starFilterWidth', num(saved.expWindowStarFilter));
        // Settings saved before the shells and the tint went off by default
        // (every load saves the defaults back, so that is any earlier visit)
        // take the new default once; the sliders bring them back.
        const revision = typeof p.defaults === 'number' ? p.defaults : 1;
        if (revision < 2) {
          params.topoHorizon = current.params.topoHorizon;
          params.topoErgo = current.params.topoErgo;
          params.ctcTint = current.params.ctcTint;
        }
        // Development browsers saved revision 2 with the glow off.
        if (revision === 2) params.ringGlow = current.params.ringGlow;
        // guard against corrupt/legacy values that pass the typeof check
        params.diskH = Math.min(0.2, Math.max(0, params.diskH));
        params.nebDens = Math.min(2, Math.max(0, params.nebDens));
        params.nebCount = Math.min(10, Math.max(0, Math.round(params.nebCount)));
        params.nebSize = Math.min(2.5, Math.max(0.3, params.nebSize));
        params.rockPopulation = Math.round(params.rockPopulation);
        // quality: 0 = auto, else render scale % of native
        params.quality = Math.min(100, Math.max(0, Math.round(params.quality)));
        const rec = params as unknown as Record<string, number>;
        for (const [k, lo, hi] of PARAM_RANGE) rec[k] = Math.min(hi, Math.max(lo, rec[k]));
        return {
          ...current,
          params: constrainSpinCharge(params, { charge: params.charge }),
          panelOpen: typeof p.panelOpen === 'boolean' ? p.panelOpen : current.panelOpen,
          secOpen: { ...current.secOpen, ...(p.secOpen ?? {}) },
        };
      },
    },
  ),
);
