import { useEffect, useRef, useState } from 'react';
import { BlackHoleRenderer } from '../engine/renderer';
import { useSim, useVolatile, DEFAULT_PARAMS } from '../state/store';
import { engineRef } from './engineRef';

export function SimView() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [error, setError] = useState<string | null>(null);
  const params = useSim((s) => s.params);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const engine = new BlackHoleRenderer(canvas, useSim.getState().params);
    engineRef.current = engine;
    // Development builds expose the validation hooks the regression tools
    // in scripts/regress/ drive (docs/RENDERER.md, "Checking a change").
    if (import.meta.env.DEV) window.__astraValidation = {
      set: (patch) => useSim.getState().set(patch),
      params: () => useSim.getState().params,
      defaults: () => ({ ...DEFAULT_PARAMS }),
      report: () => engine.validationReport(),
      approximate: (allow) => engine.validationApproximate(allow),
      orderedRepairs: () => engine.validationOrderedRepairs(),
      historyCounts: () => engine.validationHistoryCounts(),
      rockCounts: () => engine.validationRockCounts(),
      buckets: () => engine.validationBuckets(),
      burst: (count) => engine.validationBurstFrames(count),
      sequence: (poses, delta) => engine.validationSequence(poses, delta),
      benchmark: (poses, delta) => engine.validationBenchmark(poses, delta),
      rays: () => engine.validationRays(),
      rawRays: () => engine.validationRays(false, true),
      starCatalog: () => engine.validationStarCatalog(),
      starFilter: () => engine.validationStarFilter(),
      rayWords: () => engine.validationRays(true),
      points: (rect) => engine.validationPoints(rect),
      medium: (bright) => engine.validationMedium(bright),
      poisonPoint: (x, y) => engine.validationPoisonPoint(x, y),
      debris: (visible) => engine.validationDebris(visible),
      orderedRocks: (ordered) => engine.validationRockOrder(ordered),
      resetTiming: () => engine.validationResetTiming(),
      pin: (pose, time, mode) => engine.validationPin(pose, time, mode),
      png: () => engine.validationPng(),
    };
    engine.onStats = (s) => useVolatile.getState().setStats(s);
    engine.onError = (m) => {
      setError(m);
      // The loading overlay must never cover the error explanation.
      useVolatile.getState().setLoadProgress(1);
    };
    engine.onReady = () => setError(null);
    engine.onProgress = (f) => useVolatile.getState().setLoadProgress(f);
    engine.camera.onInteract = () => useVolatile.getState().setHintDone();
    engine.camera.attach(canvas);
    void engine.start();
    const ro = new ResizeObserver(() => engine.resize());
    ro.observe(canvas);
    const offCenterTimer = setInterval(() => {
      useVolatile.getState().setOffCenter(engine.camera.offCenter);
    }, 300);
    return () => {
      clearInterval(offCenterTimer);
      ro.disconnect();
      engine.dispose();
      engineRef.current = null;
      if (import.meta.env.DEV) delete window.__astraValidation;
    };
  }, []);

  useEffect(() => {
    engineRef.current?.setParams(params);
  }, [params]);

  return (
    <>
      {/* Sized to the LARGE viewport, not the root box: in-browser iOS 26
          never cedes the status-bar band to a page, but the region behind
          the floating bottom bar (lvh − svh) is paintable — normal content
          flows behind the glass. Oversizing the canvas keeps that band
          rendered at all times; the HUD stays in the small viewport. On
          desktop lvh equals the viewport, so this is identical there. */}
      <canvas ref={canvasRef} className="absolute left-0 top-0 block h-lvh w-lvw" />
      {error && (
        <div className="absolute inset-0 flex items-center justify-center bg-ground p-8 text-center text-[13px] leading-relaxed text-neutral-500">
          <div className="max-w-xl whitespace-pre-line">{error}</div>
        </div>
      )}
    </>
  );
}


declare global {
  interface Window {
    __astraValidation?: {
      set: (patch: Partial<import('../engine/types').SimParams>) => void;
      params: () => import('../engine/types').SimParams;
      defaults: () => import('../engine/types').SimParams;
      report: () => ReturnType<BlackHoleRenderer['validationReport']>;
      approximate: (allow: boolean) => void;
      orderedRepairs: () => ReturnType<BlackHoleRenderer['validationOrderedRepairs']>;
      historyCounts: () => ReturnType<BlackHoleRenderer['validationHistoryCounts']>;
      rockCounts: () => ReturnType<BlackHoleRenderer['validationRockCounts']>;
      buckets: () => ReturnType<BlackHoleRenderer['validationBuckets']>;
      burst: (count?: number) => ReturnType<BlackHoleRenderer['validationBurstFrames']>;
      sequence: (poses: import('../engine/camera').CameraState[], delta?: number) =>
        ReturnType<BlackHoleRenderer['validationSequence']>;
      benchmark: (poses: import('../engine/camera').CameraState[], delta?: number) =>
        ReturnType<BlackHoleRenderer['validationBenchmark']>;
      rays: () => ReturnType<BlackHoleRenderer['validationRays']>;
      rawRays: () => ReturnType<BlackHoleRenderer['validationRays']>;
      starCatalog: () => ReturnType<BlackHoleRenderer['validationStarCatalog']>;
      starFilter: () => ReturnType<BlackHoleRenderer['validationStarFilter']>;
      rayWords: () => ReturnType<BlackHoleRenderer['validationRays']>;
      points: (rect?: [number, number, number, number]) =>
        ReturnType<BlackHoleRenderer['validationPoints']>;
      medium: (bright?: number) => ReturnType<BlackHoleRenderer['validationMedium']>;
      poisonPoint: (x: number, y: number) => Promise<number>;
      debris: (visible: boolean) => void;
      orderedRocks: (ordered: boolean) => void;
      resetTiming: () => void;
      pin: (
        pose?: import('../engine/camera').CameraState,
        time?: number,
        mode?: 'off' | 'exact' | 'parked' | 'moving',
      ) => void;
      png: () => Promise<string>;
    };
  }
}
