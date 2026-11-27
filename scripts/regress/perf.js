// Playwright function run once per performance workload by run.mjs (which
// replaces the CONFIG placeholder). Returns the GPU-timestamp medians of the
// renderer's own per-pass profiler for one pinned, repeatable workload.
// Timings are whole-pass GPU durations, not rAF intervals.
async page => {
  const CONFIG = /*CONFIG*/null;
  const [vw, vh] = CONFIG.work.viewport;
  const size = page.viewportSize();
  if (!size || size.width !== vw || size.height !== vh) await page.setViewportSize({ width: vw, height: vh });
  await page.waitForFunction(() => window.__astraValidation?.report().ready, null, { timeout: 180000 });
  return await page.evaluate(async ({ w, accepted }) => {
    const a = window.__astraValidation;
    const tick = () => new Promise((r) => requestAnimationFrame(r));
    const frames = async (n) => {
      const start = a.report().frame, end = performance.now() + 240000;
      while (a.report().frame < start + n) { if (performance.now() > end) throw new Error('timeout: frames'); await tick(); }
    };
    const p = {
      ...a.defaults(), ...accepted,
      quality: 100, fpsCap: 240, autoOrbit: false, playing: true, taa: true,
      diskFlare: 1.45, smokeOpacity: 1, smokeThickness: 1, rockPopulation: 4,
      // The overlay's shells and tint are off by default; the tools keep them
      // on, as when the references were recorded (the noshells cases switch
      // them off).
      topoHorizon: 0.25, topoErgo: 0.2, ringGlow: 1, ctcTint: 0.5,
      windowStarlight: 1, starFilterWidth: 1,
      ...(w.params ?? {}),
    };
    Object.assign(p, {
      expFlare: p.diskFlare > 1, expFlareScale: Math.max(1, p.diskFlare),
      expSmokeVeil: p.smokeOpacity > 1 || p.smokeThickness > 1,
      expSmokeOpacity: p.smokeOpacity, expSmokeThickness: p.smokeThickness,
      expMoreRocks: true, expRockPopulation: p.rockPopulation,
      expWindowStarBrightness: p.windowStarlight, expWindowStarFilter: p.starFilterWidth,
    });
    a.set(p);
    a.debris(true);
    a.orderedRocks(false);
    a.pin(w.pose, 3.7, 'exact');
    { let calm = 0; while (calm < 8) { await frames(1); calm = a.report().pending ? 0 : calm + 1; } }

    const step = (pose, i) => {
      const q = { ...pose };
      for (const k in (w.step ?? {})) { if (k === 'distMul') q.dist *= w.step[k] ** i; else q[k] += w.step[k] * i; }
      return q;
    };
    let report;
    if (w.kind === 'sequence') {
      // Real camera motion: warm the history along the path, then measure its continuation.
      const warm = Array.from({ length: 48 }, (_, i) => step(w.pose, i));
      const measured = Array.from({ length: w.frames }, (_, i) => step(w.pose, 48 + i));
      a.pin(w.pose, 3.7, 'parked');
      await a.benchmark(warm, 1 / 60);
      a.resetTiming();
      report = await a.benchmark(measured, 1 / 60);
      // The profiler's readbacks trail the frames; let them land.
      await frames(4);
      report = a.report();
    } else {
      a.pin(w.pose, 3.7, w.kind);
      await frames(48);
      a.resetTiming();
      await frames(w.frames);
      report = a.report();
    }
    const round = (v) => Math.round(v * 100) / 100;
    const passes = Object.fromEntries(Object.entries(report.gpu.passes).map(([k, v]) => [k, round(v)]).sort((x, y) => y[1] - x[1]));
    const frameTimes = report.gpu.samples.map((s) => s.frameMs).sort((x, y) => x - y);
    return JSON.stringify({
      name: w.name, sim: [report.width, report.height], samples: report.gpu.count,
      frameMs: round(report.gpu.frameMs),
      p10: round(frameTimes[Math.floor(frameTimes.length * 0.1)] ?? 0), p90: round(frameTimes[Math.floor(frameTimes.length * 0.9)] ?? 0),
      passes, history: await a.historyCounts?.() ?? null, errors: report.errors,
    });
  }, { w: CONFIG.work, accepted: CONFIG.accepted });
}
