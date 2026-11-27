// Playwright function run by quality.mjs (which replaces the CONFIG
// placeholder). Either plays a pose sequence and saves selected frames, or
// renders converged exact stills at given poses and material times.
async page => {
  const CONFIG = /*CONFIG*/null;
  await page.setViewportSize({ width: 960, height: 540 });
  await page.waitForFunction(() => window.__astraValidation?.report().ready, null, { timeout: 180000 });
  return await page.evaluate(async ({ c, sink, accepted }) => {
    const a = window.__astraValidation;
    const tick = () => new Promise((r) => requestAnimationFrame(r));
    const frames = async (n) => {
      const start = a.report().frame, end = performance.now() + 240000;
      while (a.report().frame < start + n) { if (performance.now() > end) throw new Error('timeout: frames'); await tick(); }
    };
    const save = async (name, png) => {
      const response = await fetch(`${sink}/save?name=${encodeURIComponent(name)}`, { method: 'POST', body: png });
      if (!response.ok) throw new Error(`sink refused ${name}`);
    };
    // Same parameter protocol as capture.js: defaults, the accepted
    // configuration in the pre-prune vocabulary (ignored by a pruned build),
    // fixed knobs, then the variant under test.
    const p = {
      ...a.defaults(), ...accepted,
      quality: 100, fpsCap: 240, autoOrbit: false, playing: true, taa: true,
      diskFlare: 1.45, smokeOpacity: 1, smokeThickness: 1, rockPopulation: 4, windowStarlight: 1, starFilterWidth: 1,
      // The overlay's shells and tint are off by default; the tools keep them on, as in every earlier score.
      topoHorizon: 0.25, topoErgo: 0.2, ringGlow: 1, ctcTint: 0.5,
      ...(c.params ?? {}),
    };
    Object.assign(p, {
      expFlare: p.diskFlare > 1, expFlareScale: Math.max(1, p.diskFlare),
      expSmokeVeil: p.smokeOpacity > 1 || p.smokeThickness > 1, expSmokeOpacity: p.smokeOpacity, expSmokeThickness: p.smokeThickness,
      expMoreRocks: true, expRockPopulation: p.rockPopulation,
      expWindowStarBrightness: p.windowStarlight, expWindowStarFilter: p.starFilterWidth,
    });
    a.set(p);
    a.debris(true);
    a.orderedRocks(true);
    const NEUTRAL = { yaw: 0.3, pitch: 0.2, dist: 30, lookYaw: 0, lookPitch: 0 };
    a.pin(NEUTRAL, 0, 'exact');
    { let calm = 0; while (calm < 8) { await frames(1); calm = a.report().pending ? 0 : calm + 1; } }
    while (a.report().frame % 32 !== 0) await tick();
    a.pin(NEUTRAL, 0, 'exact');
    await a.burst(8);
    const out = { name: c.name, frames: [] };
    if (c.truth) {
      // Converged exact stills: the temporal resolve averaged over 24 jittered exact frames.
      for (const t of c.truth) {
        a.pin(t.pose, t.time, 'exact');
        const shots = await a.burst(24);
        await save(`${c.name}-${String(t.index).padStart(2, '0')}.png`, shots[shots.length - 1].png);
        out.frames.push({ index: t.index });
      }
    } else {
      a.pin(c.poses[0], 3.7, 'parked');
      const shots = await a.sequence(c.poses, 1 / 60);
      const history = await a.historyCounts?.();
      for (const i of c.keep) {
        await save(`${c.name}-${String(i).padStart(2, '0')}.png`, shots[i].png);
        out.frames.push({ index: i, time: shots[i].time, pose: shots[i].pose });
      }
      out.history = history ? { fresh: history.fresh, reprojected: history.reprojected, repaired: history.repaired } : null;
    }
    out.errors = a.report().errors;
    return JSON.stringify(out);
  }, { c: CONFIG.case, sink: CONFIG.sink, accepted: CONFIG.accepted });
}
