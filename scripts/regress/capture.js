// Playwright function run once per regression case by run.mjs, which replaces
// the CONFIG placeholder below. It drives window.__astraValidation (dev builds
// only), captures frames inside the task that presented them, and returns
// exact fingerprints: a SHA-256 per frame, the escape-direction field with
// frame stamps converted to ages, and the history/repair counters.
async page => {
  const CONFIG = /*CONFIG*/null;
  const [vw, vh] = CONFIG.case.viewport ?? [960, 540];
  const size = page.viewportSize();
  if (!size || size.width !== vw || size.height !== vh) await page.setViewportSize({ width: vw, height: vh });
  await page.waitForFunction(() => window.__astraValidation?.report().ready, null, { timeout: 180000 });
  return await page.evaluate(async ({ c, set, sink, accepted }) => {
    const a = window.__astraValidation;
    const tick = () => new Promise((r) => requestAnimationFrame(r));
    const deadline = (ms, what) => {
      const end = performance.now() + ms;
      return () => { if (performance.now() > end) throw new Error(`timeout: ${what}`); };
    };
    const frames = async (n) => {
      const start = a.report().frame, check = deadline(120000, 'frames');
      while (a.report().frame < start + n) { check(); await tick(); }
    };
    const sha = async (bytes) => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
      (b) => b.toString(16).padStart(2, '0')).join('');
    const text = new TextEncoder();

    // 1. Parameters. Every case starts from the defaults, applies the accepted
    //    configuration in the pre-prune experiment vocabulary (ignored by a
    //    build that no longer has those keys), then the case's own values.
    const p = {
      ...a.defaults(), ...accepted,
      quality: 100, fpsCap: 240, autoOrbit: false, playing: true, taa: true,
      diskFlare: 1.45, smokeOpacity: 1, smokeThickness: 1, rockPopulation: 4,
      // The overlay's shells and tint are off by default; the tools keep them
      // on, as when the references were recorded (the noshells cases switch
      // them off).
      topoHorizon: 0.25, topoErgo: 0.2, ringGlow: 1, ctcTint: 0.5,
      windowStarlight: 1, starFilterWidth: 1,
      ...(c.params ?? {}),
    };
    Object.assign(p, {
      expFlare: p.diskFlare > 1, expFlareScale: Math.max(1, p.diskFlare),
      expSmokeVeil: p.smokeOpacity > 1 || p.smokeThickness > 1,
      expSmokeOpacity: p.smokeOpacity, expSmokeThickness: p.smokeThickness,
      expMoreRocks: true, expRockPopulation: p.rockPopulation,
      expWindowStarBrightness: p.windowStarlight, expWindowStarFilter: p.starFilterWidth,
    });
    a.set(p);
    a.debris(!c.hideDebris);
    // Atomic slot allocation makes the rock draw order, and so its blending,
    // differ between runs; the ordered mode makes frames exactly repeatable.
    a.orderedRocks(!c.unordered);

    // 2. Settle at a neutral pose until every asynchronously compiled
    //    pipeline is in use. A pinned renderer submits every frame, so
    //    counting frames is counting real work.
    const NEUTRAL = { yaw: 0.3, pitch: 0.2, dist: 30, lookYaw: 0, lookPitch: 0 };
    a.pin(NEUTRAL, 0, 'exact');
    {
      let calm = 0;
      const check = deadline(240000, 'settle');
      while (calm < 8) {
        await frames(1); check();
        const r = a.report();
        const busy = r.pending || (p.starDens > 0.001 && r.starCatalog && r.starCatalog.ready === false);
        calm = busy ? 0 : calm + 1;
      }
    }

    // 3. Fixed warm-up. A pin resets the history but not everything a frame
    //    reads from its predecessor (the previous ray field, the rock layers'
    //    previous depth span), and those depend on the jitter phase of the
    //    frame before. So align the frame counter, then render exactly eight
    //    pinned neutral frames: the case always follows the same predecessor,
    //    and its first frame has refresh phase (frame & 7) zero.
    {
      const check = deadline(60000, 'align');
      while (a.report().frame % 32 !== 0) { check(); await tick(); }
    }
    a.pin(NEUTRAL, 0, 'exact');
    await a.burst(8);

    // 4. Still in the task of the last warm-up frame: pin and capture, so the
    //    first captured frame is the history-reset frame of this case.
    const time = c.time ?? 3.7;
    let burst;
    if (c.kind === 'seq') { a.pin(c.poses[0], time, 'parked'); burst = a.sequence(c.poses, 1 / 60); }
    else { a.pin(c.pose, time, c.kind); burst = a.burst(c.n ?? 3); }
    const captured = await burst;
    // Still inside the last captured frame's task: read back before another frame runs.
    const lastStamp = a.report().frameStamp;
    const pending = [a.rayWords(), a.historyCounts?.(), a.points?.(), a.rockCounts?.(), c.deep ? a.buckets?.() : undefined];
    const [rays, history, points, rocks, buckets] = await Promise.all(pending);

    // 5. Fingerprints.
    const frameHashes = [];
    const saved = [];
    for (let i = 0; i < captured.length; i++) {
      const png = captured[i].png;
      frameHashes.push(await sha(text.encode(png)));
      if (captured.length <= 4 || i % 4 === 3 || i === captured.length - 1) {
        const name = `${set}/${c.name}-${String(i).padStart(2, '0')}.png`;
        const response = await fetch(`${sink}/save?name=${encodeURIComponent(name)}`, { method: 'POST', body: png });
        if (!response.ok) throw new Error(`sink refused ${name}`);
        saved.push(i);
      }
    }
    // Ray words: .x packed direction; .y flags, with the 16-bit frame stamp
    // replaced by its age relative to the last frame (stamps differ per run).
    const field = new Uint32Array(rays.width * rays.height * 2);
    for (let y = 0; y < rays.height; y++) for (let x = 0; x < rays.width; x++) {
      const k = y * rays.rowStride + x * 2, word = rays.words[k + 1], s = word >>> 16;
      const age = s === 0 ? 0xffff : (lastStamp - s + 65535) % 65535;
      field[(y * rays.width + x) * 2] = rays.words[k];
      field[(y * rays.width + x) * 2 + 1] = ((age << 16) | (word & 0xffff)) >>> 0;
    }
    const report = a.report();
    return JSON.stringify({
      name: c.name, kind: c.kind, frames: captured.length, frameHashes, saved,
      sim: [report.width, report.height],
      // Diagnostics, not compared: absolute frame ids and material times.
      trace: { frameIds: captured.map((f) => f.frame), times: captured.map((f) => +f.time.toFixed(6)) },
      rays: { hash: await sha(field), valid: rays.valid, never: rays.never, gated: rays.gated, fresh: rays.fresh, regions: rays.regions },
      history: history ?? null, points: points ?? null, rocks: rocks ?? null, buckets: buckets ?? null,
      errors: report.errors,
    });
  }, { c: CONFIG.case, set: CONFIG.set, sink: CONFIG.sink, accepted: CONFIG.accepted });
}
