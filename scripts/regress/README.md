# Rendering regression tools

These drive a development build through `window.__astraValidation` in headless
Chrome (`playwright-cli` must be on the PATH) and write to the git-ignored
`artifacts/regress/`. Each command starts its own dev server on the working
tree unless `--url` points at one that is already running.

| Command | Use it for |
|---|---|
| `node scripts/regress/run.mjs record <set> [--strict]` | Recording a reference before a change. |
| `node scripts/regress/run.mjs check <set> [--noise <set>,…] [--strict] [--only <text>] [--params '{…}']` | Proving a change did not alter the output. Records the working tree as `work` and compares. `--params` lays extra parameters over every case, for example to prove a new switch changes nothing while it is off. |
| `node scripts/regress/run.mjs compare <setA> <setB> [--noise …]` | Comparing two existing recordings. |
| `node scripts/regress/run.mjs perf <label> [--only <regex>] [--params '{…}']` | Per-pass GPU timings of pinned workloads at native size. |
| `node scripts/regress/quality.mjs <label> [--only <regex>] [--params '{…}']` | PSNR against converged exact stills along eight camera paths, for changes that are meant to alter the image. The stills are rendered by the build under test: a change to the temporal blend moves its own reference, so pin the blend for the stills when testing one. |
| `node scripts/regress/where.mjs <setA> <setB> <frame.png>` | Locating the pixels that differ between two saved frames. |

## What a recording contains

`cases.mjs` lists 78 cases: exact frames and pose sequences (orbit, zoom, pan,
pitch, drift, parked) over several scenes, viewports and parameter values.
For each case `capture.js` stores a SHA-256 of every frame, the
escape-direction field with frame stamps converted to ages, the history and
repair counters, and rock counts. A comparison is exact: one differing bit
fails the case.

## Three things to know

1. **Use `--strict` for refactors.** Metal compiles shaders with relaxed math,
   so any edit to a shader's text, even deleting code that cannot run, shifts
   rounding and with it the image. `--strict` compiles every shader with
   Chrome's `strictMath` option; under it a behavior-preserving edit stays
   bit-identical. Strict and relaxed recordings are not comparable with each
   other, so keep one reference of each kind.
2. **Rocks are drawn in a fixed order during captures.** Production allocates
   rock record slots with an atomic counter, so the draw order, and the
   blending of overlapping rock edges, changes on every run. The
   `orderedRocks` validation switch pins it. The four `unordered-*` cases run
   the production order and are compared statistically.
3. **Record the reference twice and pass the second as `--noise`.** A frame is
   allowed to differ only where two recordings of the reference differ on that
   same frame. Today that covers the `unordered-*` cases and one known
   one-pixel difference in the first frame after switching TAA off.

## Typical session

```sh
node scripts/regress/run.mjs record before --strict
node scripts/regress/run.mjs record before2 --strict
# … edit …
node scripts/regress/run.mjs check before --noise before2 --strict
node scripts/regress/run.mjs perf after
```

Do not edit any file in the working tree while a run is in progress, docs
included: the dev server reloads the page mid-capture and the case fails
with "Execution context was destroyed". A single interrupted case can be
re-recorded with `record <set> --only <case>`, except the `taaoff-*` cases,
whose first frame depends on what ran before them.
