# Astra · black hole observatory

A real-time WebGPU renderer of a rotating, charged (Kerr–Newman) black hole
with a volumetric accretion disk, a field of orbiting rocks and a lensed
star field. Live at **<https://astra.zeruic.me>**.

Every pixel is a photon traced backwards through the curved spacetime. The
disk is integrated along the bent ray, so it is lensed, Doppler-beamed and
redshifted by construction. With the maximal extension switched on, rays
that cross the horizon are continued through the interior: past the inner
horizon, through the ring, and out into the other universe and the
antiverse that the eternal solution contains.

The code was written with AI coding agents. The names and the comments
are kept as they were written, reasons and measurements included: if a
technique here is useful to you, point your own agent at the files named
below.

## Run it

```sh
npm install
npm run dev        # http://localhost:5199
npm run build      # type check and production build into dist/
```

The site is `dist/` served as static files. `wrangler.jsonc` is the
configuration of the hosted copy (Cloudflare Workers static assets).

It needs a browser with WebGPU and a secure context (`https://`, or
`http://localhost` on the machine that serves it). For a phone on the same
network, `npm run dev:https` sets up a local certificate authority and
prints the addresses to open; read the notes it prints before trusting it.

## Controls

Drag to orbit · Shift-drag (or two fingers) to look around · scroll or pinch
to zoom · double-click to reset the view. Everything else is in the
parameters panel; the camera button takes photographs and records clips at
the size of the view. Settings persist in the browser.

## Where to read

| Read | For |
|---|---|
| `src/engine/renderer.ts` | Device setup, targets, pipelines, and `frame()`, which is the whole frame graph. Start here. |
| `src/engine/tuning.ts` | Every fixed tuning number, named and commented. |
| `src/engine/wgsl/geodesic.ts`, `inline-volume.ts` | The tracer and the march: per ray, the geodesic integration and the substeps of the disk medium inside each chord. |
| `src/engine/wgsl/extension.ts` | The interior continuation through both horizons. |
| `src/engine/wgsl/material-reproject.ts`, `src/engine/temporal-material.ts` | Reprojection of the medium history, and the choice of pixels that must be re-traced. |
| `src/engine/repair-queue.ts`, `ordered-repairs.ts` | The GPU queue of pixels to re-trace exactly. |
| `src/engine/wgsl/debris*.ts`, `src/engine/debris-depth.ts` | The rocks. |
| `src/engine/stable-star-field.ts`, `star-catalog.ts`, `wgsl/post.ts` | Stars, temporal resolve, bloom and the final composite. |
| `src/engine/auto-quality.ts`, `gpu-profiler.ts` | The render-scale governor and the GPU timestamps it reads. |
| `src/engine/observer.ts`, `physics.ts` | Coordinates, units, the observer frame and the analytic Kerr–Newman quantities. |
| [`scripts/regress/README.md`](scripts/regress/README.md) | The regression, timing and quality tools. |

Some comments point at files under `docs/` (a development log and design
notes). Those are working records of the development repository and are
not part of this release.

## Techniques that may be worth taking

- **Tracing a fraction of the pixels.** One eighth of the pixels are traced
  per frame (1/32 while idle). The rest carry last frame's medium, found by
  solving where each pixel's scattering point was on screen
  (`src/engine/wgsl/material-reproject.ts`).
- **An exact repair queue.** Pixels whose history cannot be trusted are
  queued on the GPU, sorted into tiles and re-traced exactly in the same
  frame (`src/engine/repair-queue.ts`, `ordered-repairs.ts`).
- **The interior of a Kerr–Newman black hole without coordinate trouble.**
  Captured rays are handed to a Carter-separated integrator in Mino time
  that never integrates through a singular chart
  (`src/engine/wgsl/extension.ts`).
- **Stars that do not shimmer under lensing.** Star directions are kept
  consistent between frames and drawn analytically at native resolution;
  unresolved starlight is integrated over the lensed footprint
  (`src/engine/stable-star-field.ts`, `star-catalog.ts`).
- **Opaque rocks inside a volume.** Rocks are rasterised into three depth
  layers and composed with the medium in front of each
  (`src/engine/wgsl/debris*.ts`, `src/engine/debris-depth.ts`).
- **Procedural noise baked in the log domain**, with second-moment mips so
  that filtering does not darken it (`src/engine/wgsl/noise-bake.ts`).
- **A render-scale governor driven by GPU timestamps**
  (`src/engine/auto-quality.ts`).
- **A bit-exact regression harness for a real-time renderer**
  (`scripts/regress/`).

What this is not: a simulation of an accretion flow. The disk is a
procedural medium with approximate thermal emission, and the interior is
the eternal analytic solution, which a real collapse would not produce.

## Licence and credits

The application is distributed under the **GNU General Public License,
version 3** ([`LICENSE`](LICENSE)), because the disk medium is adapted from
[NPGS](https://github.com/baopinshui/NPGS) by baopinshui, which is under
that licence. The adapted code is in two files, marked at the top:
`src/engine/wgsl/disk-medium.ts` and `src/engine/wgsl/noise-bake.ts`. NPGS
was also the reference for the feature list of the maximal extension.

Every other file is additionally offered under the **MIT licence**
([`LICENSE-MIT`](LICENSE-MIT)) and can be taken on its own.

Smaller pieces: the `h13`/`h33` hashes are Dave Hoskins' "Hash without
Sine" (MIT); the blackbody colour fit follows Tanner Helland's
approximation; the tone-mapping curve is Krzysztof Narkowicz's ACES fit.
Clips are encoded with [Mediabunny](https://mediabunny.dev) (MPL-2.0); the
interface uses React, Zustand, Radix, Phosphor icons and Tailwind (MIT) and
the Inter typeface, loaded from Google Fonts. Papers and other references
are cited in the documents that use them.
