import { CrosshairSimple, GithubLogo, SlidersHorizontal } from '@phosphor-icons/react';
import { useSim, useVolatile } from '../state/store';
import { engineRef } from './engineRef';

/** Where the source of the running page is published. */
export const SOURCE_URL = 'https://github.com/zeruic/astra';

/* The title, and under it the way to the source: the project is open source
   and the code is half of what it offers, so the link sits where people
   look first. In portrait the label is short, because the Recenter button
   appears at the top centre and would meet a long one. */
export function TitleBlock(props: { mode: 'desktop' | 'portrait' | 'landscape' }) {
  const mobile = props.mode !== 'desktop';
  return (
    <div
      className="pointer-events-none absolute z-20 flex flex-col items-start gap-0.5"
      style={mobile
        ? { left: 'calc(var(--sal) + 14px)', top: 'calc(var(--sat) + 12px)' }
        : { left: 'calc(var(--sal) + 18px)', top: 'calc(var(--sat) + 16px)' }}
    >
      <span className="text-[10.5px] uppercase tracking-[0.14em] text-accent-300">Geodesic ray tracer</span>
      <span className="text-[16px] font-medium tracking-tight">Black hole</span>
      <a
        href={SOURCE_URL}
        target="_blank"
        rel="noreferrer"
        title="Astra is open source: the code is on GitHub"
        className="glass-panel pointer-events-auto mt-2 flex items-center gap-1.5 rounded-full px-2.5 py-[5px] text-[11.5px] text-neutral-200 transition-colors hover:text-accent-200 pointer-coarse:px-3 pointer-coarse:py-[7px]"
      >
        <GithubLogo size={15} weight="fill" />
        <span>{props.mode === 'portrait' ? 'GitHub' : 'Open source on GitHub'}</span>
      </a>
    </div>
  );
}

/* Recenter affordance — lights up while head-look is off-axis. */
export function Recenter(props: { mode: 'desktop' | 'portrait' | 'landscape'; panelOpen: boolean }) {
  const offCenter = useVolatile((st) => st.offCenter);
  const { mode, panelOpen } = props;
  // Center within the UNOBSTRUCTED area: when a side panel is open
  // (landscape sheet or the desktop panel), window-center reads as shoved
  // toward the panel, so the midpoint excludes the panel's width.
  const freeCenter = !panelOpen ? 'left-1/2'
    : mode === 'landscape' ? 'left-[calc((100%-min(300px,46vw))/2)]'
    : mode === 'desktop' ? 'left-[calc((100%-302px)/2)]'
    : 'left-1/2';
  const pos = mode === 'portrait'
    ? 'top-[calc(var(--sat)_+_70px)] left-1/2'
    : freeCenter;
  return (
    <div
      className={`glass-panel absolute z-20 -translate-x-1/2 rounded-full p-[3px] transition-opacity duration-300 ${pos}`}
      style={{
        ...(mode !== 'portrait'
          ? { top: `calc(var(--sat) + ${mode === 'desktop' ? 16 : 10}px)` }
          : {}),
        opacity: offCenter ? 1 : 0,
        pointerEvents: offCenter ? 'auto' : 'none',
      }}
    >
      <button
        onClick={() => engineRef.current?.camera.rehome()}
        title="Recenter on black hole"
        aria-label="Recenter on black hole"
        className="flex cursor-pointer items-center gap-1.5 rounded-full border border-accent/55 px-3 py-1 text-[10.5px] text-accent-300 shadow-[0_0_10px] shadow-accent/14 pointer-coarse:px-3.5 pointer-coarse:py-[7px]"
      >
        <CrosshairSimple size={13} />
        <span>Recenter</span>
      </button>
    </div>
  );
}

/** Perf readout as two bare text lines — no chrome, deliberately quiet
    (development builds add a third with GPU timestamp medians).
    The p95 interval sits beside the mean fps: a smooth 30 reads
    "30 fps · 35 ms" while judder reads "30 fps · 80 ms" — the number that
    matches how the motion feels. Desktop: bottom-left. Mobile: top-right
    (shifted left of the landscape panel when it is open). */
export function StatsHud(props: { mode: 'desktop' | 'portrait' | 'landscape'; panelOpen: boolean }) {
  const stats = useVolatile((st) => st.stats);
  const quality = useSim((st) => st.params.quality);
  const desktop = props.mode === 'desktop';
  const fpsLine = stats.fps
    ? `${stats.fps} fps · ${stats.p95Ms} ms`
    : '…';
  const renderLine = stats.simW
    ? `${stats.simW}×${stats.simH} · ${Math.round(stats.resScale * 100)}%${quality === 0 ? '' : ' · manual'}`
    : '';
  const pos = desktop
    ? { left: 'calc(var(--sal) + 18px)', bottom: 'max(14px, var(--sab))' }
    : {
        right: props.mode === 'landscape' && props.panelOpen
          ? 'calc(var(--sar) + min(300px, 46vw) + 22px)'
          : 'calc(var(--sar) + 14px)',
        top: 'calc(var(--sat) + 13px)',
      };
  return (
    <div
      className={`tabular pointer-events-none absolute z-10 flex flex-col gap-px text-[10px] leading-[13px] text-neutral-500 ${desktop ? '' : 'items-end'}`}
      style={{ ...pos, textShadow: '0 1px 3px rgb(0 0 0 / 0.55)' }}
    >
      <span>{fpsLine}</span>
      <span>{renderLine}</span>
      {import.meta.env.DEV && !!stats.gpuFrameMs && <span>GPU {stats.gpuFrameMs.toFixed(2)} ms · march {stats.gpuMarchMs?.toFixed(2)} ms</span>}
    </div>
  );
}

export function Hint(props: { mode: 'desktop' | 'portrait' | 'landscape'; panelOpen: boolean; coarse: boolean }) {
  const hintDone = useVolatile((st) => st.hintDone);
  const { mode, panelOpen, coarse } = props;
  const hidden = hintDone || (mode === 'portrait' && panelOpen);
  const bottom = mode === 'portrait'
    ? 'bottom-[calc(var(--sab)_+_64px)]'
    : mode === 'landscape' ? 'bottom-[calc(var(--sab)_+_48px)]' : 'bottom-[18px]';
  const left = mode === 'landscape' && panelOpen ? 'left-[calc((100%-min(300px,46vw))/2)]' : 'left-1/2';
  return (
    <div
      className={`pointer-events-none absolute z-10 -translate-x-1/2 whitespace-nowrap text-[11.5px] text-neutral-500 transition-opacity duration-700 ${bottom} ${left}`}
      style={{ opacity: hidden ? 0 : 1 }}
    >
      {coarse
        ? 'drag to orbit · two-finger pan to look · pinch to zoom'
        : 'drag to orbit · ⇧ drag to look · scroll to zoom · double-click to reset'}
    </div>
  );
}

export function OpenPanelButton(props: { portrait: boolean }) {
  const setPanelOpen = useSim((st) => st.setPanelOpen);
  return (
    <button
      onClick={() => setPanelOpen(true)}
      className={
        'glass-panel z-30 flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-[5px] text-[12px] text-neutral-200 hover:text-accent-200 pointer-coarse:px-[18px] pointer-coarse:py-[9px] ' +
        (props.portrait
          ? 'absolute bottom-[calc(var(--sab)_+_14px)] left-1/2 -translate-x-1/2'
          : 'absolute right-3.5 top-3.5')
      }
    >
      <SlidersHorizontal size={14} />
      <span>Controls</span>
    </button>
  );
}
