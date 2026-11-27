import { useEffect, useState } from 'react';
import { Camera, FilmSlate, X } from '@phosphor-icons/react';
import { ParamSlider, Segmented } from './controls';
import { useSim, useVolatile } from '../state/store';
import {
  captureClip, capturePhoto, effectiveCaptureSize, saveLastCapture,
  videoCaptureSupported,
} from './capture';

const SAMPLE_STOPS = ['8', '16', '32', '64'] as const;
type SampleStop = (typeof SAMPLE_STOPS)[number];

function SamplePicker(props: { label: string; value: number; onChange: (v: number) => void }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="text-[10.5px] text-neutral-500">{props.label}</span>
      <Segmented
        options={SAMPLE_STOPS.map((id) => ({ id, label: `${id}×` }))}
        value={String(props.value) as SampleStop}
        onChange={(v) => props.onChange(Number(v))}
      />
    </div>
  );
}

function ActionButton(props: {
  icon: React.ReactNode; label: string; sub: string;
  disabled: boolean; onClick: () => void;
}) {
  return (
    <div className="flex flex-col gap-1">
      <button
        onClick={props.onClick}
        disabled={props.disabled}
        className="flex w-full cursor-pointer items-center justify-center gap-2 rounded-md bg-accent px-3 py-[9px] text-[13px] font-semibold text-ground shadow-[0_0_14px] shadow-accent/25 transition-colors hover:bg-accent-400 disabled:cursor-default disabled:opacity-40"
      >
        {props.icon}
        <span>{props.label}</span>
      </button>
      <span className="text-center text-[9.5px] text-neutral-600">{props.sub}</span>
    </div>
  );
}

/** Floating capture control: a camera button that expands into the
    photo/clip menu. Lives outside the Parameters panel entirely. */
export function CaptureMenu(props: {
  mode: 'desktop' | 'portrait' | 'landscape'; panelOpen: boolean;
}) {
  const [open, setOpen] = useState(false);
  // The sizes shown below follow the window, so an open menu re-renders
  // when the window is resized.
  const [, setResizes] = useState(0);
  useEffect(() => {
    if (!open) return;
    const onResize = () => setResizes((n) => n + 1);
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [open]);
  const s = useSim((st) => st.params);
  const set = useSim((st) => st.set);
  const busy = useVolatile((st) => st.capture) !== null;
  const last = useVolatile((st) => st.lastCapture);
  const { mode, panelOpen } = props;
  // The portrait bottom sheet covers the bottom edge entirely.
  if (mode === 'portrait' && panelOpen) return null;
  const sidePanel = mode !== 'portrait' && panelOpen;
  const right = sidePanel
    ? 'calc(var(--sar) + min(300px, 46vw) + 22px)'
    : 'calc(var(--sar) + 14px)';
  const photoSize = effectiveCaptureSize(s.captureScale);
  const clipSize = effectiveCaptureSize(s.captureScale, true);
  return (
    <div
      className="absolute z-30 flex flex-col items-end gap-2"
      style={{ right, bottom: 'calc(var(--sab) + 14px)' }}
    >
      {open && (
        <div className="glass-panel flex w-[264px] flex-col gap-3 rounded-lg px-3.5 py-3">
          <div className="flex items-center justify-between">
            <span className="text-[10.5px] uppercase tracking-[0.14em] text-neutral-400">Capture</span>
            <button
              onClick={() => setOpen(false)}
              aria-label="Close capture menu"
              className="flex cursor-pointer rounded-sm px-1.5 py-0.5 text-neutral-500 hover:bg-accent/10 hover:text-accent"
            >
              <X size={13} />
            </button>
          </div>
          <ParamSlider label="Resolution" min={1} max={4} step={0.5}
            value={s.captureScale}
            disp={`${s.captureScale.toFixed(1)}× · ${photoSize.w}×${photoSize.h}`}
            onChange={(captureScale) => set({ captureScale })} />
          <SamplePicker label="Photo supersampling" value={s.photoSamples}
            onChange={(photoSamples) => set({ photoSamples })} />
          <ActionButton
            icon={<Camera size={16} weight="fill" />}
            label="Photograph"
            sub={`${photoSize.w}×${photoSize.h} PNG · ${s.photoSamples}× supersampled`}
            disabled={busy}
            onClick={() => void capturePhoto({ scale: s.captureScale, samples: s.photoSamples })}
          />
          <div className="hr-fade" />
          <ParamSlider label="Clip length" min={1} max={15} step={1}
            value={s.clipSeconds} disp={`${s.clipSeconds.toFixed(0)} s`}
            onChange={(clipSeconds) => set({ clipSeconds })} />
          <ParamSlider label="Clip frame rate" min={10} max={60} step={5}
            value={s.clipFps} disp={`${s.clipFps.toFixed(0)} fps`}
            onChange={(clipFps) => set({ clipFps })} />
          <SamplePicker label="Clip supersampling" value={s.clipSamples}
            onChange={(clipSamples) => set({ clipSamples })} />
          <ActionButton
            icon={<FilmSlate size={16} weight="fill" />}
            label="Record clip"
            sub={videoCaptureSupported
              ? `${clipSize.w}×${clipSize.h} · ${s.clipSeconds}s @ ${s.clipFps} fps`
              : 'needs WebCodecs — not exposed by this browser'}
            disabled={busy || !videoCaptureSupported}
            onClick={() => void captureClip({
              scale: s.captureScale, seconds: s.clipSeconds,
              fps: s.clipFps, samples: s.clipSamples,
            })}
          />
          {last && (
            <div className="flex items-center justify-between gap-2 text-[10.5px] text-neutral-500">
              <span className="truncate" title={`${last.name} · ${(last.bytes / 1e6).toFixed(1)} MB`}>
                {last.name}
              </span>
              <button
                onClick={saveLastCapture}
                className="shrink-0 cursor-pointer rounded-sm px-1.5 py-0.5 text-neutral-400 hover:bg-accent/10 hover:text-accent"
              >
                Save again
              </button>
            </div>
          )}
        </div>
      )}
      <button
        onClick={() => setOpen((v) => !v)}
        aria-label={open ? 'Collapse capture menu' : 'Open capture menu'}
        aria-expanded={open}
        className={`glass-panel flex cursor-pointer rounded-full p-[11px] transition-colors ${open ? 'text-accent-200' : 'text-neutral-300 hover:text-accent-200'}`}
      >
        <Camera size={18} />
      </button>
    </div>
  );
}
