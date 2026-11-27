import { useVolatile } from '../state/store';
import { cancelCapture, dismissCaptureError } from './capture';

/** Modal shown while a capture renders/encodes. It intentionally covers the
    whole viewport: pose, resolution, and clock are frozen mid-capture, so no
    interaction can be honored until the file is delivered. */
export function CaptureOverlay() {
  const capture = useVolatile((s) => s.capture);
  if (!capture) return null;
  const failed = capture.phase === 'error';
  const pct = capture.total > 0
    ? Math.min(100, Math.round((capture.done / capture.total) * 100))
    : 0;
  const label = failed
    ? capture.error ?? 'Capture failed.'
    : capture.phase === 'encode'
      ? 'Finalizing clip…'
      : capture.kind === 'photo'
        ? `Supersampling — ${capture.done}/${capture.total} samples`
        : `Rendering frames — ${capture.done}/${capture.total}`;
  return (
    <div className="absolute inset-0 z-50 flex items-center justify-center bg-black/60">
      <div className="glass-panel flex w-[320px] max-w-[calc(100vw-32px)] flex-col gap-3 rounded-lg px-5 py-4">
        <span className="text-[11px] uppercase tracking-[0.14em] text-neutral-400">
          {capture.kind === 'photo' ? 'Photograph' : 'Clip'}
          {failed ? ' — failed' : ' — native resolution'}
        </span>
        {!failed && (
          <div className="h-1 overflow-hidden rounded-full bg-neutral-800">
            <div
              className="h-full rounded-full bg-accent shadow-[0_0_8px] shadow-accent/50 transition-[width] duration-200"
              style={{ width: `${capture.phase === 'encode' ? 100 : pct}%` }}
            />
          </div>
        )}
        <span className={`text-[11.5px] leading-relaxed ${failed ? 'text-amber-400' : 'text-neutral-300'}`}>
          {label}
        </span>
        <button
          onClick={failed ? dismissCaptureError : cancelCapture}
          className="cursor-pointer self-end rounded-md px-2 py-1 text-[12px] text-neutral-400 hover:bg-accent/10 hover:text-accent"
        >
          {failed ? 'Close' : 'Cancel'}
        </button>
      </div>
    </div>
  );
}
