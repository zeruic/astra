import { useEffect, useState } from 'react';
import { useVolatile } from '../state/store';

const RING_R = 58;
const RING_C = 2 * Math.PI * RING_R;

/** Startup overlay: a minimal black hole whose photon ring closes 0→100%
    with the real initialization (adapter → device → assets → pipeline
    compiles → first presented frame), then fades over the live scene. */
export function LoadingScreen() {
  const progress = useVolatile((s) => s.loadProgress);
  const done = progress >= 1;
  const [gone, setGone] = useState(false);
  useEffect(() => {
    if (!done) { setGone(false); return; }
    // Keep the overlay mounted through its fade so the ring is seen closing.
    const t = setTimeout(() => setGone(true), 950);
    return () => clearTimeout(t);
  }, [done]);
  if (gone) return null;
  const p = Math.min(1, Math.max(0, progress));
  return (
    <div
      className="absolute inset-0 z-40 flex flex-col items-center justify-center gap-6 bg-ground transition-opacity duration-700"
      style={{ opacity: done ? 0 : 1, pointerEvents: done ? 'none' : 'auto' }}
      role="progressbar"
      aria-valuenow={Math.round(p * 100)}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-label="Compiling spacetime"
    >
      <svg width="176" height="176" viewBox="0 0 176 176">
        {/* the shadow: pure black disc, readable only by its faint rim */}
        <circle cx="88" cy="88" r="40" fill="#000" />
        <circle cx="88" cy="88" r="41" fill="none"
          stroke="rgba(244,228,199,0.16)" strokeWidth="1.5" />
        {/* photon-ring track and the closing arc */}
        <circle cx="88" cy="88" r={RING_R} fill="none"
          stroke="rgba(244,228,199,0.09)" strokeWidth="2" />
        <circle cx="88" cy="88" r={RING_R} fill="none"
          stroke="#f2e2c4" strokeWidth="2" strokeLinecap="round"
          strokeDasharray={RING_C} strokeDashoffset={(1 - p) * RING_C}
          transform="rotate(-90 88 88)"
          style={{
            transition: 'stroke-dashoffset 340ms cubic-bezier(0.4,0,0.2,1)',
            filter: 'drop-shadow(0 0 7px rgba(242,226,196,0.4))',
          }} />
      </svg>
      <span className="tabular text-[11px] tracking-[0.14em] text-neutral-500">
        {Math.round(p * 100)}%
      </span>
    </div>
  );
}
