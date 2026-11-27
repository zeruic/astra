import { useEffect, useState } from 'react';
import { CornersIn, CornersOut } from '@phosphor-icons/react';
import { SimView } from './ui/SimView';
import { ControlPanel } from './ui/ControlPanel';
import { Hint, OpenPanelButton, Recenter, StatsHud, TitleBlock } from './ui/HUD';
import { LoadingScreen } from './ui/LoadingScreen';
import { CaptureOverlay } from './ui/CaptureOverlay';
import { CaptureMenu } from './ui/CaptureMenu';
import { layoutMode, useSim, useVolatile } from './state/store';

/* In-browser iOS 26 Safari never cedes the status-bar band to a page (the
   large viewport itself stops below it — measured on device), so true
   full-bleed is only reachable through the Fullscreen API, which iPhones
   support since 16.4 behind webkit prefixes. In fullscreen the safe-area
   env() insets become nonzero and the HUD's offsets clear the island. */
type FsDocument = Document & {
  webkitFullscreenElement?: Element | null;
  webkitExitFullscreen?: () => void;
};
type FsElement = HTMLElement & { webkitRequestFullscreen?: () => void };

const fullscreenElement = () => {
  const doc = document as FsDocument;
  return document.fullscreenElement ?? doc.webkitFullscreenElement ?? null;
};

const fullscreenAvailable = () => {
  const el = document.documentElement as FsElement;
  return !!(el.requestFullscreen ?? el.webkitRequestFullscreen);
};

const toggleFullscreen = () => {
  const doc = document as FsDocument;
  const el = document.documentElement as FsElement;
  if (fullscreenElement()) {
    (document.exitFullscreen ?? doc.webkitExitFullscreen)?.call(document);
  } else if (el.requestFullscreen) {
    void el.requestFullscreen({ navigationUI: 'hide' }).catch(() => {
      el.webkitRequestFullscreen?.();
    });
  } else {
    el.webkitRequestFullscreen?.();
  }
};

function FullscreenButton(props: { mode: 'portrait' | 'landscape'; panelOpen: boolean }) {
  const [active, setActive] = useState(false);
  useEffect(() => {
    const sync = () => setActive(!!fullscreenElement());
    document.addEventListener('fullscreenchange', sync);
    document.addEventListener('webkitfullscreenchange', sync);
    return () => {
      document.removeEventListener('fullscreenchange', sync);
      document.removeEventListener('webkitfullscreenchange', sync);
    };
  }, []);
  if (!fullscreenAvailable()) return null;
  const right = props.mode === 'landscape' && props.panelOpen
    ? 'calc(var(--sar) + min(300px, 46vw) + 22px)'
    : 'calc(var(--sar) + 12px)';
  return (
    <button
      onClick={toggleFullscreen}
      aria-label={active ? 'Exit full screen' : 'Enter full screen'}
      className="glass-panel absolute z-20 flex cursor-pointer rounded-full p-[9px] text-neutral-300 hover:text-accent-200"
      // Below the top-right stats readout, which owns the corner itself.
      style={{ top: 'calc(var(--sat) + 46px)', right }}
    >
      {active ? <CornersIn size={16} /> : <CornersOut size={16} />}
    </button>
  );
}

export default function App() {
  const panelOpen = useSim((s) => s.panelOpen);
  const setHintDone = useVolatile((s) => s.setHintDone);
  const [mode, setMode] = useState(() => layoutMode(window.innerWidth, window.innerHeight));
  const [coarse] = useState(() => matchMedia('(pointer: coarse)').matches);

  useEffect(() => {
    const onResize = () => setMode(layoutMode(window.innerWidth, window.innerHeight));
    window.addEventListener('resize', onResize);
    const t = setTimeout(setHintDone, 10000);
    return () => {
      window.removeEventListener('resize', onResize);
      clearTimeout(t);
    };
  }, [setHintDone]);

  const mobile = mode !== 'desktop';

  return (
    <div className="full-bleed-root fixed inset-0 text-ink">
      <SimView />
      <TitleBlock mobile={mobile} />
      {mobile && (
        <FullscreenButton mode={mode as 'portrait' | 'landscape'} panelOpen={panelOpen} />
      )}
      <Recenter mode={mode} panelOpen={panelOpen} />
      <StatsHud mode={mode} panelOpen={panelOpen} />
      <Hint mode={mode} panelOpen={panelOpen} coarse={coarse} />
      {panelOpen
        ? <ControlPanel mode={mode} />
        : <OpenPanelButton portrait={mode === 'portrait'} />}
      <CaptureMenu mode={mode} panelOpen={panelOpen} />
      <CaptureOverlay />
      <LoadingScreen />
    </div>
  );
}
