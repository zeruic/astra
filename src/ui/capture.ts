import { engineRef } from './engineRef';
import { useVolatile } from '../state/store';

/* Capture controller: one capture at a time, cancellable, reporting progress
   through the volatile store so the modal overlay stays a pure view. */

let controller: AbortController | null = null;

const stamp = () => {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}`
    + `-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
};

const save = (url: string, name: string) => {
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.style.display = 'none';
  document.body.append(a);
  a.click();
  a.remove();
};

/* A capture is delivered minutes after the click that asked for it, so the
   download starts without a user gesture, and the page is never told whether
   the browser carried it out: it may ask first, or refuse. The file is
   therefore kept (as an object URL, until the next capture replaces it) and
   the capture menu offers to save it again, which is a real click. The URL
   used to be revoked after 30 s, which also lost a download the browser had
   not begun to read by then. */
const deliver = (blob: Blob, name: string) => {
  const vol = useVolatile.getState();
  if (vol.lastCapture) URL.revokeObjectURL(vol.lastCapture.url);
  const url = URL.createObjectURL(blob);
  vol.setLastCapture({ url, name, bytes: blob.size });
  console.info(`Capture ready: ${name}, ${(blob.size / 1e6).toFixed(1)} MB (${blob.type}).`);
  save(url, name);
};

/** Save the last finished capture again. */
export const saveLastCapture = () => {
  const last = useVolatile.getState().lastCapture;
  if (last) save(last.url, last.name);
};

/* canceled: the Cancel button was pressed. Only then is an AbortError the
   expected end of a capture; one from anywhere else (an encoder, say) is a
   failure and is shown like any other. */
const fail = (kind: 'photo' | 'video', error: unknown, canceled: boolean) => {
  if (canceled && error instanceof DOMException && error.name === 'AbortError') {
    useVolatile.getState().setCapture(null);
    return;
  }
  console.error('Capture failed:', error);
  // Safari's WebIDL failures are a bare "Type error" — the name is the only
  // thing distinguishing them, so always include it.
  const message = error instanceof Error
    ? `${error.name}: ${error.message}`
    : String(error);
  useVolatile.getState().setCapture({
    kind, done: 0, total: 0, phase: 'error', error: message,
  });
};

export const videoCaptureSupported = typeof VideoEncoder !== 'undefined';

/** A capture at scale 1 renders what is on screen: the canvas as laid out
    on the page, in device pixels. */
export const captureBaseSize = () => {
  const size = engineRef.current?.captureBaseSize();
  if (size) return size;
  const dpr = Math.min(devicePixelRatio || 1, 3);
  return { w: Math.round(innerWidth * dpr), h: Math.round(innerHeight * dpr) };
};

/** The resolution a capture at `scale` will actually render after device
    clamps, for display in the capture menu. */
export const effectiveCaptureSize = (scale: number, evenDims = false) => {
  const base = captureBaseSize();
  const w = Math.round(base.w * scale);
  const h = Math.round(base.h * scale);
  const planned = engineRef.current?.planCaptureTarget(w, h, evenDims);
  return planned ?? { w, h };
};

export async function capturePhoto(opts: { scale: number; samples: number }): Promise<void> {
  const engine = engineRef.current;
  const vol = useVolatile.getState();
  if (!engine || vol.capture) return;
  controller = new AbortController();
  const base = captureBaseSize();
  vol.setCapture({ kind: 'photo', done: 0, total: opts.samples, phase: 'render' });
  try {
    const blob = await engine.captureStill(
      {
        samples: opts.samples,
        targetW: Math.round(base.w * opts.scale),
        targetH: Math.round(base.h * opts.scale),
      },
      (done, total) => {
        useVolatile.getState().setCapture({ kind: 'photo', done, total, phase: 'render' });
      },
      controller.signal,
    );
    deliver(blob, `astra-${stamp()}.png`);
    useVolatile.getState().setCapture(null);
  } catch (error) {
    fail('photo', error, controller.signal.aborted);
  } finally {
    controller = null;
  }
}

export async function captureClip(
  opts: { scale: number; seconds: number; fps: number; samples: number },
): Promise<void> {
  const engine = engineRef.current;
  const vol = useVolatile.getState();
  if (!engine || vol.capture) return;
  controller = new AbortController();
  const base = captureBaseSize();
  const total = Math.round(opts.seconds * opts.fps);
  vol.setCapture({ kind: 'video', done: 0, total, phase: 'render' });
  try {
    const { blob, extension } = await engine.captureVideo(
      {
        seconds: opts.seconds,
        fps: opts.fps,
        samples: opts.samples,
        targetW: Math.round(base.w * opts.scale),
        targetH: Math.round(base.h * opts.scale),
      },
      (done, t, phase) => {
        useVolatile.getState().setCapture({ kind: 'video', done, total: t, phase });
      },
      controller.signal,
    );
    deliver(blob, `astra-${stamp()}.${extension}`);
    useVolatile.getState().setCapture(null);
  } catch (error) {
    fail('video', error, controller.signal.aborted);
  } finally {
    controller = null;
  }
}

export function cancelCapture(): void {
  controller?.abort();
}

export function dismissCaptureError(): void {
  const capture = useVolatile.getState().capture;
  if (capture?.phase === 'error') useVolatile.getState().setCapture(null);
}
