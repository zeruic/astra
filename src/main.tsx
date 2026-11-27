import { createRoot } from 'react-dom/client';
import App from './App';
import './index.css';

// Build provenance in every running copy: one console line is how a deployed
// page is matched to its exact source commit (stale servers and cached
// bundles otherwise masquerade as the build under test).
console.info(
  `astra ${String(import.meta.env.VITE_SOURCE_REVISION ?? 'unknown').slice(0, 12)}`
  + `${import.meta.env.VITE_SOURCE_DIRTY ? ' (dirty)' : ''}`,
);

/* No StrictMode: the double-mount dev behavior would tear down and rebuild the
   WebGPU device on every load for no benefit to a canvas-centric app. */
createRoot(document.getElementById('root')!).render(<App />);
