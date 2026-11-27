import type { BlackHoleRenderer } from '../engine/renderer';

/** Module-level handle so HUD / panel actions (presets, rehome, reset) can
    reach the engine without prop drilling. Lives outside any component file
    so React Fast Refresh isn't invalidated by a non-component export. */
export const engineRef: { current: BlackHoleRenderer | null } = { current: null };
