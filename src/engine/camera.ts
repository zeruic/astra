/* Orbit + head-look camera with inertia and pinch/wheel zoom. */

export interface CameraState {
  yaw: number;
  pitch: number;
  dist: number;
  lookYaw: number;
  lookPitch: number;
}

export class CameraController {
  yaw = -0.5;
  pitch = 0.082;
  dist = 13;
  lookYaw = 0;
  lookPitch = 0;
  private velYaw = 0;
  private velPitch = 0;
  private homing = false;
  fov = 55;
  onInteract: (() => void) | null = null;
  /** current pointer gesture is a head-look (pan), not an orbit drag */
  private looking = false;
  private lastInputAt = -Infinity;
  /** The user's input (or the coast and re-centring that follow it) moved
      the camera since takeUserMotion() was last called. Auto-orbit and jumps
      to a preset view are not user motion. */
  private userMotion = false;

  private ptrs = new Map<number, { x: number; y: number }>();
  private ac = new AbortController();

  attach(el: HTMLElement) {
    const { signal } = this.ac;
    el.style.touchAction = 'none';
    el.style.cursor = 'grab';
    el.addEventListener('pointerdown', (e) => {
      try { el.setPointerCapture(e.pointerId); } catch { /* synthetic events */ }
      this.ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      el.style.cursor = 'grabbing';
      // a pan (shift-drag) must not interrupt the orbit: keep coast velocity
      if (!e.shiftKey) {
        this.velYaw = this.velPitch = 0; // grabbing stops an active coast
      }
      this.lastInputAt = performance.now();
      this.onInteract?.();
    }, { signal });
    el.addEventListener('pointermove', (e) => {
      const prev = this.ptrs.get(e.pointerId);
      if (!prev) return;
      this.lastInputAt = performance.now();
      if (this.ptrs.size === 2) {
        const other = [...this.ptrs.entries()].find(([id]) => id !== e.pointerId);
        if (other) {
          const d0 = Math.hypot(prev.x - other[1].x, prev.y - other[1].y);
          const d1 = Math.hypot(e.clientX - other[1].x, e.clientY - other[1].y);
          if (d0 > 0) this.dist = Math.max(3.4, Math.min(70, this.dist * d0 / d1));
          this.userMotion = true;
          // two-finger pan = head look (centroid drift)
          const k = this.fov * 0.00005;
          this.lookYaw -= (e.clientX - prev.x) * 0.5 * k;
          this.lookPitch += (e.clientY - prev.y) * 0.5 * k;
          this.lookPitch = Math.max(-1.5, Math.min(1.5, this.lookPitch));
          this.homing = false;
          this.looking = true;
        }
      } else if (e.shiftKey) {
        this.userMotion = true;
        const k = this.fov * 0.00005;
        this.lookYaw -= (e.clientX - prev.x) * k;
        this.lookPitch += (e.clientY - prev.y) * k;
        this.lookPitch = Math.max(-1.5, Math.min(1.5, this.lookPitch));
        this.homing = false;
        this.looking = true;
      } else {
        const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
        if (dx || dy) this.userMotion = true;
        this.orbitBy(-dx * 0.005, dy * 0.005);
        this.velYaw = -dx * 0.005;
        this.velPitch = dy * 0.005;
        this.looking = false;
      }
      this.ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }, { signal });
    const up = (e: PointerEvent) => {
      this.ptrs.delete(e.pointerId);
      this.lastInputAt = performance.now();
      if (this.ptrs.size === 0) this.looking = false;
      el.style.cursor = 'grab';
    };
    el.addEventListener('pointerup', up, { signal });
    el.addEventListener('pointercancel', up, { signal });
    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      // zooming doesn't touch the orbit
      this.dist = Math.max(3.4, Math.min(70, this.dist * Math.exp(e.deltaY * 0.0012)));
      this.userMotion = true;
      this.lastInputAt = performance.now();
      this.onInteract?.();
    }, { passive: false, signal });
    el.addEventListener('dblclick', () => {
      this.lastInputAt = performance.now();
      this.reset();
    }, { signal });
  }

  detach() {
    this.ac.abort();
  }

  private orbitBy(dy: number, dp: number) {
    this.yaw += dy;
    this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dp));
  }

  setView(v: { yawDeg?: number; pitchDeg?: number; dist?: number }) {
    if (v.yawDeg !== undefined) this.yaw = v.yawDeg * Math.PI / 180;
    if (v.pitchDeg !== undefined) this.pitch = v.pitchDeg * Math.PI / 180;
    if (v.dist !== undefined) this.dist = v.dist;
    this.lookYaw = this.lookPitch = 0;
    this.homing = false;
    this.velYaw = this.velPitch = 0;
  }

  getState(): CameraState {
    return {
      yaw: this.yaw,
      pitch: this.pitch,
      dist: this.dist,
      lookYaw: this.lookYaw,
      lookPitch: this.lookPitch,
    };
  }

  /** Exact state setter for programmatic control (capture, scripted moves).
      Unlike setView(), this includes head-look and clears all inertia. */
  setState(v: CameraState) {
    this.yaw = v.yaw;
    this.pitch = Math.max(-1.45, Math.min(1.45, v.pitch));
    this.dist = Math.max(3.4, Math.min(70, v.dist));
    this.lookYaw = v.lookYaw;
    this.lookPitch = Math.max(-1.5, Math.min(1.5, v.lookPitch));
    this.velYaw = this.velPitch = 0;
    this.homing = false;
    this.looking = false;
    this.ptrs.clear();
    this.lastInputAt = -Infinity;
  }

  reset() {
    this.setView({ yawDeg: -29, pitchDeg: 4.7, dist: 13 });
  }

  rehome() {
    this.homing = true;
  }

  get offCenter(): boolean {
    return Math.abs(this.lookYaw) + Math.abs(this.lookPitch) > 0.02;
  }

  /** True throughout a gesture and briefly after release while inertia settles. */
  isUserActive(now = performance.now(), lingerMs = 400): boolean {
    return this.ptrs.size > 0 || now - this.lastInputAt < lingerMs;
  }

  /** Whether the user moved the camera since the last call (see userMotion). */
  takeUserMotion(): boolean {
    const moved = this.userMotion;
    this.userMotion = false;
    return moved;
  }

  /** A pointer is down on the view. */
  get held(): boolean {
    return this.ptrs.size > 0;
  }

  /** Advance auto-orbit, inertia, and homing. */
  update(dt: number, autoOrbit: boolean): void {
    // auto-orbit pauses only while an orbit drag is actively held, and
    // resumes the moment the user lets go
    const orbitHeld = this.ptrs.size > 0 && !this.looking;
    if (autoOrbit && !orbitHeld) this.yaw += dt * 0.03;
    if (this.velYaw || this.velPitch) {
      // coast while no pointer is down (or during a pan, which must not stop
      // the orbit); dt-scaled so it is rate-independent
      if (this.ptrs.size === 0 || this.looking) {
        this.orbitBy(this.velYaw * dt * 60, this.velPitch * dt * 60);
        // The tail of a coast moves less than auto-orbit does (0.0005 a
        // frame); it no longer counts as the user's motion.
        if (Math.max(Math.abs(this.velYaw), Math.abs(this.velPitch)) > 0.001) this.userMotion = true;
      }
      const d = Math.pow(0.90, dt * 60);
      this.velYaw *= d;
      this.velPitch *= d;
      if (Math.abs(this.velYaw) < 1e-5 && Math.abs(this.velPitch) < 1e-5) {
        this.velYaw = this.velPitch = 0;
      }
    }
    if (this.homing) {
      this.userMotion = true;
      this.lookYaw *= 0.82;
      this.lookPitch *= 0.82;
      if (Math.abs(this.lookYaw) < 0.0008 && Math.abs(this.lookPitch) < 0.0008) {
        this.lookYaw = this.lookPitch = 0;
        this.homing = false;
      }
    }
  }

  poseKey(): string {
    return this.yaw.toFixed(5) + ',' + this.pitch.toFixed(5) + ',' + this.dist.toFixed(4) + ','
      + this.lookYaw.toFixed(5) + ',' + this.lookPitch.toFixed(5);
  }

  /** Camera state modulo a rotation around the black hole's symmetry axis. */
  axisymmetryKey(): string {
    return this.pitch.toFixed(5) + ',' + this.dist.toFixed(4) + ','
      + this.lookYaw.toFixed(5) + ',' + this.lookPitch.toFixed(5);
  }
}
