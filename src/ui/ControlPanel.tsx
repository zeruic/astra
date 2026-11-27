import { useRef } from 'react';
import { Aperture, Atom, GithubLogo, Planet, ShootingStar, Spiral, X } from '@phosphor-icons/react';
import { ParamSlider, Section, TogglePill } from './controls';
import { useSim, useVolatile, type SecOpen } from '../state/store';
import { PRESETS, activePreset } from '../engine/presets';
import { horizon, innerHorizon, maxChargeFor, maxSpinFor, sci } from '../engine/physics';
import { engineRef } from './engineRef';
import { SOURCE_URL } from './HUD';

const SECTIONS = [
  { id: 'presets', label: 'Presets' },
  { id: 'space', label: 'Spacetime' },
  { id: 'disk', label: 'Accretion disk' },
  { id: 'env', label: 'Environment' },
  { id: 'render', label: 'Render' },
];

/** Small uppercase divider inside a section (sub-group header). */
function SubHead(props: { label: string }) {
  return (
    <div className="mt-1 flex items-center gap-2">
      <span className="text-[9.5px] uppercase tracking-[0.14em] text-neutral-500">{props.label}</span>
      <span className="h-px flex-1 bg-neutral-800" />
    </div>
  );
}

export function ControlPanel(props: { mode: 'desktop' | 'portrait' | 'landscape' }) {
  const s = useSim((st) => st.params);
  const secOpen = useSim((st) => st.secOpen);
  const set = useSim((st) => st.set);
  const setPanelOpen = useSim((st) => st.setPanelOpen);
  const toggleSec = useSim((st) => st.toggleSec);
  const activeSec = useVolatile((st) => st.activeSec);
  const setActiveSec = useVolatile((st) => st.setActiveSec);
  const resScale = useVolatile((st) => st.stats.resScale);
  const scrollRef = useRef<HTMLDivElement>(null);
  const scTimer = useRef(0);
  const lastBloom = useRef(s.bloom > 0.004 ? s.bloom : 0.7);
  const { mode } = props;
  const portrait = mode === 'portrait';
  const act = activePreset(s);
  const fpsLimited = s.fpsCap > 0 && s.fpsCap < 240;
  // before the first stats emit, report the engine's startup scale (0.62),
  // not 100% — this value is persisted if the user pins the auto scale
  const livePct = Math.max(1, Math.min(100, Math.round((resScale || 0.62) * 100)));

  const onScroll = () => {
    window.clearTimeout(scTimer.current);
    scTimer.current = window.setTimeout(() => {
      const scEl = scrollRef.current;
      if (!scEl) return;
      const els = scEl.querySelectorAll<HTMLElement>('[data-sec]');
      if (!els.length) return;
      let a = els[0].dataset.sec!;
      els.forEach((el) => { if (el.offsetTop <= scEl.scrollTop + 72) a = el.dataset.sec!; });
      if (scEl.scrollTop + scEl.clientHeight >= scEl.scrollHeight - 8) a = els[els.length - 1].dataset.sec!;
      setActiveSec(a);
    }, 60);
  };

  const jump = (id: string) => {
    const scEl = scrollRef.current;
    const el = scEl?.querySelector<HTMLElement>(`[data-sec="${id}"]`);
    if (scEl && el) scEl.scrollTo({ top: Math.max(0, el.offsetTop - 10), behavior: 'smooth' });
  };

  const applyPreset = (id: string) => {
    const pr = PRESETS.find((p) => p.id === id)!;
    set(pr.p);
    engineRef.current?.camera.setView(pr.view);
  };

  const sec = (k: keyof SecOpen) => ({ open: secOpen[k], onToggle: () => toggleSec(k) });

  const panelPos = portrait
    ? 'inset-x-2.5 bottom-[calc(var(--sab)_+_10px)] h-[min(58dvh,470px)]'
    : mode === 'landscape'
      ? 'top-2.5 right-[calc(var(--sar)_+_10px)] bottom-[calc(var(--sab)_+_10px)] w-[min(300px,46vw)]'
      : 'top-3.5 right-3.5 bottom-3.5 w-[302px]';

  return (
    <div className={`glass-panel absolute z-30 overflow-hidden rounded-lg ${panelPos}`}>
      {portrait && (
        <button
          onClick={() => setPanelOpen(false)}
          aria-label="Hide controls"
          className="absolute inset-x-0 top-0 z-10 flex h-[22px] cursor-pointer items-center justify-center"
        >
          <span className="h-1 w-[42px] rounded-full bg-neutral-700" />
        </button>
      )}
      <div
        ref={scrollRef}
        onScroll={onScroll}
        className={`no-scrollbar absolute inset-0 flex flex-col gap-3 overflow-y-auto overflow-x-hidden overscroll-contain pb-5 pl-4 pr-5 ${portrait ? 'pt-[26px]' : 'pt-3.5'}`}
      >
        <div className="flex flex-none items-center justify-between">
          <span className="text-[11px] uppercase tracking-[0.14em] text-neutral-400">Controls</span>
          <button
            onClick={() => setPanelOpen(false)}
            aria-label="Hide controls"
            className="flex cursor-pointer rounded-sm px-2 py-1 text-[14px] text-neutral-500 hover:bg-accent/10 hover:text-accent"
          >
            <X size={14} />
          </button>
        </div>

        <Section id="presets" icon={<Planet />} label="Presets" {...sec('presets')}
          summary={act ? PRESETS.find((p) => p.id === act)!.label : 'custom'}>
          <div className="flex gap-2">
            {PRESETS.map((p) => {
              const on = act === p.id;
              return (
                <button
                  key={p.id}
                  onClick={() => applyPreset(p.id)}
                  className={
                    'flex flex-1 cursor-pointer flex-col items-start gap-px rounded-md border px-[11px] py-2 text-left transition-all pointer-coarse:px-3 pointer-coarse:py-[11px] ' +
                    (on
                      ? 'border-accent bg-accent/11 shadow-[0_0_14px] shadow-accent/22'
                      : 'border-neutral-800 hover:border-neutral-600 hover:bg-ink/5')
                  }
                >
                  <span className="flex items-center gap-1.5">
                    <span className={'size-1.5 flex-none rounded-full transition-all ' + (on ? 'bg-accent shadow-[0_0_6px] shadow-accent' : 'bg-neutral-700')} />
                    <span className={'text-[12.5px] font-medium ' + (on ? 'text-accent-200' : 'text-neutral-200')}>{p.label}</span>
                  </span>
                  <span className="text-[10px] text-neutral-500">{p.sub}</span>
                </button>
              );
            })}
          </div>
        </Section>

        <div className="hr-fade" />

        <Section id="space" icon={<Atom />} label="Spacetime" {...sec('space')}
          summary={'a ' + s.spin.toFixed(2) + (s.charge > 0.0025 ? ' · q ' + s.charge.toFixed(2) : '')
            + ' · r₊ ' + horizon(s.spin, s.charge).toFixed(2) + ' · ' + (s.extension ? 'eternal' : 'black hole')}>
          <ParamSlider label="Black hole spin" min={0} max={Math.max(0.005, maxSpinFor(s.charge))} step={0.005}
            value={s.spin} disp={'a/M ' + s.spin.toFixed(3)} onChange={(spin) => set({ spin })} />
          <ParamSlider label="Electric charge" min={0} max={Math.max(0.005, maxChargeFor(s.spin))} step={0.005}
            value={s.charge}
            disp={s.charge < 0.0025 ? 'Neutral' : 'Q/M ' + s.charge.toFixed(3)}
            disabled={maxChargeFor(s.spin) < 0.005}
            onChange={(charge) => set({ charge })} />
          <div className="tabular text-[10.5px] text-neutral-500">
            {'horizons r₊ ' + horizon(s.spin, s.charge).toFixed(3) + ' · r₋ ' + innerHorizon(s.spin, s.charge).toFixed(3)
              + ' rg · a² + q² ≤ 0.98²'}
          </div>
          <TogglePill label="Eternal maximal extension" on={s.extension}
            onToggle={() => set({ extension: !s.extension })} />
          <SubHead label="Topology overlay" />
          <ParamSlider label="Horizon shells" min={0} max={1} step={0.01} value={s.topoHorizon}
            disp={s.topoHorizon < 0.005 ? 'Off' : s.topoHorizon.toFixed(2)}
            disabled={!s.extension} onChange={(topoHorizon) => set({ topoHorizon })} />
          <ParamSlider label="Ergosurface shells" min={0} max={1} step={0.01} value={s.topoErgo}
            disp={s.topoErgo < 0.005 ? 'Off' : s.topoErgo.toFixed(2)}
            disabled={!s.extension} onChange={(topoErgo) => set({ topoErgo })} />
          <ParamSlider label="Shell grid lines" min={0} max={2} step={0.05} value={s.topoGrid}
            disp={s.topoGrid < 0.025 ? 'Off' : s.topoGrid.toFixed(2) + '×'}
            disabled={!s.extension} onChange={(topoGrid) => set({ topoGrid })} />
          <ParamSlider label="Shell edge glow" min={0} max={3} step={0.05} value={s.topoEdge}
            disp={s.topoEdge < 0.025 ? 'Off' : s.topoEdge.toFixed(2) + '×'}
            disabled={!s.extension} onChange={(topoEdge) => set({ topoEdge })} />
          <ParamSlider label="Ring singularity glow" min={0} max={4} step={0.05} value={s.ringGlow}
            disp={s.ringGlow < 0.025 ? 'Off' : s.ringGlow.toFixed(2) + '×'}
            disabled={!s.extension} onChange={(ringGlow) => set({ ringGlow })} />
          <ParamSlider label="Ring glow width" min={0.002} max={0.2} step={0.001} value={s.ringWidth}
            disp={'Σ ' + s.ringWidth.toFixed(3)}
            disabled={!s.extension || s.ringGlow < 0.025} onChange={(ringWidth) => set({ ringWidth })} />
          <ParamSlider label="Time-machine torus tint" min={0} max={1} step={0.01} value={s.ctcTint}
            disp={s.ctcTint < 0.005 ? 'Off' : s.ctcTint.toFixed(2)}
            disabled={!s.extension} onChange={(ctcTint) => set({ ctcTint })} />
        </Section>

        <div className="hr-fade" />

        <Section id="disk" icon={<Spiral />} label="Accretion disk" {...sec('disk')}
          summary={sci(s.diskTemp, 0) + ' K · ' + s.diskOut.toFixed(0) + ' rg · h/r ' + s.diskH.toFixed(2)}>
          <ParamSlider label="Accretion brightness" min={0} max={3} step={0.05} value={s.diskBright}
            disp={s.diskBright.toFixed(2) + '×'} onChange={(diskBright) => set({ diskBright })} />
          <ParamSlider label="Outer radius" min={8} max={30} step={0.5} value={s.diskOut}
            disp={s.diskOut.toFixed(1) + ' rg'} onChange={(diskOut) => set({ diskOut })} />
          <ParamSlider label="Vertical thickness" min={0} max={0.18} step={0.005} value={s.diskH}
            disp={s.diskH < 0.0025 ? 'razor-thin' : 'h/r ' + s.diskH.toFixed(2)}
            onChange={(diskH) => set({ diskH })} />
          <ParamSlider label="Flare" min={1} max={2} step={0.05} value={s.diskFlare}
            disp={s.diskFlare < 1.0025 ? 'None' : s.diskFlare.toFixed(2) + '×'}
            onChange={(diskFlare) => set({ diskFlare })} />
          <ParamSlider label="Smoke opacity" min={1} max={3} step={0.05} value={s.smokeOpacity}
            disp={s.smokeOpacity.toFixed(2) + '×'} onChange={(smokeOpacity) => set({ smokeOpacity })} />
          <ParamSlider label="Smoke thickness" min={1} max={1.8} step={0.05} value={s.smokeThickness}
            disp={s.smokeThickness.toFixed(2) + '×'} onChange={(smokeThickness) => set({ smokeThickness })} />
          <ParamSlider label="Temperature" min={2000} max={15000} step={100} value={s.diskTemp}
            disp={sci(s.diskTemp, 0) + ' K'} tempTrack onChange={(diskTemp) => set({ diskTemp })} />
          <ParamSlider label="Orbital speed" min={0} max={3} step={0.05} value={s.diskSpeed}
            disp={s.diskSpeed.toFixed(2) + '×'} onChange={(diskSpeed) => set({ diskSpeed })} />
          <ParamSlider label="Debris haze" min={0.3} max={1} step={0.01}
            value={s.diskHaze} disp={s.diskHaze.toFixed(2) + '×'}
            onChange={(diskHaze) => set({ diskHaze })} />
          <ParamSlider label="Rock population" min={1} max={8} step={1} value={s.rockPopulation}
            disp={s.rockPopulation.toFixed(0) + '×'}
            onChange={(rockPopulation) => set({ rockPopulation: Math.round(rockPopulation) })} />
          <TogglePill label="Doppler beaming" on={s.beaming} onToggle={() => set({ beaming: !s.beaming })} />
          <TogglePill label="Gravitational redshift" on={s.redshift} onToggle={() => set({ redshift: !s.redshift })} />
          <TogglePill label="Orbital motion" on={s.playing} onToggle={() => set({ playing: !s.playing })} />
        </Section>

        <div className="hr-fade" />

        <Section id="env" icon={<ShootingStar />} label="Environment" {...sec('env')}
          summary={'stars ' + s.starDens.toFixed(1) + '× · tilt ' + s.galTilt.toFixed(0) + '°'}>
          <ParamSlider label="Star density" min={0} max={2} step={0.05} value={s.starDens}
            disp={s.starDens.toFixed(2) + '×'} onChange={(starDens) => set({ starDens })} />
          <ParamSlider label="Window starlight" min={0.25} max={4} step={0.05} value={s.windowStarlight}
            disp={s.windowStarlight.toFixed(2) + '×'} onChange={(windowStarlight) => set({ windowStarlight })} />
          <ParamSlider label="Star filter width" min={0.5} max={2} step={0.1} value={s.starFilterWidth}
            disp={s.starFilterWidth.toFixed(1) + '×'} onChange={(starFilterWidth) => set({ starFilterWidth })} />
          <ParamSlider label="Galaxy brightness" min={0} max={2} step={0.05} value={s.galBright}
            disp={s.galBright.toFixed(2) + '×'} onChange={(galBright) => set({ galBright })} />
          <ParamSlider label="Galaxy tilt" min={-80} max={80} step={1} value={s.galTilt}
            disp={s.galTilt.toFixed(0) + '°'} onChange={(galTilt) => set({ galTilt })} />
          <ParamSlider label="Nebula count" min={0} max={10} step={1} value={s.nebCount}
            disp={s.nebCount === 0 ? 'None' : s.nebCount.toFixed(0)}
            onChange={(nebCount) => set({ nebCount })} />
          <ParamSlider label="Nebula density" min={0} max={2} step={0.05} value={s.nebDens}
            disp={s.nebDens < 0.025 ? 'Off' : s.nebDens.toFixed(2) + '×'}
            onChange={(nebDens) => set({ nebDens })} />
          <ParamSlider label="Nebula size" min={0.3} max={2.5} step={0.05} value={s.nebSize}
            disp={s.nebSize.toFixed(2) + '×'} onChange={(nebSize) => set({ nebSize })} />
        </Section>

        <div className="hr-fade" />

        <Section id="render" icon={<Aperture />} label="Render" {...sec('render')}
          summary={(s.quality === 0 ? 'Auto' : s.quality + '%') + ' · ' + s.fov.toFixed(0) + '°'}>
          <ParamSlider label="Render scale" min={1} max={100} step={1}
            value={s.quality === 0 ? livePct : s.quality}
            disp={s.quality === 0 ? `auto · ${livePct}%` : `${s.quality}%`}
            disabled={s.quality === 0}
            onChange={(q) => set({ quality: Math.round(q) })} />
          <TogglePill label="Auto render scale" on={s.quality === 0}
            onToggle={() => set({ quality: s.quality === 0 ? livePct : 0 })} />
          <ParamSlider label="Field of view" min={35} max={95} step={1} value={s.fov}
            disp={s.fov.toFixed(0) + '°'} onChange={(fov) => set({ fov })} />
          <TogglePill label="Temporal antialiasing" on={s.taa}
            onToggle={() => set({ taa: !s.taa })} />
          <TogglePill label="Bloom effect" on={s.bloom > 0.004}
            onToggle={() => {
              if (s.bloom > 0.004) {
                lastBloom.current = s.bloom;
                set({ bloom: 0 });
              } else {
                set({ bloom: Math.max(0.05, lastBloom.current) });
              }
            }} />
          <ParamSlider label="Bloom" min={0} max={1.6} step={0.05} value={s.bloom}
            disp={s.bloom.toFixed(2)} onChange={(bloom) => {
              if (bloom > 0.004) lastBloom.current = bloom;
              set({ bloom });
            }} />
          <ParamSlider label="Exposure" min={0.25} max={2.5} step={0.05} value={s.exposure}
            disp={s.exposure.toFixed(2)} onChange={(exposure) => set({ exposure })} />
          <ParamSlider label="FPS cap" min={15} max={235} step={5}
            value={fpsLimited ? s.fpsCap : 120}
            disp={fpsLimited ? s.fpsCap.toFixed(0) + ' fps' : 'Uncapped'}
            disabled={!fpsLimited} onChange={(fpsCap) => set({ fpsCap })} />
          <TogglePill label="Limit frame rate" on={fpsLimited}
            onToggle={() => set({ fpsCap: fpsLimited ? 240 : 120 })} />
          <TogglePill label="Auto-orbit when idle" on={s.autoOrbit} onToggle={() => set({ autoOrbit: !s.autoOrbit })} />
          <button
            onClick={() => engineRef.current?.camera.reset()}
            className="cursor-pointer self-start rounded-md px-1 py-1 text-[12px] text-accent hover:bg-accent/10"
          >
            Reset view
          </button>
          {/* The page is distributed under GPL-3.0 (see the README): it has
              to say where its source is. */}
          <a
            href={SOURCE_URL}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1.5 self-start rounded-md px-1 py-1 text-[10.5px] text-neutral-500 hover:text-accent"
          >
            <GithubLogo size={13} weight="fill" />
            Source code · GPL-3.0
          </a>
        </Section>

      </div>

      <div className="absolute right-[5px] top-1/2 z-20 flex -translate-y-1/2 flex-col items-center gap-[7px]">
        {SECTIONS.map((d) => (
          <button
            key={d.id}
            aria-label={d.label}
            title={d.label}
            onClick={() => jump(d.id)}
            className={
              'w-1.5 flex-none cursor-pointer rounded-[3px] border-0 p-0 transition-all duration-300 ' +
              (activeSec === d.id
                ? 'h-5 bg-accent shadow-[0_0_10px] shadow-accent/60'
                : 'h-1.5 bg-neutral-700 hover:bg-neutral-500')
            }
          />
        ))}
      </div>
    </div>
  );
}
