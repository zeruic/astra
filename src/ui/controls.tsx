import * as RSlider from '@radix-ui/react-slider';
import { CaretDown } from '@phosphor-icons/react';
import type { ReactNode } from 'react';

/* Temperature slider track — blackbody ramp, a Nocturne-ified port of the
   prototype's custom track. */
const TEMP_TRACK = 'linear-gradient(90deg,#b0421f 0%,#e08a35 30%,#f5daa6 55%,#f0f2ff 75%,#a9c2ff 100%)';

export function ParamSlider(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  disp: string;
  onChange: (v: number) => void;
  disabled?: boolean;
  tempTrack?: boolean;
}) {
  return (
    <div className={'flex flex-col gap-px ' + (props.disabled ? 'pointer-events-none opacity-40' : '')}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[12px] text-neutral-400">{props.label}</span>
        <span className="tabular text-[11.5px] text-neutral-200">{props.disp}</span>
      </div>
      <RSlider.Root
        className="relative flex h-[18px] w-full touch-none select-none items-center pointer-coarse:h-8"
        min={props.min} max={props.max} step={props.step}
        value={[props.value]}
        disabled={props.disabled}
        onValueChange={([v]) => props.onChange(v)}
      >
        <RSlider.Track
          className="relative h-[3px] grow rounded-full bg-neutral-800 pointer-coarse:h-1"
          style={props.tempTrack ? { background: TEMP_TRACK } : undefined}
        >
          {!props.tempTrack && <RSlider.Range className="absolute h-full rounded-full bg-accent" />}
        </RSlider.Track>
        <RSlider.Thumb
          aria-label={props.label}
          className="block size-[11px] cursor-pointer rounded-full border-[1.5px] border-accent bg-ground pointer-coarse:size-[18px]"
        />
      </RSlider.Root>
    </div>
  );
}

export function TogglePill(props: { label: string; on: boolean; onToggle: () => void }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <span className="text-[12px] text-neutral-400">{props.label}</span>
      <button
        onClick={props.onToggle}
        aria-pressed={props.on}
        aria-label={props.label}
        className={
          'cursor-pointer rounded-full border px-[11px] py-0.5 text-[11px] transition-colors pointer-coarse:px-4 pointer-coarse:py-1.5 ' +
          (props.on
            ? 'border-accent bg-accent/14 text-accent-200 hover:bg-accent/22'
            : 'border-neutral-800 bg-transparent text-neutral-500 hover:border-neutral-600 hover:text-neutral-300')
        }
      >
        {props.on ? 'On' : 'Off'}
      </button>
    </div>
  );
}

export function Segmented<T extends string>(props: {
  options: { id: T; label: string; tip?: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex gap-1 rounded-md border border-neutral-900 bg-neutral-900/45 p-1">
      {props.options.map((o) => (
        <button
          key={o.id}
          title={o.tip}
          aria-pressed={props.value === o.id}
          onClick={() => props.onChange(o.id)}
          className={
            'min-w-0 flex-1 cursor-pointer rounded-sm border px-0.5 py-[7px] text-[10.5px] font-medium transition-all pointer-coarse:py-[9px] ' +
            (props.value === o.id
              ? 'border-accent bg-accent/12 text-accent-200 shadow-[0_0_10px] shadow-accent/18'
              : 'border-transparent text-neutral-400 hover:bg-ink/6 hover:text-neutral-200')
          }
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Section(props: {
  id: string;
  icon: ReactNode;
  label: string;
  summary: string;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}) {
  return (
    <div data-sec={props.id} className="flex flex-none flex-col">
      <button
        onClick={props.onToggle}
        className="flex w-full cursor-pointer items-center gap-2 rounded-sm px-0.5 py-[7px] text-left hover:bg-ink/5 pointer-coarse:py-[11px]"
      >
        <span className="flex-none text-[14px] text-accent-300">{props.icon}</span>
        <span className="whitespace-nowrap text-[10.5px] font-medium uppercase tracking-[0.12em] text-neutral-300">
          {props.label}
        </span>
        <span className="tabular min-w-0 flex-1 overflow-hidden text-ellipsis whitespace-nowrap text-right text-[10.5px] text-neutral-600">
          {props.open ? '' : props.summary}
        </span>
        <CaretDown
          size={12}
          className="flex-none text-neutral-500 transition-transform duration-[250ms]"
          style={{ transform: `rotate(${props.open ? 180 : 0}deg)` }}
        />
      </button>
      {props.open && <div className="flex flex-col gap-2.5 px-0.5 pb-1.5 pt-1">{props.children}</div>}
    </div>
  );
}
