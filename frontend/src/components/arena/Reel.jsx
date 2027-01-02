import { useEffect, useRef, useState } from 'react';
import { calm, cue } from './motion';
import { cn } from '../../utils/cn';

/** Spins through `items`, slows down, and stops on `children`. */
export default function Reel({ label, items, children, ms = 1500, delay = 0, onStop, sound = true, big, className }) {
  const [at, setAt] = useState(0);
  const [stopped, setStopped] = useState(false);
  const stop = useRef(onStop);
  stop.current = onStop;
  const list = useRef(items);

  useEffect(() => {
    const end = () => { setStopped(true); stop.current?.(); };
    if (calm()) { end(); return; }
    const began = performance.now() + delay;
    let timer;
    const turn = () => {
      const part = (performance.now() - began) / ms;
      if (part >= 1) { if (sound) cue('tick'); return end(); }
      setAt((n) => n + 1);
      timer = setTimeout(turn, 55 + 220 * Math.max(part, 0) ** 3);
    };
    turn();
    return () => clearTimeout(timer);
  }, [ms, delay, sound]);

  return (
    <div className={cn('overflow-hidden', !big && 'rounded border bg-arena-panel px-4 py-3', stopped && !big && 'arena-lock', className)}>
      <p className={big ? 'text-arena-muted' : 'text-sm text-arena-muted'}>{label}</p>
      <div className={cn('overflow-hidden font-bold truncate', big ? 'h-11 text-3xl leading-[2.75rem] tracking-tight' : 'h-8 text-xl leading-8')} aria-live="polite">
        {stopped ? children : <span key={at} aria-hidden="true" className="arena-reel block truncate text-arena-muted">{list.current[at % list.current.length]}</span>}
      </div>
    </div>
  );
}

const shuffle = (list) => list.map((v) => [Math.random(), v]).sort((a, b) => a[0] - b[0]).map(([, v]) => v);
export const spinNames = (markets) => shuffle((markets || []).map((m) => m.name)).concat(markets?.length ? [] : ['Searching']);
export const spinDates = () => Array.from({ length: 24 }, () => new Date(Date.now() - Math.random() * 6e10).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }));
