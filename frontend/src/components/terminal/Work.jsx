import { useCallback, useEffect, useRef, useState } from 'react';
import { calm } from '../arena/motion';
import { workOf } from './bot';

const ROWS = 4;

/** What the hands have found so far: [lines, say]. A line is added as its hand finishes measuring. */
export function useWork(mind) {
  const [lines, setLines] = useState([]);
  const latest = useRef(mind);
  latest.current = mind;
  const say = useCallback((id) => setLines((old) => [...old, ...workOf(latest.current).filter((l) => (id === 'order' ? !l.id : l.id === id)).map((l, i) => ({ ...l, n: (old[old.length - 1]?.n ?? 0) + i + 1 }))].slice(-ROWS)), []);
  return [lines, say];
}

/** The AI's work, written out as it happens. */
export default function Work({ mind, lines, candle, working }) {
  const [still, setStill] = useState(calm);
  useEffect(() => { setStill(calm()); }, []);
  if (!working) return <p className="px-3 py-2 h-[88px] text-[13px] leading-[18px]">{mind?.says || 'Starts reading the chart as soon as you move one candle.'}</p>;
  const shown = still || !lines.length ? workOf(mind).slice(-ROWS) : lines;
  return (
    <div aria-label={`Candle ${candle}: ${mind.says}`} role="img" className="h-[88px] px-3 py-1.5 overflow-hidden text-xs leading-[19px]">
      {shown.map(({ n, tag, color, text }, i) => <p key={n ?? tag} className="bot-line flex gap-2"><span className="w-[68px] shrink-0 font-semibold" style={{ color }}>{tag}</span><span className="truncate text-arena-text" title={text}>{text}{i === shown.length - 1 && !still && <span className="bot-caret" />}</span></p>)}
    </div>
  );
}
