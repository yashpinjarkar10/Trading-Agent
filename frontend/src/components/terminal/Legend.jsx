import { useCallback, useEffect, useState } from 'react';
import { ChevronDown, ChevronUp, Eye, EyeOff, Settings2, X } from 'lucide-react';
import { cn } from '../../utils/cn';

const short = (v) => (Math.abs(v) >= 1e6 ? `${(v / 1e6).toFixed(2)}M` : Math.abs(v) >= 1e4 ? `${(v / 1e3).toFixed(2)}K` : Math.round(v));

/** Name, prices under the crosshair, and each indicator's values, on top of its pane. */
export default function Legend({ kit, link, title, data, precision, rows, studies, onStudy }) {
  const [time, setTime] = useState(null);
  const [tops, setTops] = useState([0]);
  const [open, setOpen] = useState(() => window.innerWidth >= 640);
  const place = useCallback(() => {
    if (!kit.current) return;
    let y = 0;
    const next = kit.current.chart.panes().map((p) => { const top = y; y += p.getHeight() + 1; return top; });
    setTops((now) => (now.join() === next.join() ? now : next));
  }, [kit]);
  useEffect(() => { link.current = { tell: setTime, place }; }, [link, place]);

  const i = time ? data.findIndex((b) => b.time === time) : data.length - 1;
  const bar = data[i] || data[data.length - 1];
  const before = data[(i < 0 ? data.length - 1 : i) - 1] || bar;
  const diff = bar.close - before.close;
  const tint = bar.close >= bar.open ? 'text-arena-up' : 'text-arena-down';
  const fix = (v) => v.toFixed(precision);
  const volume = studies.find((s) => s.id === 'volume');
  const upper = rows.filter((r) => !r.pane);
  const count = upper.length + (volume ? 1 : 0);

  return (
    <div className="absolute inset-0 z-[5] pointer-events-none text-[13px] leading-5 select-none">
      <div className="absolute left-2 top-2 max-w-[calc(100%-5rem)]">
        <p className="flex flex-wrap gap-x-2 tabular-nums">
          <b className="text-[15px] font-semibold text-arena-text">{title}</b>
          <span className="hidden sm:inline">{[['O', 'open'], ['H', 'high'], ['L', 'low'], ['C', 'close']].map(([k, f]) => <span key={k} className="mr-2"><span className="text-arena-muted">{k}</span><span className={tint}>{fix(bar[f])}</span></span>)}</span>
          <span className={cn(diff >= 0 ? 'text-arena-up' : 'text-arena-down')}>{diff >= 0 ? '+' : '−'}{fix(Math.abs(diff))} ({diff >= 0 ? '+' : '−'}{Math.abs((diff / before.close) * 100).toFixed(2)}%)</span>
        </p>
        {open && volume && <Row name="Volume" study={volume} onStudy={onStudy}>{!volume.hidden && <span className={tint}>{short(bar.volume)}</span>}</Row>}
        {open && upper.map((r) => <Study key={r.key} row={r} time={bar.time} onStudy={onStudy} fix={fix} />)}
        {count > 0 && <button type="button" aria-label={open ? 'Hide indicator names' : 'Show indicator names'} aria-expanded={open} onClick={() => setOpen(!open)} className="pointer-events-auto mt-1 h-5 px-1 flex items-center gap-1 rounded border border-arena-line bg-arena text-arena-muted hover:text-arena-text">{open ? <ChevronUp className="w-3.5 h-3.5" /> : <><ChevronDown className="w-3.5 h-3.5" /><span className="text-xs">{count}</span></>}</button>}
      </div>
      {rows.filter((r) => r.pane && tops[r.pane] !== undefined).map((r) => <div key={r.key} className="absolute left-2" style={{ top: tops[r.pane] + 4 }}><Study row={r} time={bar.time} onStudy={onStudy} fix={fix} /></div>)}
    </div>
  );
}

function Study({ row, time, onStudy, fix }) {
  const numbers = Object.values({ ...row.def.defaultInputs, ...row.inputs }).filter((v) => typeof v === 'number').slice(0, 3);
  return (
    <Row name={row.def.shortName || row.def.name} note={numbers.join(' ')} study={row} onStudy={onStudy} settings={row.def.inputConfig?.length > 0}>
      {row.values.map((v, i) => { const p = v.points.get(time); return p && Number.isFinite(p.value) ? <span key={i} style={{ color: p.color || v.color }}>{Math.abs(p.value) >= 1e4 ? short(p.value) : fix(p.value)}</span> : null; })}
    </Row>
  );
}

function Row({ name, note, study, onStudy, settings, children }) {
  const button = 'p-1 rounded hover:bg-arena-raised text-arena-muted hover:text-arena-text arena-focus';
  return (
    <div className="group pointer-events-auto w-max max-w-full flex items-center gap-2 px-1 -mx-1 rounded border border-transparent hover:border-arena-line hover:bg-arena tabular-nums">
      <span className={cn('truncate', study.hidden ? 'text-arena-muted/60' : 'text-arena-text')}>{name}{note && <span className="text-arena-muted"> {note}</span>}</span>
      {children}
      <span className="flex max-w-0 overflow-hidden group-hover:max-w-[6rem] group-focus-within:max-w-[6rem]">
        <button type="button" aria-label={`${study.hidden ? 'Show' : 'Hide'} ${name}`} onClick={() => onStudy('hide', study.key)} className={button}>{study.hidden ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}</button>
        {settings && <button type="button" aria-label={`${name} settings`} onClick={() => onStudy('settings', study.key)} className={button}><Settings2 className="w-3.5 h-3.5" /></button>}
        <button type="button" aria-label={`Remove ${name}`} onClick={() => onStudy('remove', study.key)} className={button}><X className="w-3.5 h-3.5" /></button>
      </span>
    </div>
  );
}
