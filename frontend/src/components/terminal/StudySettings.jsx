import { useEffect, useState } from 'react';
import Dialog from './Dialog';
import { loadStudy } from './studies';

const SOURCES = ['open', 'high', 'low', 'close', 'hl2', 'hlc3', 'ohlc4', 'hlcc4'];
const box = 'h-9 px-2 rounded border border-arena-line bg-arena text-sm text-arena-text arena-focus';
const hex = (c) => (/^#[0-9a-f]{6}/i.test(c) ? c.slice(0, 7) : '#2962ff');
/** An input can be switched off by another one: { input, eq } or { not }. */
const active = (rule, values) => !rule || typeof rule !== 'object' || (rule.not ? !values[rule.not] : rule.input ? ('eq' in rule ? values[rule.input] === rule.eq : Boolean(values[rule.input])) : true);

/** The form is built from what the indicator says it takes. Changes show on the chart at once. */
export default function StudySettings({ study, onChange, onClose }) {
  const [def, setDef] = useState(null);
  useEffect(() => { loadStudy(study.id).then(setDef, onClose); }, [study.id]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!def) return null;
  const values = { ...def.defaultInputs, ...study.inputs };
  const set = (id, value) => onChange({ ...study.inputs, [id]: value });
  let group;
  return (
    <Dialog title={def.shortName || def.name} onClose={onClose} className="w-[min(420px,calc(100vw-1rem))] max-h-[min(640px,calc(100dvh-1rem))]">
      <div className="flex-1 min-h-0 overflow-y-auto border-y px-5 py-3">
        {def.inputConfig.map((c) => {
          const heading = c.group && c.group !== group ? c.group : null;
          group = c.group;
          const value = values[c.id];
          const off = !active(c.active, values);
          const field = c.type === 'bool' ? <input type="checkbox" disabled={off} checked={Boolean(value)} onChange={(e) => set(c.id, e.target.checked)} className="w-4 h-4 accent-[#2962ff]" />
            : c.type === 'color' ? <input type="color" disabled={off} value={hex(value)} onChange={(e) => set(c.id, e.target.value + String(value).slice(7, 9))} className="w-10 h-8 rounded border border-arena-line bg-arena p-0.5" />
              : c.options || c.type === 'source' ? <select disabled={off} value={value} onChange={(e) => set(c.id, typeof value === 'number' ? Number(e.target.value) : e.target.value)} className={`${box} w-40`}>{(c.options || SOURCES).map((o) => <option key={o}>{o}</option>)}</select>
                : c.type === 'int' || c.type === 'float' ? <NumberBox disabled={off} config={c} value={value} onChange={(v) => set(c.id, v)} />
                  : <input type="text" disabled={off} value={value ?? ''} onChange={(e) => set(c.id, e.target.value)} className={`${box} w-40`} />;
          return (
            <div key={c.id}>
              {heading && <p className="pt-3 pb-1 text-[11px] uppercase tracking-wide text-arena-muted">{heading}</p>}
              <label className="flex items-center justify-between gap-4 min-h-11 text-sm aria-disabled:opacity-40" aria-disabled={off} title={c.tooltip}><span className="min-w-0">{String(c.title || c.id).trim()}</span>{field}</label>
            </div>
          );
        })}
      </div>
      <footer className="flex justify-between px-5 py-3">
        <button type="button" onClick={() => onChange({})} className="h-9 px-3 rounded text-sm border border-arena-line hover:bg-arena-line arena-focus">Reset</button>
        <form method="dialog"><button className="h-9 px-5 rounded text-sm font-semibold bg-arena-text text-arena hover:bg-white arena-focus">Ok</button></form>
      </footer>
    </Dialog>
  );
}

/** Half-typed and out-of-range numbers stay in the box and never reach the indicator. */
function NumberBox({ config, value, onChange, disabled }) {
  const [text, setText] = useState(null);
  return (
    <input
      type="number" disabled={disabled} min={config.min} max={config.max} step={config.step || (config.type === 'int' ? 1 : 'any')} value={text ?? value ?? ''} className={`${box} w-24 tabular-nums`} onBlur={() => setText(null)}
      onChange={(e) => { setText(e.target.value); const n = Number(e.target.value); if (e.target.value !== '' && n >= (config.min ?? -Infinity) && n <= Math.min(config.max ?? Infinity, config.type === 'int' ? 5000 : Infinity) && (config.type !== 'int' || Number.isInteger(n))) onChange(n); }}
    />
  );
}
