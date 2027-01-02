import { useEffect } from 'react';
import { CATEGORIES } from '../../config/categories';
import { cn } from '../../utils/cn';

const TIME_RANGES = [
  { id: '24h', label: '24 hours' },
  { id: '7d', label: '7 days' },
  { id: '30d', label: '30 days' },
];

export const DEFAULT_FILTERS = {
  categories: CATEGORIES.map((c) => c.id),
  minSeverity: 4, // 3 is the disaster feed's lowest alert, and more than half of everything
  minMarketImpact: 1,
  timeRangeId: '7d',
};

const LS_KEY = 'tradingagent.eventFilters.v3';

export function loadFilters() {
  try {
    return { ...DEFAULT_FILTERS, ...JSON.parse(localStorage.getItem(LS_KEY) || '{}') };
  } catch {
    return DEFAULT_FILTERS;
  }
}

export default function FilterBar({ filters, onChange }) {
  useEffect(() => {
    try { localStorage.setItem(LS_KEY, JSON.stringify(filters)); } catch { /* storage may be blocked */ }
  }, [filters]);

  const all = filters.categories.length === CATEGORIES.length;
  // From "all", the first click shows only that category; after that clicks add and remove.
  const toggle = (id) => {
    let next = all ? [id] : filters.categories.includes(id) ? filters.categories.filter((c) => c !== id) : [...filters.categories, id];
    if (next.length === 0) next = DEFAULT_FILTERS.categories;
    onChange({ ...filters, categories: next });
  };

  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-3 text-sm max-sm:flex-nowrap max-sm:gap-x-4 max-sm:overflow-x-auto max-sm:-mx-4 max-sm:px-4 max-sm:-my-1 max-sm:py-1 max-sm:[&>*]:shrink-0">
      <div role="group" aria-label="Time range" className="flex border border-border-strong divide-x divide-border-strong">
        {TIME_RANGES.map((t) => (
          <button key={t.id} aria-pressed={filters.timeRangeId === t.id} onClick={() => onChange({ ...filters, timeRangeId: t.id })}
            className={cn('h-8 px-3 focus-ring', filters.timeRangeId === t.id ? 'bg-accent-fill text-white font-medium' : 'hover:bg-bg-subtle')}>
            {t.label}
          </button>
        ))}
      </div>

      <div role="group" aria-label="Categories" className="flex sm:flex-wrap gap-1.5">
        <button aria-pressed={all} onClick={() => onChange({ ...filters, categories: DEFAULT_FILTERS.categories })}
          className={cn('h-8 px-2.5 border focus-ring', all ? 'border-text-primary font-medium' : 'hover:bg-bg-subtle')}>All</button>
        {CATEGORIES.map((c) => {
          const on = filters.categories.includes(c.id);
          return (
            <button key={c.id} aria-pressed={!all && on} onClick={() => toggle(c.id)}
              className={cn('h-8 px-2.5 border flex items-center gap-2 focus-ring', !all && on ? 'border-text-primary font-medium' : 'hover:bg-bg-subtle', !on && 'text-text-muted')}>
              <span className="w-2.5 h-2.5" style={{ background: c.color, opacity: on ? 1 : 0.35 }} />{c.label}
            </button>
          );
        })}
      </div>

      <Minimum label="Severity" from={4} value={filters.minSeverity} onChange={(v) => onChange({ ...filters, minSeverity: v })} />
      <Minimum label="Market impact" value={filters.minMarketImpact} onChange={(v) => onChange({ ...filters, minMarketImpact: v })} />
    </div>
  );
}

function Minimum({ label, from = 3, value, onChange }) {
  return (
    <label className="flex items-center gap-2">
      {label}
      <select value={value} onChange={(e) => onChange(Number(e.target.value))} className="h-8 px-2 text-base lg:text-sm border border-border-strong bg-bg-elevated focus-ring">
        <option value={1}>Any</option>
        {[from, 5, 7, 9].map((n) => <option key={n} value={n}>{n} or more</option>)}
      </select>
    </label>
  );
}
