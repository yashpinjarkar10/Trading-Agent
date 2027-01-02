import { useEffect, useId, useRef, useState } from 'react';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { ChevronDown } from 'lucide-react';
import { quoteAPI } from '../services/api';
import { load, save } from '../utils/storage';
import { shortSymbol } from '../utils/symbol';
import { cn } from '../utils/cn';

const RECENT_KEY = 'trading_agent_recent';
const POPULAR = [
  ['RELIANCE.NS', 'Reliance Industries', 'NSE'], ['TCS.NS', 'Tata Consultancy Services', 'NSE'],
  ['HDFCBANK.NS', 'HDFC Bank', 'NSE'], ['^NSEI', 'Nifty 50 index', 'NSE'],
  ['AAPL', 'Apple', 'NASDAQ'], ['NVDA', 'NVIDIA', 'NASDAQ'], ['BTC-USD', 'Bitcoin', 'Crypto'],
].map(([symbol, name, exchange]) => ({ symbol, ticker: shortSymbol(symbol), name, exchange }));

/**
 * The stock's name on the page, which is also the search: click it, type a
 * company or symbol, pick from the list. Pressing / does the same.
 */
export default function SymbolSearch({ name, onSelect }) {
  const listId = useId();
  const [open, setOpen] = useState(false);
  const [text, setText] = useState('');
  const [edited, setEdited] = useState(false);
  const [query, setQuery] = useState('');
  const [active, setActive] = useState(0);
  const [recent, setRecent] = useState(() => load(RECENT_KEY, []));
  const inputRef = useRef(null);
  const listRef = useRef(null);
  const typed = edited ? text.trim() : '';

  useEffect(() => {
    const timer = setTimeout(() => setQuery(typed), 150);
    return () => clearTimeout(timer);
  }, [typed]);

  const { data, error, isFetching } = useQuery({
    queryKey: ['search', query.toLowerCase()],
    queryFn: ({ signal }) => quoteAPI.search(query, signal),
    enabled: open && query.length > 0,
    placeholderData: keepPreviousData,
    staleTime: 60 * 60_000,
    retry: false,
  });

  const settled = query === typed && !isFetching;
  const suggestions = [...recent, ...POPULAR.filter((p) => !recent.some((r) => r.symbol === p.symbol))].slice(0, 8);
  const items = typed ? (error ? [] : data || []) : suggestions;

  useEffect(() => setActive(0), [query, open]);
  useEffect(() => {
    listRef.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' });
  }, [active]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key !== '/' || e.metaKey || e.ctrlKey || e.altKey || e.target.closest('input, textarea, [contenteditable]')) return;
      if (!inputRef.current?.offsetParent) return; // the copy on the page not being shown
      e.preventDefault();
      inputRef.current.focus();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const close = () => {
    setOpen(false);
    setQuery('');
    inputRef.current?.blur();
  };

  const pick = (item) => {
    if (!item) return;
    const next = [item, ...recent.filter((r) => r.symbol !== item.symbol)].slice(0, 5);
    setRecent(next);
    save(RECENT_KEY, next);
    onSelect(item.symbol);
    close();
  };

  const onKeyDown = async (e) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (items.length) setActive((i) => (i + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length);
    } else if (e.key === 'Escape') {
      close();
    } else if (e.key === 'Enter') {
      e.preventDefault();
      if (!typed || settled) return pick(items[active]);
      // Enter pressed before the list caught up: wait for the right answer.
      setQuery(typed);
      try {
        const found = await quoteAPI.search(typed);
        if (inputRef.current?.value.trim() === typed) pick(found[0]);
      } catch { /* the list shows the error */ }
    }
  };

  return (
    <div className="relative w-fit max-w-full text-2xl sm:text-[28px] leading-tight font-bold">
      <div className={cn('relative -ml-2 max-w-[calc(100%+0.5rem)] rounded border-2 flex items-center', open ? 'w-[min(26rem,calc(100vw-2rem))] border-accent bg-bg' : 'border-transparent hover:bg-accent-soft')}>
        {/* Sizes the box to the name; the input lies on top of it. */}
        <span aria-hidden="true" className="invisible whitespace-pre truncate pl-1.5 pr-10 py-0.5">{name}</span>
        <input
          ref={inputRef}
          role="combobox"
          aria-label="Stock. Type to search by name or symbol"
          aria-expanded={open}
          aria-controls={listId}
          aria-autocomplete="list"
          aria-activedescendant={open && items[active] ? `${listId}-${active}` : undefined}
          value={open ? text : name}
          placeholder="Company or symbol"
          onFocus={(e) => { setText(name); setEdited(false); setRecent(load(RECENT_KEY, [])); setOpen(true); const el = e.target; requestAnimationFrame(() => el.select()); }}
          onBlur={() => setOpen(false)}
          onChange={(e) => { setText(e.target.value); setEdited(true); }}
          onKeyDown={onKeyDown}
          autoComplete="off"
          spellCheck="false"
          className="absolute inset-0 w-full pl-1.5 pr-10 bg-transparent font-bold truncate cursor-pointer focus:cursor-text focus:outline-none placeholder:text-text-muted placeholder:font-normal"
        />
        <ChevronDown aria-hidden="true" className={cn('absolute right-2 w-6 h-6 text-accent pointer-events-none transition-transform', open && 'rotate-180')} />
      </div>

      {open && (
        // Keeping the mouse press from blurring the input lets the click land.
        <div onMouseDown={(e) => e.preventDefault()} className="absolute -left-2 top-full mt-1 w-[calc(100vw-1rem)] sm:w-[30rem] z-50 text-base leading-normal font-normal bg-bg-elevated text-text-primary border border-border-strong rounded shadow-lg overflow-hidden">
          {!typed && <p className="px-4 pt-3 pb-1 text-sm text-text-muted">{recent.length ? 'Recent and popular' : 'Popular'}</p>}
          <ul id={listId} ref={listRef} role="listbox" aria-label="Stocks" className={cn('max-h-[60vh] overflow-y-auto', typed && !settled && 'opacity-60')}>
            {items.map((item, i) => (
              <li
                key={item.symbol}
                id={`${listId}-${i}`}
                role="option"
                aria-selected={i === active}
                onMouseMove={() => i !== active && setActive(i)}
                onClick={() => pick(item)}
                className={cn('flex items-center gap-3 px-4 h-12 cursor-pointer', i === active && 'bg-accent-soft')}
              >
                <span className="w-28 shrink-0 truncate font-semibold">{shortSymbol(item.symbol)}</span>
                <span className="flex-1 truncate text-[15px] text-text-secondary">{item.name}</span>
                <span className="shrink-0 text-sm text-text-muted text-right">
                  {item.type && !['Stock', item.exchange].includes(item.type) ? `${item.type}, ` : ''}{item.exchange}
                </span>
              </li>
            ))}
          </ul>
          {typed && items.length === 0 && (
            <p role="status" className="px-4 py-4 text-[15px] text-text-secondary">
              {!settled ? 'Searching' : error ? 'Search isn’t answering right now. Try again in a moment.' : `Nothing matches “${typed}”. Try the company’s full name.`}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
