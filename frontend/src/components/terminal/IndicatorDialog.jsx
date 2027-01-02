import { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Search, Star } from 'lucide-react';
import { cn } from '../../utils/cn';
import { Notice } from '../arena/bits';
import Dialog from './Dialog';
import { GROUP_NAMES, POPULAR, studyList } from './studies';

const PAGE = 60;

/** Search and add any indicator. Stays open, so several can be added. */
export default function IndicatorDialog({ studies, add, favorites, setFavorites, onClose }) {
  const [all, setAll] = useState(null);
  const [failed, setFailed] = useState(false);
  const [text, setText] = useState('');
  const [tab, setTab] = useState('top');
  const [count, setCount] = useState(PAGE);
  const list = useRef(null);
  const load = () => { setFailed(false); studyList().then(setAll, () => setFailed(true)); };
  useEffect(load, []);
  useEffect(() => { setCount(PAGE); list.current?.scrollTo(0, 0); }, [text, tab]);

  const found = useMemo(() => {
    if (!all) return [];
    const words = text.toLowerCase().split(/\s+/).filter(Boolean);
    if (!words.length) {
      if (tab === 'top') return POPULAR.map((id) => all.find((s) => s.id === id)).filter(Boolean);
      if (tab === 'stars') return all.filter((s) => favorites.includes(s.id));
      return all.filter((s) => s.group === tab);
    }
    // Searches everything, best names first
    const score = (s) => {
      const [name, short] = [s.name.toLowerCase(), (s.short || '').toLowerCase()];
      if (!words.every((w) => name.includes(w) || short.includes(w) || s.id.includes(w))) return -1;
      return (short === words.join(' ') ? 8 : 0) + (name.startsWith(words[0]) ? 4 : 0) + (s.group === 's' ? 3 : 0) + (POPULAR.includes(s.id) ? 2 : 0);
    };
    return all.map((s) => [score(s), s]).filter(([n]) => n >= 0).sort((a, b) => b[0] - a[0]).map(([, s]) => s);
  }, [all, text, tab, favorites]);
  const used = new Set(studies.map((s) => s.id));
  const tabs = [['top', 'Popular'], ['stars', 'Favourites'], ...Object.entries(GROUP_NAMES)];

  return (
    <Dialog title="Indicators" onClose={onClose} className="w-[min(780px,calc(100vw-1rem))] h-[min(640px,calc(100dvh-1rem))]">
      <label className="flex items-center gap-3 px-5 h-12 border-y focus-within:bg-arena-raised shrink-0">
        <Search className="w-5 h-5 text-arena-muted" strokeWidth={1.5} /><span className="sr-only">Search indicators</span>
        <input
          autoFocus type="text" role="searchbox" autoComplete="off" value={text} onChange={(e) => setText(e.target.value)} placeholder={all ? `Search ${all.length.toLocaleString('en-US')} indicators` : 'Search'} className="flex-1 min-w-0 h-full bg-transparent outline-none text-[15px] placeholder:text-arena-muted"
          onKeyDown={(e) => { if (e.key === 'Enter' && found[0]) add(found[0].id); }}
        />
      </label>
      <div className="flex-1 min-h-0 flex flex-col sm:flex-row">
        <div role="group" aria-label="Lists" className="flex sm:flex-col sm:w-48 shrink-0 overflow-x-auto p-2 gap-0.5 sm:border-r">
          {tabs.map(([id, name]) => <button key={id} type="button" aria-pressed={!text && tab === id} onClick={() => { setTab(id); setText(''); }} className={cn('h-9 px-3 rounded text-left text-sm whitespace-nowrap arena-focus -outline-offset-2', !text && tab === id ? 'bg-arena-line font-semibold' : 'hover:bg-arena-raised')}>{name}</button>)}
        </div>
        <ul ref={list} className="flex-1 min-h-0 overflow-y-auto py-2" onScroll={(e) => { const t = e.currentTarget; if (t.scrollHeight - t.scrollTop - t.clientHeight < 300 && count < found.length) setCount(count + PAGE); }}>
          {failed && <li className="p-4"><Notice retry={load}>The list didn’t load.</Notice></li>}
          {!all && !failed && Array.from({ length: 9 }, (_, i) => <li key={i} className="arena-skeleton h-6 mx-5 my-3 rounded" />)}
          {all && !found.length && <li className="px-5 py-8 text-center text-arena-muted">{text ? `Nothing called “${text}”.` : 'Press the star next to an indicator to keep it here.'}</li>}
          {found.slice(0, count).map((s) => {
            const star = favorites.includes(s.id);
            return (
              <li key={s.id} className="group flex items-center hover:bg-arena-raised">
                <button type="button" aria-label={`Favourite ${s.name}`} aria-pressed={star} onClick={() => setFavorites(star ? favorites.filter((f) => f !== s.id) : [...favorites, s.id])} className={cn('ml-2 p-2 arena-focus -outline-offset-2 rounded', star ? 'text-arena-ai' : 'text-arena-muted sm:opacity-0 group-hover:opacity-100 focus-visible:opacity-100')}><Star className="w-4 h-4" fill={star ? 'currentColor' : 'none'} /></button>
                <button type="button" onClick={() => add(s.id)} className="flex-1 min-w-0 min-h-10 pr-5 flex items-center gap-3 text-left text-[15px] arena-focus -outline-offset-2">
                  <span className="flex-1 truncate">{s.name}</span>
                  {used.has(s.id) && <Check className="w-4 h-4 text-arena-up" aria-label="On the chart" />}
                  <span className="text-xs text-arena-muted truncate max-w-[9rem]">{s.category}</span>
                </button>
              </li>
            );
          })}
        </ul>
      </div>
    </Dialog>
  );
}
