import { useEffect, useRef } from 'react';
import { CATEGORY_COLOR, CATEGORY_LABEL } from '../../config/categories';
import { cn } from '../../utils/cn';

export default function RecentList({ events, selectedId, onSelect }) {
  const selectedRef = useRef(null);
  useEffect(() => {
    // Scroll only the list; scrollIntoView would also move the page on phones.
    const row = selectedRef.current;
    const list = row?.closest('ul');
    if (!list) return;
    const above = row.offsetTop < list.scrollTop;
    const below = row.offsetTop + row.offsetHeight > list.scrollTop + list.clientHeight;
    if (above || below) list.scrollTo({ top: row.offsetTop - list.clientHeight / 3, behavior: 'smooth' });
  }, [selectedId]);

  if (events.length === 0) {
    return <p className="p-4 text-sm text-text-secondary">No events match. Pick a longer time range or more categories.</p>;
  }
  return (
    <ul className="relative h-full overflow-y-auto divide-y">
      {events.map((e) => (
        <li key={e.id} ref={e.id === selectedId ? selectedRef : undefined}>
          <button
            onClick={() => onSelect(e)}
            aria-pressed={e.id === selectedId}
            className={cn('w-full text-left px-4 py-2.5 border-l-4 focus:outline-none focus-visible:bg-accent-soft', e.id === selectedId ? 'bg-accent-soft' : 'hover:bg-bg-subtle')}
            style={{ borderLeftColor: CATEGORY_COLOR[e.category] }}
          >
            <span className="block text-[15px] font-medium leading-snug line-clamp-2">{e.title}</span>
            <span className="block mt-0.5 text-sm text-text-muted truncate">{CATEGORY_LABEL[e.category]}, {when(e.occurred_at)}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

function when(iso) {
  const minutes = Math.round((Date.now() - new Date(iso)) / 60000);
  const text = (n, unit) => new Intl.RelativeTimeFormat('en', { numeric: 'auto' }).format(-n, unit);
  if (Math.abs(minutes) < 60) return text(minutes, 'minute');
  if (Math.abs(minutes) < 48 * 60) return text(Math.round(minutes / 60), 'hour');
  return text(Math.round(minutes / 1440), 'day');
}
