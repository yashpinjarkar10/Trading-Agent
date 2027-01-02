import { X } from 'lucide-react';
import { CATEGORY_COLOR, CATEGORY_LABEL } from '../../config/categories';
import { emitOpenTicker } from '../../services/events';

const SOURCE = { usgs: 'USGS', gdacs: 'GDACS', wikipedia: 'Wikipedia', forexfactory: 'Forex Factory' };

export default function EventBox({ event, onClose }) {
  const facts = [
    ['Where', event.location_name],
    ['When', new Date(event.occurred_at).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })],
    ['Severity', event.severity && `${event.severity} of 10`],
    ['Market impact', event.market_impact && `${event.market_impact} of 10`],
  ].filter(([, value]) => value);

  return (
    <div role="dialog" aria-label={event.title} className="w-[300px] bg-bg-elevated border border-border-strong font-sans text-sm text-text-primary">
      <div className="flex items-center justify-between pl-3 border-b">
        <span className="flex items-center gap-2 font-medium">
          <span className="w-2.5 h-2.5" style={{ background: CATEGORY_COLOR[event.category] }} />
          {CATEGORY_LABEL[event.category] || event.category}
        </span>
        <button onClick={onClose} aria-label="Close" className="w-9 h-9 grid place-items-center hover:bg-accent-soft focus-ring"><X className="w-4 h-4" /></button>
      </div>
      <div className="p-3 max-h-[230px] overflow-y-auto">
        <h3 className="text-base font-bold leading-snug">{event.title}</h3>
        {event.description && event.description !== event.location_name && (
          <p className="mt-1.5 leading-relaxed text-text-secondary whitespace-pre-line">{event.description}</p>
        )}
        <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
          {facts.map(([name, value]) => (
            <div key={name} className="contents"><dt className="text-text-muted">{name}</dt><dd>{value}</dd></div>
          ))}
        </dl>
        {event.affected_tickers?.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5">
            {event.affected_tickers.map((t) => (
              <button key={t} onClick={() => emitOpenTicker(t)} className="h-7 px-2 border border-accent text-accent font-medium hover:bg-accent-soft focus-ring">Open {t}</button>
            ))}
          </div>
        )}
      </div>
      {event.source_url && (
        <a href={event.source_url} target="_blank" rel="noopener noreferrer" className="block border-t px-3 py-2 font-medium text-accent hover:bg-accent-soft focus-ring">
          Read more on {SOURCE[event.source] || event.source}
        </a>
      )}
    </div>
  );
}
