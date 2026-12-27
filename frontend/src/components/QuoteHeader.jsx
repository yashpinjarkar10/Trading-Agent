import { useQuery } from '@tanstack/react-query';
import { quoteAPI } from '../services/api';
import SymbolSearch from './SymbolSearch';
import { shortSymbol } from '../utils/symbol';

const compact = (n) =>
  n == null ? 'n/a' : new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 2 }).format(n);
const plain = (n) =>
  n == null ? 'n/a' : new Intl.NumberFormat('en', { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(n);

function money(n, currency) {
  if (n == null) return 'n/a';
  try {
    return new Intl.NumberFormat('en', { style: 'currency', currency, currencyDisplay: 'narrowSymbol' }).format(n);
  } catch {
    return plain(n);
  }
}

export default function QuoteHeader({ symbol, onSelect, children }) {
  const { data: q, isLoading, error } = useQuery({
    queryKey: ['quote', symbol],
    queryFn: () => quoteAPI.get(symbol),
    refetchInterval: 60_000,
    retry: false,
  });

  if (error) {
    return (
      <div>
        <h1 className="sr-only">{shortSymbol(symbol)}</h1>
        <SymbolSearch name={shortSymbol(symbol)} onSelect={onSelect} />
        <p className="mt-1 text-text-secondary">
          {error.response?.data?.detail || 'Prices are unavailable right now.'}
          {error.response?.status === 404 && ' Click the name above to search for another.'}
        </p>
      </div>
    );
  }

  const change = q?.price != null && q?.previous_close ? q.price - q.previous_close : null;
  const up = change >= 0;

  return (
    <div className="flex flex-wrap items-end justify-between gap-x-10 gap-y-5">
      <div className="min-w-0">
        <h1 className="sr-only">{q?.name || shortSymbol(symbol)}</h1>
        <SymbolSearch name={q?.name || shortSymbol(symbol)} onSelect={onSelect} />
        <p className="text-sm text-text-muted">
          {isLoading ? 'Loading price' : [`${shortSymbol(symbol)} on ${q.exchange === 'CCC' ? 'Crypto' : q.exchange || 'its exchange'}`, q.sector].filter(Boolean).join(', ')}
        </p>
        <p className="mt-2 flex flex-wrap items-baseline gap-x-3">
          <span className="text-[44px] sm:text-[56px] leading-none font-extrabold tracking-tight">{q ? money(q.price, q.currency) : '\u00a0'}</span>
          {change != null && (
            <span className={`text-lg font-semibold ${up ? 'text-accent-green' : 'text-accent-red'}`}>
              {up ? 'up' : 'down'} {plain(Math.abs(change))} ({plain(Math.abs((change / q.previous_close) * 100))}%)
            </span>
          )}
        </p>
      </div>

      {q && (
        <div className="flex flex-wrap items-end gap-x-9 gap-y-4 text-sm">
          <YearRange low={q.year_low} high={q.year_high} price={q.price} />
          {q.market_cap != null && <Figure label="Market value" value={compact(q.market_cap)} />}
          {q.pe != null && <Figure label="Price to earnings" value={q.pe.toFixed(1)} />}
          <Figure label="Shares traded" value={compact(q.volume)} />
          {children}
        </div>
      )}
    </div>
  );
}

function Figure({ label, value }) {
  return (
    <div>
      <div className="text-text-muted">{label}</div>
      <div className="text-base font-semibold">{value}</div>
    </div>
  );
}

function YearRange({ low, high, price }) {
  if (low == null || high == null || high <= low) return null;
  const at = Math.min(100, Math.max(0, ((price - low) / (high - low)) * 100));
  return (
    <div className="w-52">
      <div className="text-text-muted">Range over one year</div>
      <div className="relative h-1.5 my-2 rounded-full bg-accent-soft">
        <span className="absolute -top-1 w-1 h-3.5 -ml-0.5 rounded-sm bg-accent" style={{ left: `${at}%` }} />
      </div>
      <div className="flex justify-between font-semibold"><span>{plain(low)}</span><span>{plain(high)}</span></div>
    </div>
  );
}
