import { Suspense, lazy, useCallback, useEffect, useState } from 'react';
import AppShell from './components/layout/AppShell';
import ChartView from './components/ChartView';
import ChatInterface from './components/ChatInterface';
import QuoteHeader from './components/QuoteHeader';
import ReportsPage from './pages/ReportsPage';
import { OPEN_TICKER_EVENT } from './services/events';
import { load, save } from './utils/storage';
import './styles/index.css';

const SYMBOL_KEY = 'trading_agent_symbol';
const REPORTS_KEY = 'trading_agent_reports';

// The map is heavy, so it only loads when opened.
const EventsPage = lazy(() => import('./pages/EventsPage'));

export default function App() {
  const [page, setPage] = useState('stock');
  const [symbol, setSymbol] = useState(() => load(SYMBOL_KEY, 'AAPL'));
  const [reports, setReports] = useState(() => load(REPORTS_KEY, {}));

  const setReport = useCallback((ticker, id, value) => {
    setReports((all) => ({ ...all, [ticker]: { ...all[ticker], [id]: value } }));
  }, []);

  useEffect(() => save(SYMBOL_KEY, symbol), [symbol]);
  // Finished reports survive a reload. The oldest go first once there are many.
  useEffect(() => {
    const done = Object.entries(reports)
      .map(([t, group]) => [t, Object.fromEntries(Object.entries(group).filter(([, r]) => r.status === 'done'))])
      .filter(([, group]) => Object.keys(group).length)
      .slice(-20);
    save(REPORTS_KEY, Object.fromEntries(done));
  }, [reports]);

  // A ticker clicked in an event's details opens that stock.
  useEffect(() => {
    const handler = (e) => {
      const t = e?.detail?.ticker;
      if (!t) return;
      setSymbol(String(t).toUpperCase());
      setPage('stock');
    };
    window.addEventListener(OPEN_TICKER_EVENT, handler);
    return () => window.removeEventListener(OPEN_TICKER_EVENT, handler);
  }, []);

  return (
    <AppShell current={page} onChange={setPage}>
      {/* Kept mounted so a chat in progress isn't lost when you look at another page. */}
      <div hidden={page !== 'stock'} className="lg:h-full">
        <div className="lg:h-full flex flex-col gap-6 px-4 lg:px-8 py-6">
          <QuoteHeader symbol={symbol} onSelect={setSymbol} />
          <div className="flex-1 min-h-0 grid gap-6 lg:grid-cols-[minmax(0,1.75fr)_minmax(340px,1fr)] lg:min-h-[440px]">
            <div className="h-[440px] lg:h-auto"><ChartView symbol={symbol} /></div>
            <div className="h-[560px] lg:h-auto min-h-0"><ChatInterface symbol={symbol} /></div>
          </div>
        </div>
      </div>
      {page === 'reports' && <ReportsPage symbol={symbol} onSelect={setSymbol} reports={reports} setReport={setReport} />}
      {page === 'events' && (
        <Suspense fallback={<p className="p-8 text-text-muted">Loading the map</p>}><EventsPage /></Suspense>
      )}
    </AppShell>
  );
}
