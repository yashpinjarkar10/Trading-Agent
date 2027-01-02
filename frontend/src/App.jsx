import { Suspense, lazy, useCallback, useEffect, useState } from 'react';
import AppShell from './components/layout/AppShell';
import ChartView from './components/ChartView';
import ChatInterface from './components/ChatInterface';
import QuoteHeader from './components/QuoteHeader';
import Button from './components/ui/Button';
import ReportsPage from './pages/ReportsPage';
import { OPEN_TICKER_EVENT } from './services/events';
import { load, save } from './utils/storage';
import { shortSymbol } from './utils/symbol';
import './styles/index.css';

const SYMBOL_KEY = 'trading_agent_symbol';
const REPORTS_KEY = 'trading_agent_reports';

// The map is heavy, so it only loads when opened.
const EventsPage = lazy(() => import('./pages/EventsPage'));
const ArenaPage = lazy(() => import('./pages/ArenaPage'));

// The ids are older than the tabs' names (stock is Markets, reports is Research): old links still work.
// The page lives in the address (#challenge/leaderboard), so links and Back work.
const PAGES = ['stock', 'reports', 'events', 'challenge'];
const readHash = () => {
  const [page, ...rest] = window.location.hash.slice(1).split('/');
  return !page ? ['stock', ''] : PAGES.includes(page) ? [page, rest.join('/')] : ['missing', ''];
};
const BATTLE = { '': 'Battle: trade against the AI', leaderboard: 'Battle leaderboard', me: 'My battles', new: 'New battle' };
const titleOf = (page, sub, symbol) => ({
  stock: `${shortSymbol(symbol)} price and chart`,
  reports: `${shortSymbol(symbol)} research`,
  events: 'World events',
  challenge: BATTLE[sub] || 'Battle',
}[page] || 'Page not found');
const go = (path) => { window.location.hash = path; };

export default function App() {
  const [[page, sub], setRoute] = useState(readHash);
  const [symbol, setSymbol] = useState(() => load(SYMBOL_KEY, 'AAPL'));
  const [reports, setReports] = useState(() => load(REPORTS_KEY, {}));

  const setReport = useCallback((ticker, id, value) => {
    setReports((all) => ({ ...all, [ticker]: { ...all[ticker], [id]: value } }));
  }, []);

  useEffect(() => {
    const onHash = () => setRoute(readHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  useEffect(() => { document.title = `${titleOf(page, sub, symbol)} | Trading Agent`; }, [page, sub, symbol]);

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
      go('stock');
    };
    window.addEventListener(OPEN_TICKER_EVENT, handler);
    return () => window.removeEventListener(OPEN_TICKER_EVENT, handler);
  }, []);

  return (
    <AppShell current={page} onChange={go}>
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
      {page === 'challenge' && (
        <Suspense fallback={<p className="p-8 text-text-muted">Loading</p>}><ArenaPage path={sub} go={(to) => go(to ? `challenge/${to}` : 'challenge')} /></Suspense>
      )}
      {page === 'missing' && (
        <div className="px-4 lg:px-8 py-16">
          <h1 className="text-3xl font-bold">Page not found</h1>
          <p className="mt-2 text-text-secondary">Nothing lives at this address. The link may be mistyped.</p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Button onClick={() => go('stock')}>Look up a stock</Button>
            <Button variant="secondary" onClick={() => go('challenge')}>Battle the AI</Button>
          </div>
        </div>
      )}
    </AppShell>
  );
}
