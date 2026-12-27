import { useState } from 'react';
import { analysisAPI } from '../services/api';
import Markdown from '../components/Markdown';
import QuoteHeader from '../components/QuoteHeader';
import Button from '../components/ui/Button';
import { shortSymbol } from '../utils/symbol';
import { cn } from '../utils/cn';

const ANALYSTS = [
  { id: 'market', label: 'Market', desc: 'Price trend, momentum and volume' },
  { id: 'fundamentals', label: 'Fundamentals', desc: 'Earnings, debt and cash flow' },
  { id: 'news', label: 'News', desc: 'What happened lately and why it matters' },
  { id: 'sentiment', label: 'Sentiment', desc: 'How investors feel about it' },
];

/** `reports` lives in App, so finished reports survive switching pages. */
export default function ReportsPage({ symbol, onSelect, reports, setReport }) {
  const [active, setActive] = useState('market');
  const mine = reports[symbol] || {};
  const busy = Object.values(reports).some((group) => Object.values(group).some((r) => ['queued', 'writing'].includes(r.status)));

  const run = async (ids, fresh = false) => {
    const ticker = symbol;
    ids.forEach((id) => setReport(ticker, id, { status: 'queued' }));
    // One at a time: the free Gemini plan limits requests per minute.
    for (const id of ids) {
      setReport(ticker, id, { status: 'writing' });
      try {
        const r = await analysisAPI[id](ticker, fresh);
        setReport(ticker, id, { status: 'done', text: r.result, at: r.timestamp });
      } catch (err) {
        setReport(ticker, id, {
          status: 'failed',
          error: err.response ? err.response.data?.detail || 'The analyst couldn’t finish. Try again in a minute.' : 'The backend isn’t answering.',
        });
      }
    }
  };

  const analyst = ANALYSTS.find((a) => a.id === active);
  const report = mine[active];
  const missing = ANALYSTS.filter((a) => mine[a.id]?.status !== 'done').map((a) => a.id);

  const download = () => {
    const url = URL.createObjectURL(new Blob([report.text], { type: 'text/markdown' }));
    const a = Object.assign(document.createElement('a'), { href: url, download: `${shortSymbol(symbol)}-${active}.md` });
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="px-4 lg:px-8 py-6 lg:py-8">
      <QuoteHeader symbol={symbol} onSelect={onSelect} />

      <div className="mt-8 grid gap-8 lg:gap-14 lg:grid-cols-[300px_minmax(0,1fr)] items-start">
        <div className="lg:sticky lg:top-6">
          <ul className="border-t">
            {ANALYSTS.map((a) => (
              <li key={a.id} className="border-b">
                <button
                  onClick={() => setActive(a.id)}
                  aria-pressed={active === a.id}
                  className={cn('w-full text-left px-3 py-3 focus-ring transition-colors', active === a.id ? 'bg-accent-soft' : 'hover:bg-bg-subtle')}
                >
                  <span className="flex justify-between gap-3">
                    <span className={cn('font-semibold', active === a.id && 'text-accent')}>{a.label}</span>
                    <Status status={mine[a.id]?.status} />
                  </span>
                  <span className="block text-sm text-text-muted">{a.desc}</span>
                </button>
              </li>
            ))}
          </ul>
          <Button className="mt-4 w-full" disabled={busy || missing.length === 0} onClick={() => run(missing)}>
            {busy ? 'Writing reports' : missing.length === 4 ? 'Write all four reports' : missing.length ? 'Write the remaining reports' : 'All four are written'}
          </Button>
        </div>

        <article className="min-w-0 max-w-[46rem]">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <h2 className="text-2xl font-bold">{analyst.label} report</h2>
            {report?.status === 'done' && (
              <div className="flex gap-2">
                <Button variant="secondary" size="sm" onClick={download}>Download</Button>
                <Button variant="secondary" size="sm" disabled={busy} onClick={() => run([active], true)}>Write again</Button>
              </div>
            )}
          </div>

          {report?.status === 'done' ? (
            <>
              <p className="text-sm text-text-muted mb-5">
                Written {new Date(report.at).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })} by AI. It can be wrong, and it isn’t financial advice.
              </p>
              <Markdown text={report.text} className="font-serif text-[18px] leading-[1.65] text-text-secondary" />
            </>
          ) : report?.status === 'writing' || report?.status === 'queued' ? (
            <p className="text-text-secondary animate-pulse">
              {report.status === 'writing' ? `Reading the data on ${shortSymbol(symbol)} and writing. This usually takes under a minute.` : 'Waiting for the report before it to finish.'}
            </p>
          ) : (
            <div>
              {report?.status === 'failed' && <p role="alert" className="border-l-4 border-accent-gold pl-3 mb-4">{report.error}</p>}
              <p className="text-text-secondary mb-4">{analyst.desc} for {shortSymbol(symbol)}, written up from live data.</p>
              <Button disabled={busy} onClick={() => run([active])}>{report ? 'Try again' : 'Write this report'}</Button>
            </div>
          )}
        </article>
      </div>
    </div>
  );
}

function Status({ status }) {
  const label = { queued: 'Waiting', writing: 'Writing', done: 'Ready', failed: 'Failed' }[status];
  if (!label) return null;
  return <span className={cn('text-sm', status === 'done' ? 'text-accent font-medium' : 'text-text-muted', status === 'writing' && 'animate-pulse')}>{label}</span>;
}
