import { CircleAlert, CircleCheck, CircleDashed, Clock, LoaderCircle } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { analysisAPI } from '../services/api';
import KeyPoints from '../components/KeyPoints';
import Markdown from '../components/Markdown';
import QuoteHeader from '../components/QuoteHeader';
import Button from '../components/ui/Button';
import { readReport, verdict } from '../utils/report';
import { shortSymbol } from '../utils/symbol';
import { cn } from '../utils/cn';

const ANALYSTS = [
  { id: 'market', label: 'Technical', asks: 'Is the trend up or down?', reads: 'Reads past prices for trend, momentum and how much it usually moves.' },
  { id: 'fundamentals', label: 'Financials', asks: 'Is the business healthy?', reads: 'Reads the accounts: sales, profit, debt and cash.' },
  { id: 'news', label: 'News', asks: 'What happened lately?', reads: 'Reads this week’s headlines and the wider economy, and says what matters.' },
  { id: 'sentiment', label: 'Sentiment', asks: 'How do investors feel?', reads: 'Reads what investors are posting, and how sure they sound.' },
];

const NONE = {};
const WORKING = ['queued', 'writing'];
// Outside the page, so the order holds when you leave it and come back.
let line = Promise.resolve();

/** `reports` lives in App, so finished reports survive switching pages. */
export default function ReportsPage({ symbol, onSelect, reports, setReport }) {
  const [active, setActive] = useState('market');
  const mine = reports[symbol] || NONE;

  const write = (id, fresh = false) => {
    const ticker = symbol;
    const before = mine[id];
    setReport(ticker, id, { status: 'queued' });
    // One at a time: the free Gemini plan limits requests per minute.
    line = line.then(async () => {
      setReport(ticker, id, { status: 'writing' });
      try {
        const r = await analysisAPI[id](ticker, fresh);
        setReport(ticker, id, { status: 'done', text: r.result, at: r.timestamp });
      } catch (err) {
        const error = err.response ? err.response.data?.detail || 'The analyst couldn’t finish. Try again in a minute.' : 'The server isn’t answering. Try again in a minute.';
        // A failed rewrite must not cost the report that was already there.
        setReport(ticker, id, before?.status === 'done' ? { ...before, error } : { status: 'failed', error });
      }
    });
  };

  const analyst = ANALYSTS.find((a) => a.id === active);
  const report = mine[active];

  const download = () => {
    const url = URL.createObjectURL(new Blob([report.text], { type: 'text/markdown' }));
    const a = Object.assign(document.createElement('a'), { href: url, download: `${shortSymbol(symbol)}-${active}.md` });
    a.click();
    URL.revokeObjectURL(url);
  };

  const read = useMemo(() => Object.fromEntries(ANALYSTS.filter((a) => mine[a.id]?.status === 'done').map((a) => [a.id, readReport(mine[a.id].text)])), [mine]);
  const written = Object.keys(read).length;
  const summary = verdict(Object.values(read).map((r) => r.call));
  const body = useRef(null);
  const jump = (i) => body.current?.querySelectorAll('h3')[i]?.scrollIntoView({ behavior: 'smooth', block: 'start' });

  return (
    <div className="max-w-[1200px] mx-auto px-4 lg:px-8 py-6 lg:py-8">
      <QuoteHeader brief symbol={symbol} onSelect={onSelect} />

      <section aria-labelledby="verdict" className="mt-8 lg:mt-10">
        <h2 id="verdict" className="max-w-[46rem] text-[1.75rem] sm:text-[2.5rem] leading-[1.1] font-extrabold tracking-[-0.02em] text-balance">
          {summary || `What do four analysts think of ${shortSymbol(symbol)}?`}
        </h2>
        <p className="mt-2 max-w-[46rem] text-text-secondary">
          {written ? 'Written by AI from live data. It can be wrong, and it isn’t financial advice.' : 'Each one reads something different and says buy, hold or sell. Written by AI, and not financial advice.'}
        </p>

        <div role="group" aria-label="Analysts" className="mt-7 grid grid-cols-2 lg:grid-cols-4 gap-px bg-border border">
          {ANALYSTS.map((a) => <AnalystTab key={a.id} analyst={a} status={mine[a.id]?.status} call={read[a.id]?.call} selected={active === a.id} onSelect={() => setActive(a.id)} />)}
        </div>
      </section>

      {report?.status === 'done' ? (
        <div className="mt-10 lg:grid lg:grid-cols-[minmax(0,1fr)_220px] lg:gap-x-14 items-start">
          <article ref={body} aria-label={`${analyst.label} report`} className="min-w-0">
            {read[active].key && (
              <section aria-labelledby="key" className="mb-10">
                <h2 id="key" className="text-xl font-bold mb-3">Key points</h2>
                <KeyPoints text={read[active].key} />
              </section>
            )}
            <Markdown text={read[active].body} className="report-body max-w-[44rem] text-[17px] leading-[1.65] text-text-secondary" />
          </article>
          <aside className="max-lg:mt-10 max-lg:pt-6 max-lg:border-t lg:sticky lg:top-8 text-sm">
            {read[active].headings.length > 1 && (
              <nav aria-label="In this report" className="max-lg:hidden mb-7">
                <h2 className="font-semibold mb-1.5">In this report</h2>
                <ul>{read[active].headings.map((h, i) => <li key={i}><button type="button" onClick={() => jump(i)} className="w-full py-1.5 text-left leading-snug text-text-muted hover:text-text-primary focus-ring rounded">{h}</button></li>)}</ul>
              </nav>
            )}
            <p className="text-text-muted">Written {new Date(report.at).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}</p>
            {!read[active].call && <p className="mt-2 text-text-secondary">This report has no buy, hold or sell. Write it again to get one.</p>}
            {report.error && <p role="alert" className="mt-3 border-l-4 border-accent-gold pl-3">{report.error} This is still your earlier report.</p>}
            <div className="mt-3 flex flex-wrap gap-2">
              <Button variant="secondary" size="sm" onClick={() => write(active, true)}>Write again</Button>
              <Button variant="secondary" size="sm" onClick={download}>Download</Button>
            </div>
          </aside>
        </div>
      ) : WORKING.includes(report?.status) ? (
        <ReportSkeleton title={analyst.label} note={report.status === 'writing' ? `Reading the data on ${shortSymbol(symbol)} and writing. This usually takes under a minute.` : 'Next in line. It starts when the report before it is finished.'} />
      ) : (
        <div className="mt-10 max-w-[44rem]">
          <h2 className="text-xl font-bold">{analyst.label}</h2>
          {report?.status === 'failed' && <p role="alert" className="mt-3 border-l-4 border-accent-gold pl-3">{report.error}</p>}
          <p className="mt-2 text-text-secondary">{analyst.reads}</p>
          <Button className="mt-5 h-11 px-5 !text-base" onClick={() => write(active)}>{report ? 'Try again' : 'Write this report'}</Button>
        </div>
      )}
    </div>
  );
}

const STATES = {
  done: { icon: CircleCheck, word: 'Ready', color: 'text-accent-green' },
  writing: { icon: LoaderCircle, word: 'Writing', color: 'text-text-secondary', spin: true },
  queued: { icon: Clock, word: 'Waiting', color: 'text-text-secondary' },
  failed: { icon: CircleAlert, word: 'Didn’t finish', color: 'text-accent-gold' },
};
const EMPTY = { icon: CircleDashed, word: 'Not written', color: 'text-text-muted' };

/** One analyst: green once its report is ready, with its call; otherwise how far it is. */
function AnalystTab({ analyst, status, call, selected, onSelect }) {
  const state = STATES[status] || EMPTY;
  const ready = status === 'done';
  return (
    <button
      type="button"
      onClick={onSelect}
      aria-pressed={selected}
      className="relative flex flex-col text-left p-4 bg-bg hover:bg-bg-subtle aria-pressed:bg-bg-elevated transition-colors focus:outline-none focus-visible:z-10 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent"
    >
      {ready && <span aria-hidden="true" className="absolute inset-0 bg-accent-green/10 pointer-events-none" />}
      {selected && <span aria-hidden="true" className="absolute inset-x-0 top-0 h-[3px] bg-accent" />}
      <span className="relative font-semibold">{analyst.label}</span>
      <span className={cn('relative mt-1 flex items-center gap-1.5 text-sm font-medium', state.color)}>
        <state.icon size={16} aria-hidden="true" className={cn('shrink-0', state.spin && 'animate-spin')} />{state.word}
      </span>
      <span className="relative mt-3 flex items-center min-h-8 w-full">
        {ready ? <span className={call ? 'text-2xl leading-8 font-extrabold tracking-[-0.01em]' : 'text-text-secondary'}>{call ? { buy: 'Buy', hold: 'Hold', sell: 'Sell' }[call] : 'No call'}</span>
          : status === 'writing' ? <span aria-hidden="true" className="skeleton h-6 w-20 rounded" />
            : <span className="text-sm text-text-muted">{analyst.asks}</span>}
      </span>
    </button>
  );
}

/** The shape of the report to come: key points, then text. */
function ReportSkeleton({ title, note }) {
  return (
    <div className="mt-10 max-w-[860px]">
      <h2 className="text-xl font-bold">{title}</h2>
      <p role="status" className="mt-2 text-text-secondary">{note}</p>
      <div aria-hidden="true">
        <div className="mt-6 border bg-bg-subtle divide-y">
          {['w-3/4', 'w-full', 'w-2/3', 'w-5/6'].map((width) => (
            <div key={width} className="px-4 sm:px-5 py-5 grid items-center gap-x-6 gap-y-3 grid-cols-[minmax(0,1fr)_5rem] sm:grid-cols-[11rem_8.5rem_minmax(0,1fr)]">
              <div className="space-y-2"><div className="skeleton h-4 w-4/5 rounded" /><div className="skeleton h-3 w-1/2 rounded" /></div>
              <div className="skeleton h-6 w-20 rounded" />
              <div className={cn('skeleton h-4 rounded max-sm:col-span-2', width)} />
            </div>
          ))}
        </div>
        {[0, 1].map((part) => (
          <div key={part} className="mt-9 max-w-[44rem] space-y-3">
            <div className="skeleton h-6 w-2/5 rounded" />
            {['w-full', 'w-11/12', 'w-full', 'w-3/5'].map((width, i) => <div key={i} className={cn('skeleton h-4 rounded', width)} />)}
          </div>
        ))}
      </div>
    </div>
  );
}
