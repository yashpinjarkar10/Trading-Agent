import { useEffect, useMemo, useRef } from 'react';
import { ArrowLeft } from 'lucide-react';
import { cn } from '../../utils/cn';
import BattleChart from '../arena/BattleChart';
import { resultAt } from '../arena/OrderPanel';
import TradeList from '../arena/TradeList';
import { money, pct, tone } from '../arena/bits';
import { COLORS } from '../arena/chartKit';
import Cursors from './Cursors';
import Mascot from './Mascot';
import Work, { useWork } from './Work';
import { ACT, CHECKS, VOTE, aiLevels, mindOf } from './bot';

const AVERAGES = [21, 55];

/** Everything the AI is doing, full view. Every number is the server's. */
export default function BotDesk({ battle, view, playing, onClose }) {
  const { ai, rules, bars, precision, timeframe, cursor, context, opponent } = battle;
  const root = useRef(null);
  const hub = useRef(null);
  const spy = useRef(null);
  const back = useRef(null);
  useEffect(() => { back.current.focus({ preventScroll: true }); back.current.blur(); }, []);
  const levels = useMemo(() => aiLevels(ai), [ai]);
  const { log = [], trades } = ai;
  const mind = mindOf(ai, rules);
  const [lines, say] = useWork(mind);
  const ret = (ai.equity / rules.start - 1) * 100;
  const won = trades.filter((t) => t.pnl > 0);
  const [made, lost] = [won, trades.filter((t) => t.pnl <= 0)].map((l) => Math.abs(l.reduce((sum, t) => sum + t.pnl, 0)));
  const worst = useMemo(() => { let top = rules.start; return ai.curve.reduce((w, v) => { top = Math.max(top, v); return Math.max(w, (1 - v / top) * 100); }, 0); }, [ai.curve, rules.start]);
  const candle = (i) => i - context + 1;

  return (
    <section ref={root} aria-label="The AI’s desk" className="arena-in absolute inset-0 z-[35] bg-[#2a2a2a] flex flex-col gap-1 overflow-y-auto lg:overflow-hidden">
      <header className="flex items-center gap-3 px-2 h-11 shrink-0 bg-arena rounded-md">
        <button ref={back} type="button" onClick={onClose} className="flex items-center gap-2 h-8 px-2.5 rounded hover:bg-arena-raised arena-focus"><ArrowLeft className="w-4 h-4" /> Your chart</button>
        <h2 className="font-semibold text-arena-ai">AI desk</h2>
        <p className="hidden sm:block text-arena-muted truncate">{opponent.label}</p>
        <p className="ml-auto pr-2 whitespace-nowrap tabular-nums"><b className={cn('text-base', tone(ret))}>{pct(ret)}</b> <span className="text-arena-muted">{money(ai.equity)}</span></p>
      </header>

      <div className="lg:flex-1 lg:min-h-0 grid gap-1 lg:grid-cols-[280px_minmax(0,1fr)_280px]">
        <div className="min-w-0 lg:min-h-0 flex flex-col gap-1 max-lg:order-2">
          <Panel title="Checks" end={mind && <Total mind={mind} />}>
            <ul>
              {Object.entries(CHECKS).map(([id, [name, color]]) => {
                const c = mind?.checks.find((x) => x.id === id);
                const [text, tint] = VOTE[c?.vote ?? 0];
                return (
                  <li key={id} data-spot={`row-${id}`} className="flex items-center gap-3 px-3.5 h-12 border-t">
                    <span className="w-1 h-7 rounded-full shrink-0" style={{ background: color }} />
                    <span className="flex-1 min-w-0 leading-tight"><span className="block font-semibold">{name}</span><span className="block text-[13px] text-arena-muted truncate" title={c?.says}>{c?.says || 'Waiting for a candle'}</span></span>
                    <b key={c?.vote} className={cn('bot-vote w-9 text-right', tint)}>{text}</b>
                  </li>
                );
              })}
            </ul>
          </Panel>
          <Panel title="Working on"><div className="border-t"><Work mind={mind} lines={lines} candle={cursor} working={ai.status === 'active' && Boolean(mind)} /></div></Panel>
          <Panel title="Decision log" spot="log" className="lg:flex-1 max-lg:max-h-72">
            <ol className="text-[13px] leading-[18px]">
              {[...log].reverse().map((l) => <li key={l.i} className="arena-in flex gap-3 px-3.5 py-1.5 border-t"><span className="w-7 shrink-0 text-arena-muted tabular-nums">{candle(l.i)}</span><span className={cn('flex-1', l.act === 'buy' ? 'text-arena-up' : ['sell', 'close'].includes(l.act) ? 'text-arena-down' : '')}>{l.says}</span></li>)}
              {!log.length && <li className="px-3.5 py-3 border-t text-arena-muted">Move one candle and it starts writing here.</li>}
            </ol>
          </Panel>
        </div>

        <div className="min-w-0 lg:min-h-0 flex flex-col gap-1 max-lg:order-1">
          <div className="relative lg:flex-1 max-lg:h-[300px] lg:min-h-[200px] bg-arena rounded-md overflow-hidden" data-spot="chart">
            <BattleChart spy={spy} bars={bars} side={ai} color={COLORS.ai} precision={precision} timeframe={timeframe} view={view} hidden levels={levels} averages={AVERAGES} label="The AI’s chart" />
            <p className="absolute left-3 top-2 text-[13px] pointer-events-none"><span className="text-arena-ai">EMA 21</span> <span className="ml-2 text-[#b388ff]">EMA 55</span></p>
          </div>
          <div className="shrink-0 grid grid-cols-2 lg:grid-cols-[1fr_200px_1fr] gap-1 lg:h-[190px]">
            <Panel title="Votes each candle" spot="votes" className="max-lg:h-36"><Votes log={log} needed={mind?.needed ?? 3} /></Panel>
            <div className="bg-arena rounded-md flex flex-col items-center justify-center gap-2 px-3 py-2 text-center max-lg:order-first max-lg:col-span-2">
              <span ref={hub}><Mascot act={mind?.act} className="h-[88px] w-[62px]" /></span>
              <p className="text-[13px] leading-[17px] line-clamp-3" aria-live="off"><b className="text-arena-ai">{ACT[mind?.act] || 'Ready'}.</b> {mind?.says.replace(/^Holding\. /, '')}</p>
            </div>
            <Panel title="Account" spot="curve" className="max-lg:h-36"><Curve values={ai.curve} start={rules.start} /></Panel>
          </div>
        </div>

        <div className="min-w-0 lg:min-h-0 flex flex-col gap-1 max-lg:order-3">
          <Panel title={ai.position ? 'Open trade' : 'Order ticket'} spot="ticket"><Ticket rules={rules} ai={ai} precision={precision} close={bars[bars.length - 1][4]} /></Panel>
          <Panel title="Results">
            <dl className="grid grid-cols-2 gap-px bg-arena-line border-t">
              {[['Trades', trades.length], ['Won', trades.length ? `${Math.round((won.length / trades.length) * 100)}%` : '–'], ['Won ÷ lost', lost ? (made / lost).toFixed(2) : '–'], ['Worst drop', `${worst.toFixed(2)}%`]].map(([k, v]) => <div key={k} className="bg-arena px-3.5 py-2"><dt className="text-[13px] text-arena-muted">{k}</dt><dd className="text-base font-semibold tabular-nums">{v}</dd></div>)}
            </dl>
          </Panel>
          <Panel title="Trades" spot="trades" className="lg:flex-1"><div className="px-3.5 border-t pt-1"><TradeList side={{ ...ai, position: null, pending: null }} battle={battle} hidden empty="None closed yet." /></div></Panel>
        </div>
      </div>
      {ai.status === 'active' && mind && <Cursors {...{ root, hub, spy, bars, mind, playing, say }} order={ai.pending || ai.position} candle={cursor} />}
    </section>
  );
}

function Panel({ title, end, spot, className, children }) {
  return (
    <section aria-label={title} data-spot={spot} className={cn('bg-arena rounded-md flex flex-col lg:min-h-0 max-lg:shrink-0 overflow-hidden', className)}>
      <header className="flex items-center justify-between px-3.5 h-9 shrink-0"><h3 className="font-semibold text-[13px]">{title}</h3>{end}</header>
      <div className="flex-1 min-h-0 overflow-y-auto [scrollbar-width:thin]">{children}</div>
    </section>
  );
}

const Total = ({ mind: { score, needed } }) => <p className="text-[13px] text-arena-muted">Total <b className={cn('tabular-nums', score > 0 ? 'text-arena-up' : score < 0 ? 'text-arena-down' : 'text-arena-text')}>{score > 0 ? '+' : score < 0 ? '−' : ''}{Math.abs(score)}</b>, needs {needed}</p>;

/** The vote total of each candle. Past a dashed line, the desk may trade. */
function Votes({ log, needed }) {
  const shown = log.slice(-40);
  const y = (v) => 50 - v * 7.5;
  return (
    <svg viewBox="0 0 160 100" preserveAspectRatio="none" className="w-full h-full px-3.5 pb-2" role="img" aria-label="Vote total on each candle">
      {[needed, -needed].map((v) => <path key={v} d={`M0 ${y(v)}H160`} stroke="#5a5a5a" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />)}
      <path d="M0 50H160" stroke="#333" vectorEffect="non-scaling-stroke" />
      {shown.map((l, i) => l.score !== 0 && <rect key={l.i} x={(40 - shown.length + i) * 4} y={Math.min(y(l.score), 50)} width="3" height={Math.abs(l.score) * 7.5} fill={l.score > 0 ? COLORS.up : COLORS.down} opacity={Math.abs(l.score) >= needed ? 1 : 0.45} />)}
    </svg>
  );
}

function Curve({ values, start }) {
  const low = Math.min(start, ...values);
  const span = Math.max(start, ...values) - low || 1;
  const y = (v) => 94 - ((v - low) / span) * 88;
  return (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="w-full h-full px-3.5 pb-2" role="img" aria-label="The AI’s account so far">
      <path d={`M0 ${y(start)}H100`} stroke="#5a5a5a" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
      <path d={values.map((v, i) => `${i ? 'L' : 'M'}${((i / Math.max(values.length - 1, 1)) * 100).toFixed(2)} ${y(v).toFixed(2)}`).join('')} fill="none" stroke={COLORS.ai} strokeWidth="2" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function Ticket({ ai, precision, close, rules }) {
  const p = ai.position || ai.pending;
  if (!p) return <p className="px-3.5 py-3 border-t text-arena-muted">No order. It fills in when enough checks agree.</p>;
  const entry = p.entry ?? p.price;
  const pnl = ai.position ? resultAt(p, close, rules) : 0;
  const row = (k, v, c) => <div key={k} className="flex justify-between px-3.5 h-8 items-center border-t"><dt className="text-arena-muted">{k}</dt><dd className={cn('tabular-nums font-semibold', c)}>{v}</dd></div>;
  return (
    <dl className="arena-in">
      {row('Side', p.side === 'buy' ? 'Buy' : 'Sell', p.side === 'buy' ? 'text-arena-up' : 'text-arena-down')}
      {row('Entry', entry.toFixed(precision))}{row('Price now', close.toFixed(precision))}{row('Stop', p.sl.toFixed(precision), 'text-arena-down')}{p.tp && row('Target', p.tp.toFixed(precision), 'text-arena-up')}
      {ai.position && row('Open result', `${pnl > 0 ? '+' : ''}${money(pnl)}`, tone(pnl))}
    </dl>
  );
}
