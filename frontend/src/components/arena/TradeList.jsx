import { cn } from '../../utils/cn';
import { money, tone } from './bits';
import { timeLabel } from './chartKit';

const WHY = { stop: 'Stop loss', 'take profit': 'Take profit', closed: 'Closed', target: 'Target hit', 'max loss': 'Max loss', 'battle ended': 'Battle ended' };

/** The market opened beyond the stop, so it filled there, at a worse price. */
const gapped = (t) => t.reason === 'stop' && t.r < -1.02;

/** One side's orders, newest first. */
export default function TradeList({ side, battle, hidden, empty }) {
  const at = (i) => timeLabel(battle.bars[Math.min(i, battle.bars.length - 1)][0], { hidden, daily: battle.timeframe === '1d' });
  const price = (v) => v.toFixed(battle.precision);
  const { position: p, pending: o, trades } = side;
  if (!p && !o && !trades.length) return <p className="text-arena-muted text-[15px]">{empty}</p>;
  return (
    <ol className="text-sm divide-y">
      {o && <Row key="pending" buy={o.side === 'buy'} title={`${o.type} order`} detail={`at ${price(o.price)}, waiting`} />}
      {p && <Row key={`t${trades.length}`} buy={p.side === 'buy'} title={`at ${price(p.entry)}`} detail={`Stop ${price(p.sl)}${p.tp ? `, target ${price(p.tp)}` : ''}`} end={<span className="text-arena-you font-semibold">Open</span>} />}
      {trades.map((t, i) => (
        <Row
          key={`t${i}`} buy={t.side === 'buy'} title={`${price(t.entry)} → ${price(t.exit)}`} detail={`${WHY[t.reason] || t.reason}${gapped(t) ? ', price jumped past it' : ''}, ${at(t.closed)}`}
          end={<><b className={tone(t.pnl)}>{t.pnl > 0 ? '+' : ''}{money(t.pnl)}</b><span className="block text-arena-muted">{t.r > 0 ? '+' : t.r < 0 ? '−' : ''}{Math.abs(t.r).toFixed(1)}R</span></>}
        />
      )).reverse()}
    </ol>
  );
}

function Row({ buy, title, detail, end }) {
  return (
    <li className="arena-in flex items-center gap-3 py-2">
      <span className={cn('w-10 shrink-0 font-bold', buy ? 'text-arena-up' : 'text-arena-down')}>{buy ? 'Buy' : 'Sell'}</span>
      <span className="flex-1 min-w-0"><span className="block truncate">{title}</span><span className="block truncate text-arena-muted">{detail}</span></span>
      <span className="text-right shrink-0">{end}</span>
    </li>
  );
}
