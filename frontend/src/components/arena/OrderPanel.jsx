import { useEffect, useState } from 'react';
import { Btn, Choices, money, pct, tone } from './bits';
import { cn } from '../../utils/cn';

const RATIOS = [1, 1.5, 2, 3];

/** What the plan would win and lose, or why it can't be placed. */
export function checkPlan(plan, close, rules) {
  const d = plan.side === 'buy' ? 1 : -1;
  const entry = plan.type === 'market' ? close : plan.price;
  const gap = (entry - plan.sl) * d;
  const { tp } = plan; // a price, like the stop: a new candle moves neither
  const rr = ((tp - entry) * d) / Math.abs(entry - plan.sl);
  const below = d > 0 ? 'below' : 'above';
  const above = d > 0 ? 'above' : 'below';
  let problem = '';
  if (!(entry > 0) || !(plan.sl > 0)) problem = 'Enter a price for the entry and the stop.';
  else if (gap <= 0) problem = `Move the stop ${below} the entry.`;
  else if (gap < entry * 0.0005) problem = 'The stop is too close to the entry.';
  else if (!(tp > 0)) problem = 'Enter a price for the target.';
  else if (rr <= 0) problem = `Move the target ${above} the entry.`;
  else if (plan.type === 'limit' && (close - entry) * d <= 0) problem = `A ${plan.side} limit goes ${below} the current price.`;
  else if (plan.type === 'stop' && (close - entry) * d >= 0) problem = `A ${plan.side} stop goes ${above} the current price.`;
  else if (plan.type === 'stop' && (close - plan.sl) * d <= 0) problem = `The stop loss has to be ${below} the current price too.`;
  const loss = (rules.start * plan.risk) / 100;
  const perUnit = Math.abs(entry - plan.sl) + rules.fee * (entry + plan.sl);
  const gain = (loss / perUnit) * (Math.abs(tp - entry) - rules.fee * (entry + tp));
  return { entry, tp, rr, problem, loss, gain };
}

/** What an open trade makes or loses if it closes at `price`, fees included. */
export const resultAt = (p, price, rules) => (p.side === 'buy' ? 1 : -1) * p.qty * (price - p.entry) - rules.fee * p.qty * price - p.fee_in;

/** The same order as another type. The whole box moves with the entry, so stop and target keep their distance. */
function retype(plan, type, entry, close) {
  const d = plan.side === 'buy' ? 1 : -1;
  const away = Math.abs(entry - plan.sl) * 0.3; // limits wait on the better side of the price, stops on the other
  const price = type === 'market' ? close : close + (type === 'limit' ? -d : d) * away;
  return { type, price, sl: plan.sl + price - entry, tp: plan.tp + price - entry };
}

export const planLabel = (plan) => (plan.type === 'market' ? `${plan.side === 'buy' ? 'Buy' : 'Sell'} now` : `Place ${plan.side} ${plan.type}`);

export default function OrderPanel({ battle, close, plan, setPlan, cancelPlan, startPlan, place, act, busy }) {
  const { you, rules, precision } = battle;
  if (you.position) return <OpenTrade {...{ battle, close, act, busy }} />;
  if (you.pending) {
    const o = you.pending;
    return (
      <div className="arena-in space-y-3">
        <p><b className="capitalize">{o.side} {o.type}</b> waiting at <b className="tabular-nums">{o.price.toFixed(precision)}</b>. It fills when the price gets there.</p>
        <p className="text-sm text-arena-muted">Drag the lines on the chart to change it.</p>
        <Btn className="w-full" disabled={busy} onClick={() => act('close', { target: 'order' })}>Cancel order</Btn>
      </div>
    );
  }
  if (!plan) {
    return (
      <div className="space-y-3">
        <Sides close={close} digits={precision} onPick={startPlan} />
        <p className="text-sm text-arena-muted">You set the stop and target next. Nothing is placed yet.</p>
      </div>
    );
  }

  const set = (change) => setPlan((p) => p && { ...p, ...change });
  const { entry, tp, rr, problem, loss, gain } = checkPlan(plan, close, rules);
  const buy = plan.side === 'buy';
  return (
    <form className="arena-in space-y-3" onSubmit={(e) => { e.preventDefault(); if (!problem) place(); }}>
      <Sides close={close} digits={precision} on={plan.side} onPick={(side) => side !== plan.side && startPlan(side)} />
        <Choices label="Order type" value={plan.type} onChange={(type) => type !== plan.type && set(retype(plan, type, entry, close))} options={[['market', 'Market'], ['limit', 'Limit'], ['stop', 'Stop']]} />
      <div className="grid grid-cols-3 gap-2">
        <PriceField label="Entry" value={entry} digits={precision} disabled={plan.type === 'market'} onChange={(price) => set({ price })} />
        <PriceField label="Stop loss" value={plan.sl} digits={precision} onChange={(sl) => set({ sl })} />
        <PriceField label="Take profit" value={tp} digits={precision} onChange={(v) => set({ tp: v })} />
      </div>
        <div>
          <p className="text-sm text-arena-muted mb-1">Reward for each 1 risked</p>
          <Choices label="Risk to reward" value={RATIOS.find((r) => Math.abs(r - rr) < 0.02)} onChange={(r) => set({ tp: entry + (buy ? 1 : -1) * Math.abs(entry - plan.sl) * r })} options={RATIOS.map((r) => [r, `1:${r}`])} />
        </div>
        <div>
          <p className="text-sm text-arena-muted mb-1">Risk on this trade</p>
          <Choices label="Risk" value={plan.risk} onChange={(risk) => set({ risk })} options={[...new Set([0.25, 0.5, 1].map((x) => Math.max(0.25, rules.risk * x)))].map((r) => [r, `${Number(r.toFixed(2))}%`])} />
        </div>
      <p role={problem ? 'alert' : undefined} className={cn('text-[15px]', problem && 'text-arena-you')}>
        {problem || <>Lose <b className="text-arena-down">{money(loss)}</b> or make <b className="text-arena-up">{money(gain)}</b> (1:{Number(rr.toFixed(2))})</>}
      </p>
      <div className="sticky -bottom-3.5 flex gap-2 -mx-3.5 px-3.5 py-3.5 !-mb-3.5 bg-arena">
        <Btn look={buy ? 'buy' : 'down'} type="submit" className="flex-1" disabled={busy || Boolean(problem)}>{planLabel(plan)}</Btn>
        <Btn look="quiet" onClick={cancelPlan}>Cancel</Btn>
      </div>
    </form>
  );
}

/** Sell and buy with the price on them, as on TradingView. */
export function Sides({ close, digits, on, onPick, disabled, className }) {
  return (
    <div role="group" aria-label="Direction" className={cn('grid grid-cols-2 gap-1.5', className)}>
      {[['sell', 'Sell', '#f7525f'], ['buy', 'Buy', '#2962ff']].map(([side, name, color]) => (
        <button
          key={side} type="button" disabled={disabled} aria-pressed={on ? on === side : undefined} onClick={() => onPick(side)} style={{ borderColor: color, background: on === side ? color : undefined, color: on === side ? '#fff' : side === 'buy' ? '#7ea2ff' : color }}
          className="h-12 px-3 rounded border text-left leading-tight transition-[filter,transform] hover:brightness-125 active:scale-[0.98] arena-focus disabled:opacity-40 disabled:pointer-events-none"
        >
          <span className="block text-xs font-semibold">{name}</span><span className="block text-[15px] font-semibold tabular-nums">{close.toFixed(digits)}</span>
        </button>
      ))}
    </div>
  );
}

function OpenTrade({ battle, close, act, busy }) {
  const { you, precision, rules } = battle;
  const p = you.position;
  const d = p.side === 'buy' ? 1 : -1;
  const pnl = resultAt(p, close, rules);
  const ahead = (close - p.entry) * d > 0 && (p.entry - p.sl) * d > 0;
  return (
    <div className="arena-in space-y-3">
      <div className="flex items-baseline justify-between gap-3">
        <p><b className={p.side === 'buy' ? 'text-arena-up' : 'text-arena-down'}>{p.side === 'buy' ? 'Bought' : 'Sold'}</b> at <span className="tabular-nums">{p.entry.toFixed(precision)}</span></p>
        <p className={cn('text-xl font-bold tabular-nums', tone(pnl))}>{money(pnl)} <span className="text-sm font-semibold">{pct((pnl / rules.start) * 100)}</span></p>
      </div>
      <div className="grid grid-cols-2 gap-2">
        <PriceField commit label="Stop loss" value={p.sl} digits={precision} onChange={(sl) => act('modify', { sl })} />
        <PriceField commit label="Take profit" value={p.tp} digits={precision} onChange={(tp) => act('modify', { tp })} />
      </div>
      <div className="flex gap-2">
        <Btn look="primary" className="flex-1" disabled={busy} onClick={() => act('close', { target: 'trade' })}>Close trade</Btn>
        <Btn disabled={busy || !ahead} onClick={() => act('modify', { sl: p.entry })}>Stop to entry</Btn>
      </div>
    </div>
  );
}

/** Follows the chart until you type in it. `commit` waits for Enter or leaving the box. */
function PriceField({ label, value, digits, onChange, disabled, commit }) {
  const [text, setText] = useState(null);
  useEffect(() => { if (commit) setText(null); }, [value, commit]);
  const done = () => {
    const n = Number(text);
    if (commit && text !== null && n > 0 && text !== (Number.isFinite(value) ? value.toFixed(digits) : '')) onChange(n);
    setText(null);
  };
  return (
    <label className="block text-sm text-arena-muted min-w-0">
      {label}
      <input
        type="number" inputMode="decimal" step="any" min="0" disabled={disabled}
        value={text ?? (Number.isFinite(value) ? value.toFixed(digits) : '')}
        onFocus={(e) => setText(e.target.value)}
        onChange={(e) => { setText(e.target.value); if (!commit && Number(e.target.value) > 0) onChange(Number(e.target.value)); }}
        onBlur={done}
        onKeyDown={(e) => { if (commit && e.key === 'Enter') { e.preventDefault(); e.target.blur(); } }}
        className="mt-1 w-full h-10 px-2 rounded border border-arena-line bg-arena text-arena-text text-base lg:text-[15px] tabular-nums arena-focus disabled:opacity-60"
      />
    </label>
  );
}
