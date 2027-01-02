import { ClipboardList, Minus, Plus, RotateCcw } from 'lucide-react';
import { cn } from '../../utils/cn';
import { money, tone } from '../arena/bits';
import { Sides, resultAt } from '../arena/OrderPanel';
import { SPEEDS } from '../arena/useBattle';
import Icon from './Icon';
import Menu, { Item, on, tile } from './Menu';

/** Buy and sell, the replay controls, the account and the price scale. */
export default function ReplayBar({ battle, close, playing, setPlaying, speed, setSpeed, step, startPlan, over, chart, scale, setScale, openOrder }) {
  const { you, rules, cursor, context, last, precision } = battle;
  const busy = Boolean(you.position || you.pending);
  const done = cursor - context + 1;
  const pnl = you.position ? resultAt(you.position, close, rules) : 0;
  return (
    <footer className="relative shrink-0 bg-arena rounded-t-md pb-[env(safe-area-inset-bottom)]">
      <div aria-hidden="true" className="absolute top-0 inset-x-1 h-0.5 bg-arena-raised rounded overflow-hidden"><div className="h-full origin-left bg-[#2962ff] transition-transform duration-300 ease-out" style={{ transform: `scaleX(${done / rules.bars})` }} /></div>
      <div className="flex flex-wrap lg:flex-nowrap items-center gap-x-3 gap-y-1.5 px-2 pt-2 pb-1.5">
        {busy
          ? <button type="button" onClick={openOrder} className="max-lg:w-full lg:w-[216px] h-10 px-3 rounded border border-arena-line flex items-center justify-between hover:bg-arena-raised arena-focus"><span className="flex items-center gap-2"><ClipboardList className="w-4 h-4" strokeWidth={1.5} />{you.position ? (you.position.side === 'buy' ? 'Long' : 'Short') : 'Order waiting'}</span>{you.position && <b className={cn('tabular-nums', tone(pnl))}>{pnl > 0 ? '+' : ''}{money(pnl)}</b>}</button>
          : <Sides close={close} digits={precision} onPick={(side) => startPlan(side)} disabled={over} className="max-lg:w-full lg:w-[216px] [&>button]:h-10" />}

        <div role="group" aria-label="Replay" className="flex items-center gap-0.5 lg:mx-auto">
          <button type="button" disabled={over} title="Play or pause (P)" aria-label={playing ? 'Pause' : 'Play'} onClick={() => setPlaying(!playing)} className={cn(tile, 'w-11 h-9', playing && on)}><Icon name={playing ? 'replay-pause' : 'replay-play'} /></button>
          <button type="button" disabled={over} title="Next candle (Space)" aria-label="Next candle" onClick={step} className={cn(tile, '!flex items-center gap-1 h-9 pl-1.5 pr-2.5 active:scale-95')}><Icon name="replay-forward" /><span>Next<span className="hidden xl:inline"> candle</span></span><kbd className="hidden lg:inline ml-1 px-1.5 py-0.5 rounded border border-arena-line font-sans text-[11px] text-arena-muted">Space</kbd></button>
          <Menu side="up" label="Speed" className="h-9 px-2.5 tabular-nums" button={`${speed}×`} panel="!min-w-[190px]">{(shut) => SPEEDS.map((s) => <Item key={s} active={speed === s} onClick={() => { setSpeed(s); shut(); }}>{s} {s === 1 ? 'candle' : 'candles'} a second</Item>)}</Menu>
          <p className="pl-2 text-arena-muted tabular-nums whitespace-nowrap"><span className="text-arena-text">{done}</span> / {rules.bars}<span className="sr-only">, {last - cursor} candles left</span></p>
        </div>

        <p className="hidden xl:block text-arena-muted whitespace-nowrap">Balance <b className="text-arena-text tabular-nums font-semibold">{money(you.balance)}</b></p>
        <div role="group" aria-label="Chart scale" className="ml-auto lg:ml-0 flex items-center">
          <button type="button" title="Zoom out" aria-label="Zoom out" onClick={() => chart.current.zoom(0.8)} className={cn(tile, 'hidden sm:grid w-8 h-8')}><Minus className="w-4 h-4" /></button>
          <button type="button" title="Zoom in" aria-label="Zoom in" onClick={() => chart.current.zoom(1.25)} className={cn(tile, 'hidden sm:grid w-8 h-8')}><Plus className="w-4 h-4" /></button>
          <button type="button" title="Reset the chart" aria-label="Reset the chart" onClick={() => { setScale({ ...scale, auto: true }); chart.current.reset(); }} className={cn(tile, 'w-8 h-8')}><RotateCcw className="w-4 h-4" /></button>
          {[['percent', '%'], ['log', 'log']].map(([mode, name]) => <button key={mode} type="button" aria-pressed={scale.mode === mode} onClick={() => setScale({ ...scale, mode: scale.mode === mode ? 'normal' : mode })} className={cn(tile, 'h-8 px-2 text-[13px]', scale.mode === mode && on)}>{name}</button>)}
          <button type="button" aria-pressed={scale.auto} onClick={() => setScale({ ...scale, auto: !scale.auto })} className={cn(tile, 'hidden sm:grid h-8 px-2 text-[13px]', scale.auto && on)}>auto</button>
        </div>
      </div>
    </footer>
  );
}
