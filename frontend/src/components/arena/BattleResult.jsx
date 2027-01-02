import { useEffect, useState } from 'react';
import confetti from 'canvas-confetti';
import { useQuery } from '@tanstack/react-query';
import { arenaAPI } from '../../services/arena';
import { cn } from '../../utils/cn';
import Mascot from '../terminal/Mascot';
import Avatar from './Avatar';
import BattleChart from './BattleChart';
import Race from './Race';
import Reel, { spinDates, spinNames } from './Reel';
import TradeList from './TradeList';
import { Btn, Choices, Notice, money, signed, tone } from './bits';
import { COLORS, VIEWS, timeLabel } from './chartKit';
import { calm, useCounter } from './motion';
import { shareCard } from './shareCard';

/** "22 to 26 Oct 2026": nothing said twice, so it fits a phone. */
function span({ from, to }) {
  const [a, b] = [from, to].map((t) => timeLabel(t, { hidden: false, daily: true }).split(' '));
  const same = [2, 1, 0].findIndex((i) => a[i] !== b[i]);
  return same < 0 ? b.join(' ') : `${a.slice(0, 3 - same).join(' ')} to ${b.join(' ')}`;
}

/** One sentence on how it ended. */
function ending({ result, rules }, human) {
  const mine = human === 'You';
  const level = Math.max(result.you_pct, result.ai_pct) < rules.min_profit;
  if (result.winner === 'none') return `A win needs ${rules.min_trades} trades held for at least one candle, or the target. Your rating stays the same.`;
  if (result.winner === 'draw') return level ? `Nobody finished at least ${rules.min_profit}% up, so nobody wins.` : 'You both finished level.';
  const won = result.winner === 'you';
  if (result.reason === 'target') return `${won ? human : 'The AI'} reached the ${rules.target}% target first.`;
  if (result.reason === 'max loss') return won ? `The AI lost ${rules.max_loss}% and was knocked out.` : `${human} lost ${rules.max_loss}% and ${mine ? 'were' : 'was'} knocked out.`;
  if (result.reason === 'gave up') return `${human} gave up before the end.`;
  return `${won ? human : 'The AI'} ${won && mine ? 'were' : 'was'} ahead when the candles ran out.`;
}

/** The trades that mattered most, in words. */
function lesson({ you, ai }, human) {
  const best = (side) => side.trades.reduce((top, t) => (t.pnl > (top?.pnl ?? 0) ? t : top), null);
  const worst = (side) => side.trades.reduce((low, t) => (t.pnl < (low?.pnl ?? 0) ? t : low), null);
  const side = (t) => (t.side === 'buy' ? 'buy' : 'sell');
  const mine = human === 'You' ? 'Your' : `${human}’s`;
  if (!you.trades.length) return `${human} didn’t trade. The AI traded ${ai.trades.length} time${ai.trades.length === 1 ? '' : 's'}.`;
  const [up, down, rival] = [best(you), worst(you), best(ai)];
  return [up && `${mine} best trade was a ${side(up)} that made ${money(up.pnl)}.`, down && `${up ? 'The worst' : `${mine} worst`} lost ${money(-down.pnl)}.`, rival && `The AI’s best made ${money(rival.pnl)}.`].filter(Boolean).join(' ');
}

export default function BattleResult({ battle, again, home, save }) {
  const { result, you, ai, mine, player, real, timeframe } = battle;
  const [view, setView] = useState(VIEWS[timeframe][0][1]);
  const [whose, setWhose] = useState('you');
  const [error, setError] = useState('');
  const human = mine ? 'You' : player.name;
  const title = { you: `${human} beat the AI`, ai: mine ? 'The AI beat you' : `The AI beat ${player.name}`, draw: 'A draw', none: 'This one doesn’t count' }[result.winner];
  const share = async () => { setError(''); try { await shareCard(battle); } catch { setError('The picture couldn’t be made. Try again.'); } };
  const rated = battle.ranked && result.winner !== 'none';
  const side = whose === 'you' ? you : ai;
  const cheer = mine && result.winner === 'you' && Date.now() - new Date(result.ended) < 60_000; // only as it happens
  useEffect(() => {
    if (!cheer || calm()) return;
    const burst = { particleCount: 70, spread: 60, startVelocity: 55, colors: ['#5b8cff', '#ffe9a3', '#e0a52c', '#ffffff'] };
    confetti({ ...burst, angle: 60, origin: { x: 0, y: 0.75 } });
    confetti({ ...burst, angle: 120, origin: { x: 1, y: 0.75 } });
  }, [cheer]);

  return (
    <div className="font-sans max-w-[1200px] mx-auto px-4 lg:px-8 pt-10 pb-20">
      <div className="flex items-center gap-5 sm:gap-7">
        {result.winner === 'ai' ? <Mascot act="target" className="h-20 sm:h-28 shrink-0" /> : <Avatar id={player.id} className="w-16 sm:w-24" />}
        <div>
      <h1 className={cn('text-[2.25rem] leading-none sm:text-7xl font-extrabold tracking-[-0.03em]', result.winner === 'you' && 'text-arena-you', result.winner === 'ai' && 'text-arena-ai')}>{title}</h1>
      <p className="mt-3 text-lg text-arena-muted">{ending(battle, human)}</p>
        </div>
      </div>

      <div className="mt-8"><Race battle={battle} names={{ you: human, ai: 'AI' }} /></div>

      <div className="mt-8 flex flex-wrap items-center gap-x-8 gap-y-5">
        {mine ? <Btn look="play" className="w-full sm:w-auto" onClick={again}>Play again</Btn> : <Btn look="play" className="w-full sm:w-auto" onClick={home}>Play your own battle</Btn>}
        {mine && real && result.winner !== 'none' && <Btn className="h-14 max-sm:flex-1" onClick={share}>Share your result</Btn>}
        {rated && <Rating now={result.elo} change={result.elo_change} mine={mine} />}
      </div>
      {error && <div className="mt-4 max-w-md"><Notice>{error}</Notice></div>}
      {mine && save && <p className="mt-6 text-arena-muted">You’re playing as a guest. <button type="button" onClick={save} className="font-semibold text-arena-text underline underline-offset-4 arena-focus rounded-sm">Sign in to keep your rating</button></p>}

      {real ? <Reveal battle={battle} dates={span(real)} />
        : <p className="mt-14 pt-8 border-t text-lg">You gave up, so the market and dates stay secret while others are still playing today’s chart.</p>}

      <section aria-labelledby="trades" className="mt-14">
        <h2 id="trades" className="text-2xl font-bold">How it was traded</h2>
        <p className="mt-1 text-arena-muted max-w-[70ch]">{lesson(battle, human)}</p>
        <div className="mt-5 flex flex-wrap justify-between gap-3">
          <Choices label="Whose trades" value={whose} onChange={setWhose} options={[['you', mine ? 'Your trades' : player.name], ['ai', 'The AI’s trades']]} />
          <Choices label="Candle size" value={view} onChange={setView} options={VIEWS[timeframe].map(([text, size]) => [size, text])} />
        </div>
        <div className="mt-4 grid gap-x-8 gap-y-6 lg:grid-cols-[minmax(0,1fr)_320px]">
          <div className="relative h-[340px] sm:h-[460px] rounded border overflow-hidden"><BattleChart key={whose} bars={battle.bars} precision={battle.precision} timeframe={timeframe} view={view} hidden={!real} focus={battle.context} side={side} color={whose === 'you' ? COLORS.you : COLORS.ai} label={`${whose === 'you' ? human : 'AI'}: trades on the chart`} /></div>
          <div className="lg:max-h-[460px] overflow-y-auto"><TradeList side={side} battle={battle} hidden={!real} empty={whose === 'you' ? 'No trades.' : 'The AI made no trades.'} /></div>
        </div>
      </section>
    </div>
  );
}

function Rating({ now, change, mine }) {
  const shown = useCounter(now, 900);
  return <p className="leading-tight"><span className="block text-arena-muted">{mine ? 'Your rating' : 'Rating'}</span><span className="text-2xl font-bold">{Math.round(shown)}</span> <span className={cn('font-semibold', tone(change))}>{change ? signed(change) : 'no change'}</span></p>;
}

/** The secret, told. */
function Reveal({ battle, dates }) {
  const { data } = useQuery({ queryKey: ['arena', 'markets'], queryFn: arenaAPI.markets, staleTime: Infinity });
  return (
    <section aria-label="What the chart was" className="mt-14 py-8 border-y grid sm:grid-cols-2 gap-x-10 gap-y-6 min-h-[142px]">
      {data && <><Reel big label="You were trading" items={spinNames(data.markets)} ms={1300} delay={900} sound={false}>{battle.name}</Reel><Reel big label="It happened" items={spinDates()} ms={1900} delay={900} sound={false}>{dates}</Reel></>}
    </section>
  );
}
