import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Lock } from 'lucide-react';
import { arenaAPI } from '../../services/arena';
import { cn } from '../../utils/cn';
import Mascot from '../terminal/Mascot';
import Avatar from './Avatar';
import { Btn } from './bits';
import { calm, cue } from './motion';
import Reel, { spinDates, spinNames } from './Reel';

/** Names, the market and dates being drawn in secret, rules, then 3-2-1. */
export default function VersusIntro({ battle, onDone }) {
  const [count, setCount] = useState(null);
  const button = useRef(null);
  const [drawn, setDrawn] = useState(false);
  const { rules } = battle;
  const { data } = useQuery({ queryKey: ['arena', 'markets'], queryFn: arenaAPI.markets, staleTime: Infinity });
  const secret = <span className="flex items-center gap-2"><Lock className="w-5 h-5 text-arena-you" aria-hidden="true" /> Hidden</span>;
  useEffect(() => { if (drawn) button.current?.focus(); }, [drawn]);
  useEffect(() => {
    if (count === null) return;
    if (count === 0) { cue('go'); return onDone(); }
    cue('tick');
    const timer = setTimeout(() => setCount(count - 1), 700);
    return () => clearTimeout(timer);
    // onDone changes every render; the countdown must not restart
  }, [count]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div role="dialog" aria-modal="true" aria-label="Battle starting" className="fixed inset-0 z-50 grid place-items-center overflow-y-auto bg-arena/95 p-5 text-center">
      {count ? <p key={count} aria-live="assertive" className="arena-count text-[9rem] leading-none font-extrabold text-arena-you">{count}</p> : (
        <div className="w-full max-w-xl">
          <div className="grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-start gap-4">
            <p className="arena-left text-2xl sm:text-4xl font-extrabold text-arena-you"><Avatar id={battle.player.id} className="w-20 sm:w-32" /><span className={cn('mt-3 line-clamp-2 [overflow-wrap:anywhere]', battle.player.name.length > 8 && 'text-lg leading-6 sm:text-2xl')}>{battle.player.name}</span><span className="block text-sm font-medium text-arena-muted">Rating {battle.player.elo}</span></p>
            <p className="arena-in mt-7 sm:mt-12 text-lg text-arena-muted [animation-delay:250ms]">vs</p>
            <p className="arena-right text-2xl sm:text-4xl font-extrabold text-arena-ai"><Mascot className="mx-auto h-20 sm:h-32" /><span className="block mt-3">AI</span><span className="block text-sm font-medium text-arena-muted">Rating {battle.opponent.elo}</span></p>
          </div>
          <div className="mt-5 sm:mt-8 grid sm:grid-cols-2 gap-3 text-left">
            {battle.name ? <div className="rounded border bg-arena-panel px-4 py-3"><p className="text-sm text-arena-muted">Market</p><p className="text-xl font-bold leading-8 truncate">{battle.name}</p></div>
              : data && <Reel label="Market" items={spinNames(data.markets)} ms={1400}>{secret}</Reel>}
            <Reel label="Dates" items={spinDates()} ms={2100} onStop={() => setDrawn(true)}>{secret}</Reel>
          </div>
          <p className="arena-in mt-4 [animation-delay:350ms]">{rules.bars} candles of real history. {battle.name ? 'The dates are' : 'The market and dates are'} revealed at the end.</p>
          <ul className="arena-in mx-auto mt-4 max-w-md text-left text-arena-muted space-y-1.5 list-disc pl-5 [animation-delay:420ms]">
            <li>First to make <b className="text-arena-up">{rules.target}%</b> wins. We close your trade the moment you get there.</li>
            <li>If nobody does, the one ahead at the end wins, if at least {rules.min_profit}% up.</li>
            <li>Lose <b className="text-arena-down">{rules.max_loss}%</b> and you’re knocked out.</li>
            <li>One trade at a time, each risking up to {rules.risk}%.</li>
            <li>A win needs {rules.min_trades} trades held for at least one candle, or the target.</li>
          </ul>
          <button ref={button} type="button" disabled={!drawn} onClick={() => setCount(calm() ? 0 : 3)} className="arena-in mt-6 sm:mt-8 h-12 px-10 rounded bg-[#2962ff] text-white font-bold text-lg arena-focus hover:bg-[#1e53e5] transition-colors disabled:opacity-50 [animation-delay:500ms]">{drawn ? 'Start the battle' : 'Drawing a chart'}</button>
          <p className="mt-3 text-sm text-arena-muted">Pretend money. {battle.opponent.label}.</p>
        </div>
      )}
      {count ? <Btn look="quiet" className="absolute bottom-8" onClick={onDone}>Skip</Btn> : null}
    </div>
  );
}
