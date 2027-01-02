import { useEffect, useState } from 'react';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { Search } from 'lucide-react';
import { quoteAPI } from '../../services/api';
import { arenaAPI } from '../../services/arena';
import { shortSymbol } from '../../utils/symbol';
import { cn } from '../../utils/cn';
import { Btn, Choices, Notice, SIZES } from './bits';
import { useSetting } from './settings';

export const FIRST = { mystery: true, group: null, market: { symbol: 'AAPL', name: 'Apple' }, timeframe: '1h', preset: 'standard', custom: { bars: 100, target: 8, max_loss: 5, risk: 2 } };
const REACH = { '5m': 'Last 2 months', '15m': 'Last 2 months', '1h': 'Last 2 years', '1d': 'Last 15 years' };

export default function NewBattle({ start, busy, error }) {
  const [setup, setSetup] = useSetting('setup', FIRST);
  const [text, setText] = useState('');
  const [query, setQuery] = useState('');
  const set = (change) => setSetup({ ...setup, ...change });
  const { data, error: failed, refetch } = useQuery({ queryKey: ['arena', 'markets'], queryFn: arenaAPI.markets, staleTime: Infinity });
  useEffect(() => { const t = setTimeout(() => setQuery(text.trim()), 200); return () => clearTimeout(t); }, [text]);
  const found = useQuery({ queryKey: ['search', query.toLowerCase()], queryFn: ({ signal }) => quoteAPI.search(query, signal), enabled: query.length > 0, placeholderData: keepPreviousData, staleTime: 3_600_000, retry: false });

  const { mystery, group: pool, market, timeframe, preset, custom } = setup;
  const groups = data?.groups || [];
  const go = () => start({ ...(mystery ? { group: pool } : { symbol: market.symbol }), timeframe, preset, ...(preset === 'custom' && { custom }) });

  return (
    <div className="font-sans max-w-3xl mx-auto px-4 lg:px-8 py-8 space-y-9">
      <h1 className="text-4xl font-extrabold tracking-tight">Choose your battle</h1>

      <section aria-labelledby="pick-market">
        <h2 id="pick-market" className="text-lg font-bold">Market</h2>
        <Choices label="How the market is chosen" value={mystery} onChange={(v) => set({ mystery: v })} options={[[true, 'Mystery market'], [false, 'Pick it myself']]} className="mt-3" />
        {mystery ? (
          <div className="arena-in">
            <p className="mt-3 text-arena-muted">We draw a market and hide its name and dates until the end. This counts for your rating.</p>
            <div role="group" aria-label="Draw from" className="mt-4 flex flex-wrap gap-2">
              {[null, ...groups].map((g) => <button key={g || 'any'} type="button" aria-pressed={pool === g} onClick={() => set({ group: g })} className={cn('h-11 px-4 rounded border transition-colors arena-focus', pool === g ? 'border-arena-you text-arena-you font-semibold' : 'hover:bg-arena-raised')}>{g || 'Any market'}</button>)}
            </div>
          </div>
        ) : <div className="arena-in">
        <p className="mt-3 text-arena-muted">Practice only. You know the market, so it doesn’t change your rating. Dates stay hidden.</p>
        <p className="mt-3">{market.name} <span>({shortSymbol(market.symbol)})</span> is picked.</p>
        <label className="relative block mt-3">
          <span className="sr-only">Search any company or symbol</span>
          <Search aria-hidden="true" className="absolute left-3 top-3 w-5 h-5 text-arena-muted" />
          <input value={text} onChange={(e) => setText(e.target.value)} type="search" placeholder="Search any company or symbol" autoComplete="off" className="w-full h-11 pl-10 pr-3 rounded border border-arena-line bg-arena-panel placeholder:text-arena-muted arena-focus" />
        </label>
        {text.trim() ? (
          <ul className="mt-2 border rounded divide-y max-h-80 overflow-y-auto">
            {(found.data || []).map((m) => (
              <li key={m.symbol}><button type="button" onClick={() => { set({ market: { symbol: m.symbol, name: m.name } }); setText(''); }} className="w-full flex gap-3 px-3 py-2.5 text-left hover:bg-arena-raised arena-focus -outline-offset-2"><b className="w-28 shrink-0 truncate">{shortSymbol(m.symbol)}</b><span className="flex-1 truncate">{m.name}</span><span className="text-sm text-arena-muted">{m.exchange}</span></button></li>
            ))}
            {!found.data?.length && <li role="status" className="px-3 py-3 text-arena-muted">{found.isFetching || query !== text.trim() ? 'Searching' : found.error ? 'Search isn’t answering. Try again in a moment.' : `Nothing matches “${query}”.`}</li>}
          </ul>
        ) : (
          <div className="mt-4 space-y-3 min-h-[13rem]">
            {groups.map((group) => (
              <div key={group} className="sm:flex sm:items-baseline gap-4">
                <h3 className="w-32 shrink-0 text-sm text-arena-muted mb-1">{group}</h3>
                <div className="flex flex-wrap gap-2">
                  {data.markets.filter((m) => m.group === group).map((m) => (
                    <button key={m.symbol} type="button" aria-pressed={market.symbol === m.symbol} onClick={() => set({ market: { symbol: m.symbol, name: m.name } })} className={cn('h-9 px-3 rounded border text-sm transition-colors arena-focus', market.symbol === m.symbol ? 'border-arena-you text-arena-you font-semibold' : 'hover:bg-arena-raised')}>{m.name}</button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
        </div>}
      </section>

      <section aria-labelledby="pick-size">
        <h2 id="pick-size" className="text-lg font-bold">Candle size</h2>
        <p className="text-arena-muted mb-3">{SIZES[timeframe]} a candle, from a random part of the {REACH[timeframe].toLowerCase()}.</p>
        <Choices label="Candle size" value={timeframe} onChange={(v) => set({ timeframe: v })} options={Object.keys(SIZES).map((s) => [s, s])} />
      </section>

      <section aria-labelledby="pick-rules">
        <h2 id="pick-rules" className="text-lg font-bold mb-3">Rules</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left">
            <thead className="text-sm text-arena-muted"><tr><th className="font-normal py-1">Battle</th><th className="font-normal">Candles</th><th className="font-normal">Target</th><th className="font-normal">Max loss</th><th className="font-normal hidden sm:table-cell">Risk a trade</th></tr></thead>
            <tbody>
              {data && Object.entries({ ...data.presets, custom: { name: 'Custom', ...custom } }).map(([id, p]) => (
                <tr key={id} onClick={() => set({ preset: id })} className={cn('border-t cursor-pointer transition-colors', preset === id ? 'bg-arena-raised' : 'hover:bg-arena-panel')}>
                  <td className="py-3 pl-2"><label className="flex items-center gap-2.5 font-semibold cursor-pointer"><input type="radio" name="preset" checked={preset === id} onChange={() => set({ preset: id })} className="w-4 h-4 accent-arena-you" />{p.name}</label></td>
                  <td>{p.bars}</td><td>{p.target}%</td><td>{p.max_loss}%</td><td className="hidden sm:table-cell">{p.risk}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {preset === 'custom' && (
          <div className="arena-in mt-4 grid sm:grid-cols-2 gap-x-8 gap-y-4">
            <p className="sm:col-span-2 text-arena-muted">Custom battles are practice. They don’t change your rating.</p>
            {[['bars', 'Candles', 30, 300, 10, ''], ['target', 'Target', 1, 50, 1, '%'], ['max_loss', 'Max loss', 1, 20, 1, '%'], ['risk', 'Risk a trade', 0.25, 5, 0.25, '%']].map(([key, label, min, max, step, unit]) => (
              <label key={key} className="block"><span className="flex justify-between"><span>{label}</span><b>{custom[key]}{unit}</b></span>
                <input type="range" {...{ min, max, step }} value={custom[key]} onChange={(e) => set({ custom: { ...custom, [key]: Number(e.target.value) } })} className="w-full h-8 accent-arena-you" /></label>
            ))}
          </div>
        )}
      </section>

      <div className="sticky bottom-0 -mx-4 px-4 py-3 bg-arena border-t space-y-3">
        <Notice>{error}</Notice>
        {failed && !data && <Notice retry={refetch}>The market list didn’t load.</Notice>}
        <div className="flex gap-2">
          <Btn look="primary" className="flex-1 sm:flex-none sm:px-8" disabled={busy || !data} onClick={() => go()}>{busy ? 'Finding a chart' : mystery && preset !== 'custom' ? 'Play' : 'Start practice'}</Btn>
        </div>
      </div>
    </div>
  );
}
