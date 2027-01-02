import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { arenaAPI } from '../../services/arena';
import { cn } from '../../utils/cn';
import Mascot from '../terminal/Mascot';
import { AccountLine } from './Account';
import Avatar, { METALS } from './Avatar';
import { BattleTable } from './Lobby';
import ShineBorder from './ShineBorder';
import { Emblem, Progress, Tier } from './Tier';
import { Btn, Choices, NameDialog, Notice, pct, signed, tone } from './bits';
import { COLORS } from './chartKit';

const page = 'font-sans max-w-[1200px] mx-auto px-4 lg:px-8 pt-8 pb-16';
const daysLeft = (ends) => Math.max(1, Math.ceil((new Date(ends) - Date.now()) / 86_400_000));
const record = (r) => `${r.wins} won, ${r.losses} lost`;

export function Leaderboard({ me, season, go }) {
  const [period, setPeriod] = useState('all');
  const { data, error, refetch } = useQuery({ queryKey: ['arena', 'board', period], queryFn: () => arenaAPI.leaderboard(period), refetchInterval: 60_000 });
  const month = period === 'season';
  const people = data?.rows.filter((r) => r.kind === 'human') || [];
  const ai = data?.rows.find((r) => r.kind === 'ai');
  const days = season && daysLeft(season.ends);
  const score = (r) => (month ? signed(r.gained) : r.elo);
  return (
    <div className={page}>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-4xl font-extrabold tracking-[-0.02em]">Leaderboard</h1>
          <p className="mt-1 text-arena-muted">{month ? `Most rating points won in ${season?.name || 'this month'}.${days ? ` ${days} day${days > 1 ? 's' : ''} left.` : ''}` : 'The highest rated traders. Everyone plays the same AI.'}</p>
        </div>
        <Choices label="Period" value={period} onChange={setPeriod} options={[['all', 'All time'], ['season', 'This month']]} />
      </div>
      {error && !data ? <div className="mt-8"><Notice retry={refetch}>The leaderboard didn’t load.</Notice></div> : (
        <div className="mt-10 grid gap-x-16 gap-y-12 lg:grid-cols-[minmax(0,1fr)_300px]">
          <div className="min-w-0">
            {!data ? <Skeleton rows={6} /> : (
              <>
                <Podium key={period} people={people.slice(0, 3)} me={me} score={score} />
                {ai && <Mark ai={ai} month={month} people={people} />}
                {people.length > 3 && <Rest people={people.slice(3)} me={me} score={score} month={month} />}
              </>
            )}
          </div>
          <Standing me={me} go={go} />
        </div>
      )}
    </div>
  );
}

const PLACES = [
  ['order-2', 'pt-14 pb-9 sm:pb-12', 'w-24 sm:w-32'],
  ['order-1', 'pt-10 pb-5 sm:pb-6', 'w-[72px] sm:w-24'],
  ['order-3', 'pt-10 pb-3', 'w-[72px] sm:w-24'],
];

/** The best three, in gold, silver and bronze. The layout follows Trophy UI's leaderboard podium (MIT). A place nobody has taken yet stays open. */
function Podium({ people, me, score }) {
  return (
    <div className="relative">
      <div aria-hidden="true" className="absolute inset-x-0 inset-y-0 bg-[radial-gradient(ellipse_46%_50%_at_50%_50%,rgba(224,165,44,0.22),transparent)]" />
      <ol className="relative flex items-end gap-2 sm:gap-3 pt-16" aria-label="Top three">
        {PLACES.map(([order, block, size], i) => {
          const r = people[i];
          const metal = METALS[i + 1];
          return (
            <li key={i} className={cn('podium flex-1 min-w-0 flex flex-col items-center', order)} style={{ animationDelay: `${(2 - i) * 110}ms` }}>
              {r ? <Avatar id={r.id} place={i + 1} className={cn('z-10', size)} /> : <span aria-hidden="true" className={cn('z-10 relative grid place-items-center aspect-square rounded-full border-2 border-dashed bg-arena', size)} style={{ borderColor: `${metal[1]}80` }}><img src={`/ranks/${['first', 'second', 'third'][i]}.svg`} alt="" className="h-1/2 opacity-40" /></span>}
              <div className={cn('relative w-full -mt-3 px-2 text-center rounded-t-2xl border-t-2', block)} style={{ borderTopColor: metal[1], background: `linear-gradient(${metal[1]}38, #1a1a1a 70%)` }}>
                {i === 0 && r && <ShineBorder colors={[metal[0], metal[1]]} />}
                <p className="sr-only">{['First', 'Second', 'Third'][i]}</p>
                {r ? (
                  <>
                    <p className={cn('truncate font-bold', i ? 'sm:text-lg' : 'text-lg sm:text-xl')}>{r.name}</p>
                    <p className={cn('font-extrabold leading-tight tracking-[-0.02em] bg-clip-text text-transparent', i ? 'text-2xl sm:text-3xl' : 'text-4xl sm:text-5xl')} style={{ backgroundImage: `linear-gradient(${metal[0]}, ${metal[1]})` }}>{score(r)}</p>
                    <Tier name={r.tier} className="mt-1 text-sm font-semibold" />
                    {r.id === me?.id && <p className="text-sm text-arena-you font-semibold">You</p>}
                  </>
                ) : <p className="pb-4 text-arena-muted">Nobody yet</p>}
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/** The AI has no place. It is the mark that people are above or below. */
function Mark({ ai, month, people }) {
  const above = people.filter((r) => r.elo > ai.elo).length;
  return (
    <div className="flex items-center gap-4 border-y py-4">
      <Mascot className="h-12 shrink-0" />
      <p><b className="text-arena-ai">The AI</b> <span className="text-arena-muted">{month ? `won ${ai.wins} and lost ${ai.losses} this month.` : <>is rated <span className="text-arena-text font-semibold">{ai.elo}</span>. {above === 0 ? 'Nobody is above it yet.' : above === 1 ? 'One trader is above it.' : `${above} traders are above it.`}</>}</span></p>
    </div>
  );
}

function Rest({ people, me, score, month }) {
  return (
    <table className="mt-4 w-full text-left">
      <thead className="text-sm text-arena-muted"><tr><th className="sr-only">Place</th><th className="font-normal py-2" colSpan={2}>Trader</th><th className="hidden sm:table-cell font-normal py-2">Battles</th><th className="font-normal py-2 pr-3 text-right">{month ? 'Points won' : 'Rating'}</th></tr></thead>
      <tbody>
        {people.map((r) => (
          <tr key={r.id} className={cn('border-t', r.id === me?.id && 'bg-arena-raised')}>
            <td className="w-10 pl-3 text-arena-muted">{r.rank}</td>
            <td className="w-12 py-2"><Avatar id={r.id} className="w-10" /></td>
            <td className="max-w-0 w-1/2 pr-3"><span className={cn('block truncate font-semibold', r.id === me?.id && 'text-arena-you')}>{r.name}{r.id === me?.id && ' (you)'}</span><Tier name={r.tier} className="text-sm" /></td>
            <td className="hidden sm:table-cell text-arena-muted">{record(r)}</td>
            <td className={cn('pr-3 text-right text-lg font-bold', month && tone(r.gained))}>{score(r)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Where the reader stands, next to everybody else. On a phone it is one short row, so the podium stays in view. */
function Standing({ me, go }) {
  const play = <Btn look="primary" className="h-12 px-8 text-base lg:w-full lg:mt-5" onClick={() => go(me?.active ? me.active.id : '')}>{me?.active ? 'Continue' : 'Play'}</Btn>;
  return (
    <section aria-labelledby="standing" className="max-lg:order-first self-start rounded-2xl border bg-arena-panel p-4 lg:p-6">
      <h2 id="standing" className="max-lg:sr-only text-xl font-bold mb-3">Your rating</h2>
      {me ? (
        <>
          <div className="flex items-center gap-4">
            <Emblem name={me.tier.name} className="h-14 w-16 lg:h-16 lg:w-[72px]" />
            <div className="flex-1"><p className="text-4xl lg:text-5xl font-extrabold leading-none tracking-[-0.02em]">{me.elo}</p><p className="mt-1.5 font-semibold">{me.tier.name}</p></div>
            <div className="lg:hidden">{play}</div>
          </div>
          <div className="mt-4 lg:mt-5"><Progress me={me} /></div>
          <p className="max-lg:hidden mt-4">{me.rank ? `You’re number ${me.rank}, with ${record(me)}.` : 'Finish a rated battle to get a place.'}{me.win_streak > 1 && ` ${me.win_streak} wins in a row.`}</p>
          <div className="max-lg:hidden">{play}</div>
        </>
      ) : <div className="flex lg:block items-center gap-5"><p className="flex-1 text-arena-muted">Everyone starts at 1000. Beat the AI to go up, lose and you go down.</p>{play}</div>}
    </section>
  );
}

export function Profile({ me, go, reload, signIn }) {
  const [naming, setNaming] = useState(false);
  if (!me) return <div className={page}><h1 className="text-4xl font-extrabold tracking-[-0.02em]">My record</h1><p className="mt-2 text-arena-muted">Your battles and rating show up here after your first battle.</p><Btn look="primary" className="mt-5" onClick={() => go('')}>Play</Btn></div>;
  const facts = [['Place', me.rank || '–'], ['Battles', record(me)], ['Best battle', pct(me.best)], ['Wins in a row', me.win_streak]];
  return (
    <div className={page}>
      <div className="grid gap-x-16 gap-y-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] lg:items-end">
        <div>
          <div className="flex items-center gap-5">
            <Avatar id={me.id} className="w-28" />
            <div className="min-w-0"><h1 className="truncate text-2xl font-bold">{me.name}</h1><p className="text-6xl font-extrabold leading-none tracking-[-0.03em]">{me.elo}</p><Tier name={me.tier.name} className="mt-2 font-semibold" /></div>
          </div>
          <div className="mt-5 max-w-md"><Progress me={me} /></div>
        </div>
        {me.ratings.length > 2 && <Rating points={me.ratings} />}
      </div>
      <dl className="mt-10 py-5 border-y grid grid-cols-2 sm:grid-cols-4 gap-x-6 gap-y-5">{facts.map(([k, v]) => <div key={k}><dt className="text-arena-muted">{k}</dt><dd className="text-xl font-bold">{v}</dd></div>)}</dl>
      <h2 className="mt-10 mb-2 text-xl font-bold">Battles</h2>
      <BattleTable own rows={me.history} go={go} empty="No finished battles yet." />
      <div className="mt-10 flex flex-wrap items-center gap-x-6 gap-y-3"><Btn onClick={() => setNaming(true)}>Change name</Btn><AccountLine signIn={signIn} /></div>
      {naming && <NameDialog current={me.name} onDone={() => { setNaming(false); reload(); }} onClose={() => setNaming(false)} />}
    </div>
  );
}

function Rating({ points }) {
  const low = Math.min(...points) - 5;
  const span = Math.max(...points) + 5 - low;
  const d = points.map((v, i) => `${i ? 'L' : 'M'}${((i / (points.length - 1)) * 100).toFixed(2)} ${(100 - ((v - low) / span) * 100).toFixed(2)}`).join('');
  return <figure><svg viewBox="0 0 100 100" preserveAspectRatio="none" className="w-full h-32" role="img" aria-label={`Rating from ${points[0]} to ${points[points.length - 1]}`}><path d={d} fill="none" stroke={COLORS.you} strokeWidth="2.5" vectorEffect="non-scaling-stroke" strokeLinejoin="round" /></svg><figcaption className="text-sm text-arena-muted">Rating after each battle, highest {Math.max(...points)}</figcaption></figure>;
}

export const Skeleton = ({ rows = 5 }) => <div role="status" aria-label="Loading" className="space-y-2">{Array.from({ length: rows }, (_, i) => <div key={i} className="arena-skeleton h-14 rounded" />)}</div>;
