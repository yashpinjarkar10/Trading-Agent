import { useQuery } from '@tanstack/react-query';
import { arenaAPI } from '../../services/arena';
import { cn } from '../../utils/cn';
import Avatar from './Avatar';
import { FIRST } from './NewBattle';
import { Past } from './Stage';
import { Btn, Notice, RESULT, pct, tone } from './bits';
import { useSetting } from './settings';

const WON = { you: 'text-arena-you', ai: 'text-arena-ai' };
const ago = (iso) => {
  const min = Math.max(0, Math.round((Date.now() - new Date(iso)) / 60_000));
  return min < 1 ? 'just now' : min < 60 ? `${min} min ago` : min < 1440 ? `${Math.round(min / 60)} h ago` : `${Math.round(min / 1440)} d ago`;
};
const link = 'font-semibold text-arena-text underline decoration-arena-muted underline-offset-4 hover:decoration-arena-text arena-focus rounded-sm';

export default function Lobby({ data, start, busy, error, go }) {
  const { me, daily, recent, live, top } = data;
  const battles = [...live, ...recent].slice(0, 6);
  return (
    <div className="font-sans">
      <Play {...{ data, start, busy, error, go }} />
      <div className="max-w-[1200px] mx-auto px-4 lg:px-8 pb-16">
        <Today daily={daily} me={me} start={start} busy={busy} go={go} />
        <div className="mt-14 grid gap-x-16 gap-y-12 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.35fr)]">
          <section aria-labelledby="best">
            <Title id="best" more={top.length > 0 && 'Full leaderboard'} onMore={() => go('leaderboard')}>Best traders</Title>
            {top.length ? (
              <ol>{top.map((r) => (
                <li key={r.id} className="flex items-center gap-3 py-1.5">
                  <span className="w-5 text-arena-muted">{r.rank}</span><Avatar id={r.id} className="w-8" /><span className={cn('flex-1 truncate', r.rank === 1 && 'font-bold', r.id === me?.id && 'text-arena-you')}>{r.name}{r.id === me?.id && ' (you)'}</span>
                  <span className={r.rank === 1 ? 'font-bold' : ''}>{r.elo}</span>
                </li>
              ))}</ol>
            ) : <p className="py-2.5 text-arena-muted">Nobody is ranked yet. Finish a battle and first place is yours.</p>}
            {me && <p className="mt-3 text-arena-muted">{me.rank ? <>You’re number {me.rank}, rated {me.elo}.</> : <>You start at {me.elo}. Finish a rated battle to get a place.</>} <button type="button" onClick={() => go('me')} className={link}>My record</button></p>}
          </section>
          <section aria-labelledby="recent" className="min-w-0">
            <Title id="recent">Latest battles</Title>
            <BattleTable rows={battles} go={go} empty="None yet. Yours will show up here." />
          </section>
        </div>
        <p className="mt-14 text-sm text-arena-muted">Pretend money. Charts by <a href="https://www.tradingview.com/" target="_blank" rel="noreferrer" className="underline underline-offset-4 arena-focus">TradingView Lightweight Charts</a>.</p>
      </div>
    </div>
  );
}

const Title = ({ id, children, more, onMore }) => <div className="flex items-baseline justify-between gap-4 mb-2"><h2 id={id} className="text-xl font-bold">{children}</h2>{more && <button type="button" onClick={onMore} className={cn(link, 'text-sm')}>{more}</button>}</div>;

/** The page is a hidden chart: the past on the left, and the player's turn where it stops. The rules are its two price lines. */
function Play({ data: { me, score }, start, busy, error, go }) {
  const [setup, setSetup] = useSetting('setup', FIRST);
  const { data } = useQuery({ queryKey: ['arena', 'markets'], queryFn: arenaAPI.markets, staleTime: Infinity });
  const presets = Object.entries(data?.presets || {});
  const active = me?.active;
  const chosen = data?.presets[setup.preset] ? setup.preset : 'standard';
  const rules = active?.rules || data?.presets[chosen];
  const total = score.humans + score.ai;
  const [win, out] = rules ? [`+${rules.target}%, you win`, `−${rules.max_loss}%, you’re out`] : [' ', ' '];
  return (
    <section aria-labelledby="play" className="relative flex flex-col lg:flex-row lg:h-[min(620px,calc(100vh-11rem))] lg:min-h-[500px] overflow-hidden">
      <div className="h-[188px] lg:relative lg:h-auto lg:w-[44%] shrink-0">
        <div className="absolute lg:inset-0 max-lg:left-0 max-lg:right-[14%] max-lg:top-9 max-lg:h-[116px] overflow-hidden"><div className="absolute inset-x-0 top-0 h-[146px] lg:h-full"><Past /></div></div>
        <div className="lg:hidden absolute z-10 inset-x-0 top-2"><Line color="up">{win}</Line></div>
        <div className="lg:hidden absolute z-10 inset-x-0 top-[156px]"><Line color="down">{out}</Line></div>
      </div>
      <div aria-hidden="true" className="absolute max-lg:right-[14%] max-lg:top-0 max-lg:h-[188px] lg:left-[44%] lg:inset-y-0 w-px bg-arena-you"><span className="absolute -left-[5px] top-0 border-x-[5.5px] border-t-[8px] !border-x-transparent !border-t-[#5b8cff]" /></div>

      <div className="relative flex-1 flex flex-col lg:py-10">
        <div className="max-lg:hidden"><Line color="up">{win}</Line></div>
        <div className="flex-1 flex flex-col justify-center px-4 lg:pl-14 lg:pr-8 pt-4 pb-8 lg:pt-8 max-w-[620px]">
          <h1 id="play" className="text-[2rem] leading-[1.08] sm:text-6xl sm:leading-[1.02] font-extrabold tracking-[-0.025em] text-balance">Trade the rest of this chart better than the AI</h1>
          <p className="sm:hidden mt-3 text-arena-muted">Same candles, same money. What you traded stays secret until the end.</p>
          <p className="max-sm:hidden mt-4 text-lg text-arena-muted max-w-[34rem]">{total > 1 ? `The AI has won ${score.ai} of ${total} so far. ` : ''}You both get the same candles and the same money. What you traded, and when it happened, stays secret until the end.</p>
          {active ? (
            <div className="mt-5 sm:mt-7"><Btn look="play" className="w-full sm:w-auto" onClick={() => go(active.id)}>Continue your battle</Btn><p className="mt-3 text-arena-muted">You’re on candle {active.played} of {active.rules.bars}.</p></div>
          ) : (
            <>
              <div role="radiogroup" aria-label="Length" className="mt-5 sm:mt-7 flex flex-wrap gap-x-7 gap-y-2">
                {presets.map(([id, p]) => (
                  <label key={id} className={cn('group cursor-pointer pb-1.5 border-b-2 transition-colors has-[:focus-visible]:outline has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-4 has-[:focus-visible]:outline-arena-you', chosen === id ? '!border-arena-text' : '!border-transparent text-arena-muted hover:text-arena-text')}>
                    <input type="radio" name="length" className="sr-only" checked={chosen === id} onChange={() => setSetup({ ...setup, preset: id })} /><span className="font-semibold">{p.name}</span> <span className="text-sm">{p.bars} candles</span>
                  </label>
                ))}
              </div>
              <div className="mt-5 sm:mt-6 flex flex-wrap items-center gap-x-6 gap-y-4">
                <Btn look="play" className="w-full sm:w-auto" disabled={busy || !data} onClick={() => start({ group: setup.group, timeframe: setup.timeframe, preset: chosen })}>{busy ? 'Finding a chart' : 'Play'}</Btn>
                <button type="button" onClick={() => go('new')} className={link}>Choose the market or candle size</button>
              </div>
            </>
          )}
          {error && <div className="mt-4"><Notice>{error}</Notice></div>}
        </div>
        <div className="max-lg:hidden"><Line color="down">{out}</Line></div>
      </div>
    </section>
  );
}

const Line = ({ color, children }) => <div className="flex items-center"><span aria-hidden="true" className={cn('flex-1 border-t border-dashed', color === 'up' ? '!border-arena-up' : '!border-arena-down')} /><p className={cn('px-2.5 h-6 leading-6 text-sm font-semibold text-arena whitespace-pre', color === 'up' ? 'bg-arena-up' : 'bg-arena-down')}>{children}</p></div>;

function Today({ daily, me, start, busy, go }) {
  const { mine, results, rules } = daily;
  const best = results[0];
  return (
    <section aria-labelledby="today" className="mt-10 lg:mt-14 py-6 border-y flex flex-wrap items-center justify-between gap-x-10 gap-y-4">
      <div className="max-w-[60ch]">
        <h2 id="today" className="text-xl font-bold">Today’s chart</h2>
        <p className="mt-1 text-arena-muted">One chart a day, the same for everyone, one try. {rules.bars} candles.{best && <> {best.player} leads with <span className={tone(best.you_pct)}>{pct(best.you_pct)}</span>.</>}{me?.daily_streak > 0 && ` You’ve played ${me.daily_streak} day${me.daily_streak > 1 ? 's' : ''} in a row.`}</p>
      </div>
      {mine ? <Btn onClick={() => go(mine.id)}>{mine.status === 'done' ? 'See your result' : 'Continue'}</Btn> : <Btn disabled={busy || Boolean(me?.active)} title={me?.active ? 'Finish your battle first' : undefined} onClick={() => start({ daily: true })}>Play today’s chart</Btn>}
    </section>
  );
}

/** `own`: a list of one person's battles, so the market comes first instead of their name. */
export function BattleTable({ rows, go, empty, own }) {
  if (!rows.length) return <p className="py-2.5 text-arena-muted">{empty}</p>;
  return (
    <ul>
      {rows.map((b) => {
        const done = b.status === 'done';
        const market = b.name || 'Mystery market';
        const body = (
          <>
            <span className="flex-1 min-w-0"><span className="block truncate">{own ? market : b.player}</span><span className="block text-sm text-arena-muted truncate">{!own && `${market}, `}{b.timeframe} candles{b.day ? ', daily chart' : b.ranked ? '' : ', practice'}</span></span>
            {done ? (
              <>
                <span className="hidden sm:block w-36 text-right text-sm"><span className={tone(b.you_pct)}>{pct(b.you_pct)}</span>{b.ai_pct !== null && <> <span className="text-arena-muted">vs</span> <span className={tone(b.ai_pct)}>{pct(b.ai_pct)}</span></>}</span>
                <span className="w-28 text-right"><span className={cn('block', WON[b.winner])}>{own && b.winner === 'you' ? 'You won' : RESULT[b.winner]}</span><span className="block text-sm text-arena-muted">{ago(b.ended)}</span></span>
              </>
            ) : <span className="w-28 text-right"><span className="text-arena-up">Playing now</span><span className="block text-sm text-arena-muted">{b.played} of {b.rules.bars}</span></span>}
          </>
        );
        const look = 'w-full flex items-center gap-3 py-2.5 px-2 -mx-2 text-left box-content';
        return <li key={b.id}>{done ? <button type="button" onClick={() => go(b.id)} className={cn(look, 'rounded hover:bg-arena-panel arena-focus')}>{body}</button> : <div className={look}>{body}</div>}</li>;
      })}
    </ul>
  );
}
