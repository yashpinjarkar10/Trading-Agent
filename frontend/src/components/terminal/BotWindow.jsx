import { useMemo, useRef } from 'react';
import { Maximize2 } from 'lucide-react';
import { cn } from '../../utils/cn';
import BattleChart from '../arena/BattleChart';
import { pct, tone } from '../arena/bits';
import { COLORS } from '../arena/chartKit';
import Mascot from './Mascot';
import Cursors from './Cursors';
import Work, { useWork } from './Work';
import { ACT, CHECKS, VOTE, aiLevels, mindOf } from './bot';

/** The AI at work, always in view: under the trade panel, or as a small card on a phone. Click it for the full desk. `tight`: give the trade panel more room. */
export default function BotWindow({ battle, view, playing, onOpen, tight, className }) {
  const { ai, rules, bars, precision, timeframe, cursor } = battle;
  const box = useRef(null);
  const hub = useRef(null);
  const spy = useRef(null);
  const levels = useMemo(() => aiLevels(ai), [ai]);
  const mind = mindOf(ai, rules);
  const [lines, say] = useWork(mind);
  const working = ai.status === 'active' && Boolean(mind);
  const ret = (ai.equity / rules.start - 1) * 100;
  return (
    <section ref={box} aria-label="AI desk" className={cn('group relative flex flex-col bg-arena rounded-md overflow-hidden', className)}>
      <button type="button" onClick={onOpen} aria-label="Open the AI’s desk" className="flex items-center gap-2 h-11 px-3 shrink-0 text-left arena-focus -outline-offset-2 hover:bg-arena-raised transition-colors">
        <span ref={hub} className="shrink-0"><Mascot act={mind?.act} className="h-9 w-[25px]" /></span>
        <span className="min-w-0 leading-tight"><b className="block text-arena-ai whitespace-nowrap">AI desk</b><span className="block text-xs text-arena-muted">{ACT[mind?.act] || 'Ready'}</span></span>
        <b className={cn('ml-auto pl-3 tabular-nums text-[15px]', tone(ret))}>{pct(ret)}</b>
        <Maximize2 className="w-4 h-4 text-arena-muted group-hover:text-arena-text" strokeWidth={1.5} />
      </button>
      <div onClick={onOpen} className="max-lg:hidden flex-1 min-h-0 flex flex-col cursor-pointer">
        <div data-spot="chart" className={cn('relative flex-1 border-y', tight ? 'min-h-[100px]' : 'min-h-[130px]')}><BattleChart small spy={spy} bars={bars} side={ai} color={COLORS.ai} precision={precision} timeframe={timeframe} view={view} hidden levels={levels} label="The AI’s chart" className="pointer-events-none" /></div>
        <ul className={cn('shrink-0 grid grid-cols-3 gap-px bg-arena-line', tight && '[@media(max-height:860px)]:hidden')}>
          {Object.entries(CHECKS).map(([id, [name]]) => { const c = mind?.checks.find((x) => x.id === id); return <li key={id} className="bg-arena"><div data-spot={`row-${id}`} className="px-2.5 py-1.5 leading-tight"><span className="block text-[11px] text-arena-muted">{name}</span><b key={c?.vote} className={cn('bot-vote block text-[13px]', VOTE[c?.vote ?? 0][1])}>{VOTE[c?.vote ?? 0][0]}</b></div></li>; })}
        </ul>
        <div className={cn('shrink-0 border-t [@media(max-height:760px)]:hidden', tight && '[@media(max-height:960px)]:hidden')}><Work mind={mind} lines={lines} candle={cursor} working={working} /></div>
      </div>
      {working && <Cursors small {...{ root: box, hub, spy, bars, mind, playing, say }} order={ai.pending || ai.position} candle={cursor} />}
    </section>
  );
}
