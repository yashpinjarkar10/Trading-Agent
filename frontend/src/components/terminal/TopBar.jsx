import { useEffect, useState } from 'react';
import { ArrowLeft, ChevronDown, Flag, PenLine, Volume2, VolumeX } from 'lucide-react';
import { cn } from '../../utils/cn';
import { pct, tone } from '../arena/bits';
import { VIEWS } from '../arena/chartKit';
import { useCounter } from '../arena/motion';
import { useSetting } from '../arena/settings';
import Icon from './Icon';
import Menu, { Item, on, tile } from './Menu';
import { CHART_TYPES } from './tools';

const Split = ({ className }) => <span aria-hidden="true" className={cn('w-px h-5 mx-1 bg-arena-line shrink-0', className)} />;

export default function TopBar({ battle, title, view, setView, type, setType, openIndicators, chart, root, leave, tools, setTools, giveUp, setError }) {
  const [sound, setSound] = useSetting('sound', true);
  const sizes = VIEWS[battle.timeframe];
  const [full, setFull] = useState(false);
  useEffect(() => {
    const f = () => setFull(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', f);
    return () => { document.removeEventListener('fullscreenchange', f); if (document.fullscreenElement) document.exitFullscreen(); };
  }, []);
  const snapshot = () => chart.current.picture().toBlob((blob) => {
    if (!blob) { setError('The picture couldn’t be made.'); return; }
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: 'battle-chart.png' });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  });
  const now = CHART_TYPES.find(([id]) => id === type) || CHART_TYPES[0];
  return (
    <header className="shrink-0 bg-arena rounded-b-md">
      <div className="relative h-11 lg:h-[38px] px-1 flex items-center gap-0.5 max-sm:gap-0">
        <button type="button" title="Leave. The battle waits for you." aria-label="Leave the battle" onClick={leave} className={cn(tile, 'w-9 h-9 lg:h-8 shrink-0')}><ArrowLeft className="w-5 h-5" strokeWidth={1.5} /></button>
        <button type="button" aria-label="Drawing tools" aria-pressed={tools} onClick={() => setTools(!tools)} className={cn(tile, 'lg:hidden w-9 h-9 shrink-0', tools && on)}><PenLine className="w-5 h-5" strokeWidth={1.5} /></button>
        <h1 className="hidden lg:block px-2 font-semibold truncate max-w-[16rem]">{title}</h1>
        <Split className="hidden sm:block" />
        <div role="group" aria-label="Candle size" className="hidden md:flex">{sizes.map(([text, size]) => <button key={size} type="button" aria-pressed={view === size} onClick={() => setView(size)} className={cn(tile, 'h-8 min-w-9 px-2', view === size && on)}>{text}</button>)}</div>
        <Menu label="Candle size" className="md:hidden h-9 px-2 max-sm:px-1" button={<span className="flex items-center gap-0.5">{sizes.find(([, s]) => s === view)[0]}<ChevronDown className="w-3.5 h-3.5" /></span>}>{(close) => sizes.map(([text, size]) => <Item key={size} active={view === size} onClick={() => { setView(size); close(); }}>{text}</Item>)}</Menu>
        <Split className="max-sm:hidden" />
        <Menu label="Chart type" className="w-9 h-8" button={<Icon name={now[2]} />}>{(close) => CHART_TYPES.map(([id, name, icon]) => <Item key={id} active={type === id} icon={<Icon name={icon} />} onClick={() => { setType(id); close(); }}>{name}</Item>)}</Menu>
        <Split className="max-sm:hidden" />
        <button type="button" title="Indicators (/)" aria-label="Indicators" onClick={openIndicators} className={cn(tile, '!flex items-center h-8 px-1.5')}><Icon name="header-indicators-metrics-and-strategies" /><span className="hidden md:inline pr-1">Indicators</span></button>
        <Split className="hidden sm:block" />
        <button type="button" title="Undo" aria-label="Undo drawing" onClick={() => chart.current.undo()} className={cn(tile, 'max-sm:hidden w-9 h-8')}><Icon name="header-undo-toggle-maximized-pane-state" /></button>
        <button type="button" title="Redo" aria-label="Redo drawing" onClick={() => chart.current.redo()} className={cn(tile, 'max-sm:hidden w-9 h-8')}><Icon name="header-redo-toggle-maximized-pane-state" /></button>
        <Score battle={battle} />
        <button type="button" title="Sound" aria-label="Sound" aria-pressed={sound} onClick={() => setSound(!sound)} className={cn(tile, 'max-sm:hidden w-9 h-8')}>{sound ? <Volume2 className="w-5 h-5" strokeWidth={1.5} /> : <VolumeX className="w-5 h-5" strokeWidth={1.5} />}</button>
        <button type="button" title="Save a picture of the chart" aria-label="Save a picture of the chart" onClick={snapshot} className={cn(tile, 'max-sm:hidden w-9 h-8')}><Icon name="header-take-a-snapshot" /></button>
        {document.fullscreenEnabled && <button type="button" title="Full screen" aria-label="Full screen" aria-pressed={full} onClick={() => (full ? document.exitFullscreen() : root.current.requestFullscreen())} className={cn(tile, 'max-sm:hidden w-9 h-8', full && on)}><Icon name="header-fullscreen-mode" /></button>}
        <GiveUp onConfirm={giveUp} disabled={Boolean(battle.result)} />
      </div>
    </header>
  );
}

/** Both returns, with a bar that leans towards whoever is ahead. */
function Score({ battle: { you, ai, rules, player } }) {
  const ret = (side) => (side.equity / rules.start - 1) * 100;
  const [mine, theirs] = [useCounter(ret(you)), useCounter(ret(ai))];
  const lean = 50 + Math.max(-46, Math.min(46, ((ret(you) - ret(ai)) / rules.target) * 46));
  return (
    <div aria-label="Score" role="group" className="ml-auto sm:mr-1 max-sm:text-xs sm:min-w-[190px] lg:min-w-[210px]">
      <p className="flex items-baseline justify-between gap-1.5 sm:gap-3 tabular-nums leading-5">
        <span className="whitespace-nowrap"><span className="text-arena-you font-semibold max-lg:hidden inline-block align-bottom max-w-[6rem] xl:max-w-[10rem] truncate" title={player.name}>{player.name}</span><span className="max-lg:hidden"> </span><span className="text-arena-you font-semibold lg:hidden">You </span><b className={tone(mine)}>{pct(mine)}</b></span>
        <span className="whitespace-nowrap"><b className={tone(theirs)}>{pct(theirs)}</b><span className="text-arena-ai font-semibold"> AI</span></span>
      </p>
      <div aria-hidden="true" className="relative h-1 rounded-full overflow-hidden bg-arena-ai"><div className="absolute inset-0 origin-left bg-arena-you transition-transform duration-500 ease-out" style={{ transform: `scaleX(${lean / 100})` }} /><div className="absolute inset-y-0 left-1/2 w-0.5 -ml-px bg-arena" /></div>
    </div>
  );
}

function GiveUp({ onConfirm, disabled }) {
  const [sure, setSure] = useState(false);
  useEffect(() => { if (!sure) return; const t = setTimeout(() => setSure(false), 4000); return () => clearTimeout(t); }, [sure]);
  return <button type="button" disabled={disabled} title="Give up" aria-label={sure ? 'Lose this battle?' : 'Give up'} onClick={() => (sure ? onConfirm() : setSure(true))} className={cn(tile, '!flex items-center justify-center gap-1.5 min-w-9 h-8 px-2 shrink-0', sure && '!bg-arena-down !text-arena font-semibold max-lg:absolute max-lg:right-1')}><Flag className="w-[18px] h-[18px]" strokeWidth={1.5} />{sure && 'Lose?'}</button>;
}
