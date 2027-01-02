import { useState } from 'react';
import { Lock, Unlock } from 'lucide-react';
import { cn } from '../../utils/cn';
import Icon from './Icon';
import Menu, { Item, on, tile } from './Menu';
import { GROUPS, TOOLS } from './tools';

const MAC = /Mac|iPhone|iPad/.test(navigator.userAgent);
const size = 'w-10 h-9 shrink-0';

/** Every drawing tool, in TradingView's groups. Each group remembers its last tool. */
export default function ToolRail({ tool, setTool, magnet, setMagnet, stay, setStay, locked, setLocked, unseen, setUnseen, onClear, count }) {
  const [last, setLast] = useState(() => GROUPS.map((g) => g.sections[0][1][0].id));
  const [sure, setSure] = useState(false);
  const pick = (i, id) => { setLast((all) => all.map((v, n) => (n === i ? id : v))); setTool(id); };
  return (
    <nav aria-label="Drawing tools" className="h-full w-[52px] bg-arena rounded-md flex flex-col items-center gap-0.5 py-1.5 overflow-y-auto overflow-x-hidden [scrollbar-width:none]">
      <button type="button" title="Cursor (Esc)" aria-label="Cursor" aria-pressed={!tool} onClick={() => setTool(null)} className={cn(tile, size, !tool && on)}><Icon name="draw-cursor" /></button>
      {GROUPS.map((g, i) => {
        const now = TOOLS[last[i]];
        const active = tool === now.id;
        return (
          <span key={g.title} className="relative group shrink-0">
            <button type="button" title={now.label} aria-label={now.label} aria-pressed={active} onClick={() => setTool(active ? null : now.id)} className={cn(tile, size, active && on)}><Icon name={now.icon} /></button>
            <Menu
              side="right" label={g.title} panel="w-[290px]" className="absolute right-[-5px] top-0 h-9 w-3 rounded-sm opacity-60 lg:opacity-0 group-hover:opacity-100 focus-visible:opacity-100 aria-expanded:opacity-100"
              button={<svg viewBox="0 0 6 10" className="w-1.5 h-2.5" fill="none" stroke="currentColor" strokeWidth="1.4" aria-hidden="true"><path d="m1 1 4 4-4 4" /></svg>}
            >
              {(close) => g.sections.map(([name, tools]) => (
                <div key={name} className="pb-1">
                  <p className="px-3 pt-2 pb-1 text-[11px] uppercase tracking-wide text-arena-muted">{name}</p>
                  {tools.map((t) => <Item key={t.id} active={tool === t.id} hint={t.key && (MAC ? t.key.replace('Alt', '⌥') : t.key.replace(' ', ' + '))} icon={<Icon name={t.icon} />} onClick={() => { pick(i, t.id); close(); }}>{t.label}</Item>)}
                </div>
              ))}
            </Menu>
          </span>
        );
      })}
      <hr className="w-7 my-1 border-t shrink-0" />
      <button type="button" title="Measure" aria-label="Measure" aria-pressed={tool === 'date-and-price-range'} onClick={() => setTool('date-and-price-range')} className={cn(tile, size, tool === 'date-and-price-range' && on)}><Icon name="draw-measure" /></button>
      <button type="button" title="Magnet: snap to open, high, low and close" aria-label="Magnet" aria-pressed={magnet !== 'off'} onClick={() => setMagnet(magnet === 'off' ? 'weak' : magnet === 'weak' ? 'strong' : 'off')} className={cn(tile, size, magnet !== 'off' && on)}><Icon name={magnet === 'strong' ? 'draw-magnet-strong' : 'draw-magnet-weak'} /></button>
      <button type="button" title="Stay in drawing mode" aria-label="Stay in drawing mode" aria-pressed={stay} onClick={() => setStay(!stay)} className={cn(tile, size, stay && on)}><Icon name="draw-stay-mode" /></button>
      <button type="button" title={locked ? 'Unlock drawings' : 'Lock all drawings'} aria-label="Lock all drawings" aria-pressed={locked} onClick={() => setLocked(!locked)} className={cn(tile, size, locked && on)}>{locked ? <Lock className="w-5 h-5" strokeWidth={1.4} /> : <Unlock className="w-5 h-5" strokeWidth={1.4} />}</button>
      <button type="button" title={unseen ? 'Show drawings' : 'Hide all drawings'} aria-label="Hide all drawings" aria-pressed={unseen} onClick={() => setUnseen(!unseen)} className={cn(tile, size, unseen && on)}><Icon name={unseen ? 'draw-hide-drawings-active' : 'draw-hide-drawings'} /></button>
      <button
        type="button" disabled={!count} title={sure ? 'Press again to remove them all' : 'Remove all drawings'} aria-label={sure ? `Remove all ${count} drawings? Press again` : 'Remove all drawings'} onBlur={() => setSure(false)} onPointerLeave={() => setSure(false)}
        onClick={() => { if (sure) onClear(); setSure(!sure); }} className={cn(tile, size, sure && '!bg-arena-down !text-arena')}
      ><Icon name="draw-trash" /></button>
    </nav>
  );
}
