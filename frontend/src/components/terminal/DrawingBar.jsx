import { Copy, GripVertical, Lock, Trash2, Unlock } from 'lucide-react';
import { cn } from '../../utils/cn';
import Menu, { Item, on, tile } from './Menu';
import { TOOLS } from './tools';

const PALETTE = ['#ffffff', '#b2b5be', '#787b86', '#363a45', '#f23645', '#ff9800', '#ffeb3b', '#4caf50', '#089981', '#00bcd4', '#2962ff', '#673ab7', '#9c27b0', '#e91e63', '#f7525f', '#22ab94'];
const DASH = { solid: '0', dashed: '5 4', dotted: '1.5 3' };
const Line = ({ width = 2, dash = '0' }) => <svg viewBox="0 0 28 10" className="w-7 h-2.5" aria-hidden="true"><path d="M1 5h26" stroke="currentColor" strokeWidth={width} strokeDasharray={dash} /></svg>;

/** Style of the picked drawing, floating over the chart. A long or short position can become an order. */
export default function DrawingBar({ drawing, chart, onTrade }) {
  const { style } = drawing;
  const set = (change) => chart.current.edit({ ...drawing, style: { ...style, ...change } });
  const position = drawing.kind === 'long-position' || drawing.kind === 'short-position';
  const button = 'w-9 h-9';
  return (
    <div role="toolbar" aria-label={`${TOOLS[drawing.kind]?.label || 'Drawing'} style`} className="arena-in absolute left-1/2 -translate-x-1/2 top-12 z-[7] flex items-center rounded-md border border-arena-line bg-[#1f1f1f] shadow-[0_2px_8px_rgba(0,0,0,0.4)]">
      <GripVertical className="w-4 h-4 mx-0.5 text-arena-muted" aria-hidden="true" />
      {position ? <button type="button" onClick={() => onTrade(drawing)} className="h-7 mx-1 px-3 rounded text-sm font-semibold bg-[#2962ff] text-white hover:bg-[#1e53e5] arena-focus whitespace-nowrap">Trade this</button> : (
        <>
          <Menu label="Colour" className={button} panel="!min-w-0 w-[172px] !p-2" button={<span className="w-5 h-5 rounded-sm border border-arena-line" style={{ background: style.color }} />}>
            {(close) => <div className="grid grid-cols-4 gap-1.5">{PALETTE.map((c) => <button key={c} type="button" aria-label={c} aria-pressed={style.color === c} onClick={() => { set({ color: c, ...(style.backgroundColor && { backgroundColor: c }), ...(style.textColor && { textColor: c }) }); close(); }} className={cn('w-8 h-8 rounded arena-focus', style.color === c && 'ring-2 ring-white')} style={{ background: c }} />)}</div>}
          </Menu>
          <Menu label="Line width" className={button} button={<Line width={style.width} />}>{(close) => [1, 2, 3, 4].map((w) => <Item key={w} active={style.width === w} icon={<Line width={w} />} onClick={() => { set({ width: w }); close(); }}>{w}px</Item>)}</Menu>
          <Menu label="Line style" className={button} button={<Line dash={DASH[style.lineStyle]} />}>{(close) => Object.keys(DASH).map((s) => <Item key={s} active={style.lineStyle === s} icon={<Line dash={DASH[s]} />} onClick={() => { set({ lineStyle: s }); close(); }}>{s[0].toUpperCase() + s.slice(1)}</Item>)}</Menu>
        </>
      )}
      <button type="button" title="Copy" aria-label="Copy" onClick={() => chart.current.copy(drawing)} className={cn(tile, button)}><Copy className="w-[18px] h-[18px]" strokeWidth={1.5} /></button>
      <button type="button" title="Lock" aria-label="Lock" aria-pressed={Boolean(drawing.locked)} onClick={() => chart.current.edit({ ...drawing, locked: !drawing.locked })} className={cn(tile, button, drawing.locked && on)}>{drawing.locked ? <Lock className="w-[18px] h-[18px]" strokeWidth={1.5} /> : <Unlock className="w-[18px] h-[18px]" strokeWidth={1.5} />}</button>
      <button type="button" title="Delete" aria-label="Delete drawing" onClick={() => chart.current.remove(drawing.id)} className={cn(tile, button)}><Trash2 className="w-[18px] h-[18px]" strokeWidth={1.5} /></button>
    </div>
  );
}
