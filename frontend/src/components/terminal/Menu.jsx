import { useEffect, useRef, useState } from 'react';
import { cn } from '../../utils/cn';

export const tile = 'grid place-items-center rounded arena-focus -outline-offset-2 transition-colors text-arena-text hover:bg-arena-raised disabled:opacity-35 disabled:pointer-events-none';
export const on = 'bg-[#2962ff33] !text-[#6f9bff]';

/** A button that opens a panel. Closes on a pick, a press outside or Escape. `children` gets close(). */
export default function Menu({ label, button, className, panel, children, side = 'down', disabled }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  const trigger = useRef(null);
  const [at, setAt] = useState({});
  useEffect(() => {
    if (!open) return;
    const away = (e) => { if (!ref.current?.contains(e.target)) setOpen(false); };
    const key = (e) => { if (e.key === 'Escape') { e.stopPropagation(); setOpen(false); trigger.current?.focus(); } };
    document.addEventListener('pointerdown', away, true);
    document.addEventListener('keydown', key, true);
    return () => { document.removeEventListener('pointerdown', away, true); document.removeEventListener('keydown', key, true); };
  }, [open]);
  const toggle = () => {
    const r = trigger.current.getBoundingClientRect();
    // Fixed, so a scrolling bar can't cut it off
    setAt(side === 'right' ? { left: r.right + 4, top: 48, maxHeight: window.innerHeight - 100 }
      : side === 'up' ? { left: Math.max(8, Math.min(r.left, window.innerWidth - 250)), bottom: window.innerHeight - r.top + 4, maxHeight: r.top - 16 }
        : { left: Math.max(8, Math.min(r.left, window.innerWidth - 250)), top: r.bottom + 4, maxHeight: window.innerHeight - r.bottom - 20 });
    setOpen(!open);
  };
  return (
    <span ref={ref} className="contents">
      <button ref={trigger} type="button" title={label} aria-label={label} aria-haspopup="true" aria-expanded={open} disabled={disabled} onClick={toggle} className={cn(tile, open && 'bg-arena-raised', className)}>{button}</button>
      {open && <div style={at} className={cn('fixed z-50 min-w-[200px] overflow-y-auto rounded-md border border-arena-line bg-[#1f1f1f] py-1.5 shadow-[0_4px_16px_rgba(0,0,0,0.5)]', panel)}>{children(() => setOpen(false))}</div>}
    </span>
  );
}

export function Item({ icon, children, hint, active, onClick }) {
  return (
    <button type="button" aria-pressed={active} onClick={onClick} className={cn('w-full h-9 px-3 flex items-center gap-2 text-sm text-left arena-focus -outline-offset-2', active ? 'bg-arena-text text-arena' : 'hover:bg-arena-line')}>
      {icon}<span className="flex-1 truncate">{children}</span>{hint && <span className={cn('text-xs', active ? 'text-arena/70' : 'text-arena-muted')}>{hint}</span>}
    </button>
  );
}
