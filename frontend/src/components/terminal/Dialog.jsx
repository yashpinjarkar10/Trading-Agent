import { useEffect, useRef } from 'react';
import { X } from 'lucide-react';
import { cn } from '../../utils/cn';

export default function Dialog({ title, onClose, className, children }) {
  const ref = useRef(null);
  useEffect(() => { ref.current.showModal(); }, []);
  return (
    <dialog ref={ref} aria-label={title} onClose={onClose} onClick={(e) => e.target === ref.current && ref.current.close()} className={cn('arena open:flex flex-col overflow-hidden m-auto p-0 rounded-lg border border-arena-line !bg-[#1f1f1f] text-arena-text backdrop:bg-black/50 shadow-[0_8px_32px_rgba(0,0,0,0.6)]', className)}>
        <header className="flex items-center justify-between pl-5 pr-3 h-14 shrink-0">
          <h2 className="text-xl font-semibold">{title}</h2>
          <button type="button" aria-label="Close" onClick={() => ref.current.close()} className="p-2 rounded hover:bg-arena-line arena-focus"><X className="w-5 h-5" strokeWidth={1.5} /></button>
        </header>
        {children}
    </dialog>
  );
}
