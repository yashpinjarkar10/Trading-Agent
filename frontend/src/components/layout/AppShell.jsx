import { useEffect, useState } from 'react';
import { Search } from 'lucide-react';
import { healthAPI } from '../../services/api';
import { cn } from '../../utils/cn';

const NAV = [
  { id: 'stock', label: 'Stock' },
  { id: 'reports', label: 'Reports' },
  { id: 'events', label: 'World events' },
];

export default function AppShell({ current, onChange, symbol, onSymbolChange, children }) {
  const [input, setInput] = useState('');
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let live = true;
    const check = () => healthAPI.check().then(() => live && setOffline(false), () => live && setOffline(true));
    check();
    const timer = setInterval(check, 30000);
    return () => { live = false; clearInterval(timer); };
  }, []);

  const submit = (e) => {
    e.preventDefault();
    const next = input.trim().toUpperCase();
    if (!next) return;
    onSymbolChange(next);
    setInput('');
    e.currentTarget.querySelector('input')?.blur();
  };

  return (
    <div className="min-h-screen lg:h-screen flex flex-col">
      <header className="bg-bg-deep text-white shrink-0">
        <div className="px-4 lg:px-8 flex flex-wrap items-center gap-x-8">
          <button onClick={() => onChange('stock')} className="flex items-center gap-2.5 h-14 font-bold text-[17px] focus:outline-none focus-visible:underline">
            <img src="/favicon.svg" alt="" className="w-7 h-7" />
            Trading Agent
          </button>

          <nav aria-label="Main" className="flex gap-6 order-last w-full sm:order-none sm:w-auto">
            {NAV.map((item) => (
              <button
                key={item.id}
                onClick={() => onChange(item.id)}
                aria-current={current === item.id ? 'page' : undefined}
                className={cn(
                  'h-11 sm:h-14 border-b-[3px] border-t-[3px] border-t-transparent text-[15px] transition-colors focus:outline-none focus-visible:underline',
                  current === item.id ? 'border-b-accent-gold text-white font-semibold' : 'border-b-transparent text-white/75 hover:text-white',
                )}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <form onSubmit={submit} role="search" className="ml-auto relative w-40 sm:w-64">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-white/60 pointer-events-none" />
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              aria-label="Find a stock by symbol"
              placeholder={`Symbol, now ${symbol}`}
              autoComplete="off"
              spellCheck="false"
              className="w-full h-9 pl-9 pr-3 rounded bg-white/10 text-sm text-white placeholder:text-white/60 focus:outline-none focus:bg-white focus:text-text-primary focus:placeholder:text-text-muted transition-colors"
            />
          </form>
        </div>
      </header>

      {offline && (
        <p role="alert" className="shrink-0 bg-accent-gold px-4 lg:px-8 py-2 text-sm font-medium">
          The backend isn’t answering. Start it on port 8000, then reload this page.
        </p>
      )}

      <main className="flex-1 min-h-0 lg:overflow-auto">{children}</main>
    </div>
  );
}
