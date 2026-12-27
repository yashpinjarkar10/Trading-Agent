import { useEffect, useState } from 'react';
import { healthAPI } from '../../services/api';
import { cn } from '../../utils/cn';

const NAV = [
  { id: 'stock', label: 'Stock' },
  { id: 'reports', label: 'Reports' },
  { id: 'events', label: 'World events' },
];

export default function AppShell({ current, onChange, children }) {
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let live = true;
    const check = () => healthAPI.check().then(() => live && setOffline(false), () => live && setOffline(true));
    check();
    const timer = setInterval(check, 30000);
    return () => { live = false; clearInterval(timer); };
  }, []);

  return (
    <div className="min-h-screen lg:h-screen flex flex-col">
      <header className="bg-bg-deep text-white shrink-0">
        <div className="px-4 lg:px-8 flex flex-wrap items-center gap-x-4 sm:gap-x-8">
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

        </div>
      </header>

      {offline && (
        <p role="alert" className="shrink-0 bg-accent-gold px-4 lg:px-8 py-2 text-sm font-medium">
          {import.meta.env.DEV ? 'The backend isn’t answering. Start it on port 8000, then reload this page.' : 'The server isn’t answering. It may be waking up; this clears by itself.'}
        </p>
      )}

      <main className="flex-1 min-h-0 lg:overflow-auto">{children}</main>
    </div>
  );
}
