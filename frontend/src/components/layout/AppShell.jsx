import { Suspense, lazy, useEffect, useState } from 'react';
import { healthAPI } from '../../services/api';
import { cn } from '../../utils/cn';

// Brings the portraits with it, so the page doesn't wait for it.
const AccountMenu = lazy(() => import('./AccountMenu'));

const NAV = [
  { id: 'stock', label: 'Markets' },
  { id: 'reports', label: 'Research' },
  { id: 'events', label: 'World events' },
  { id: 'challenge', label: 'Battle' },
];

export default function AppShell({ current, onChange, children }) {
  const [offline, setOffline] = useState(false);
  const [longOutage, setLongOutage] = useState(false);

  useEffect(() => {
    let live = true;
    let timer;
    let downSince = 0;
    // Only while the tab is on screen, and rarely once it works, so an open tab
    // doesn't keep a free server awake.
    const check = async () => {
      clearTimeout(timer);
      if (document.hidden) return;
      const ok = await healthAPI.check().then(() => true, () => false);
      if (!live) return;
      downSince = ok ? 0 : downSince || Date.now();
      setOffline(!ok);
      setLongOutage(!ok && Date.now() - downSince > 2 * 60_000);
      clearTimeout(timer);
      timer = setTimeout(check, ok ? 5 * 60_000 : 10_000);
    };
    check();
    document.addEventListener('visibilitychange', check);
    return () => { live = false; clearTimeout(timer); document.removeEventListener('visibilitychange', check); };
  }, []);

  return (
    <div className="min-h-screen lg:h-screen flex flex-col">
      <header className="bg-bg text-white shrink-0 border-b">
        <div className="px-4 lg:px-8 flex flex-wrap items-center gap-x-4 sm:gap-x-8">
          <button onClick={() => onChange('stock')} className="flex items-center gap-2.5 h-14 font-bold text-[17px] focus:outline-none focus-visible:underline">
            <img src="/favicon.svg" alt="" className="w-7 h-7" />
            Trading Agent
          </button>

          <nav aria-label="Main" className="flex gap-5 sm:gap-6 order-last w-full overflow-x-auto sm:order-none sm:w-auto">
            {NAV.map((item) => (
              <button
                key={item.id}
                onClick={() => onChange(item.id)}
                aria-current={current === item.id ? 'page' : undefined}
                className={cn(
                  'shrink-0 whitespace-nowrap h-11 sm:h-14 border-b-[3px] border-t-[3px] border-t-transparent text-[15px] transition-colors focus:outline-none focus-visible:underline',
                  current === item.id ? 'border-b-accent text-white font-semibold' : 'border-b-transparent text-white/75 hover:text-white',
                )}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <div className="ml-auto"><Suspense fallback={null}><AccountMenu go={onChange} /></Suspense></div>
        </div>
      </header>

      {offline && (
        <p role="alert" className="shrink-0 bg-accent-gold text-[#20131c] px-4 lg:px-8 py-2 text-sm font-medium">
          {import.meta.env.DEV
            ? 'The backend isn’t answering. Start it on port 8000, then reload this page.'
            : longOutage
              ? 'The server is down right now, so prices and reports won’t load. Please come back later.'
              : 'Connecting to the server. After a quiet period this can take a minute or two.'}
        </p>
      )}

      <main className="flex-1 min-h-0 lg:overflow-auto">{children}</main>
    </div>
  );
}
