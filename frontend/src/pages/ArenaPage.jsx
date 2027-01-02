import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { arenaAPI, errorText, getKey, usesGoogle } from '../services/arena';
import { cn } from '../utils/cn';
import { SignInDialog, useAccount } from '../components/arena/Account';
import BattleResult from '../components/arena/BattleResult';
import { Leaderboard, Profile, Skeleton } from '../components/arena/Boards';
import Lobby from '../components/arena/Lobby';
import NewBattle from '../components/arena/NewBattle';
import { Btn, NameDialog, Notice } from '../components/arena/bits';
import { loadSettings, saveSettings } from '../components/arena/settings';

const Terminal = lazy(() => import('../components/terminal/Terminal'));
const TABS = [['', 'Play'], ['leaderboard', 'Leaderboard'], ['me', 'My record']];

/** Battle. `path` is what follows #challenge/: a tab, "new" or a battle's id. */
export default function ArenaPage({ path, go }) {
  const client = useQueryClient();
  const lobby = useQuery({ queryKey: ['arena', 'lobby'], queryFn: async () => { const data = await arenaAPI.lobby(); loadSettings(data.me?.settings); return data; }, refetchInterval: 30_000 });
  const [waiting, setWaiting] = useState(null); // the battle to start once a name is chosen
  const account = useAccount();
  const [signing, setSigning] = useState(null); // open: what to do once signed in
  const signIn = account?.google_client_id && !account.signed_in ? () => setSigning(() => () => {}) : null;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const me = lobby.data?.me;
  const isTab = TABS.some(([id]) => id === path);
  const top = useRef(null);
  useEffect(() => { top.current?.scrollIntoView(); setError(''); }, [path]);

  // The top bar must not go on showing someone the server no longer knows.
  const forgotten = Boolean(lobby.data && !me && account?.player);
  useEffect(() => { if (forgotten) client.invalidateQueries({ queryKey: ['arena', 'account'] }); }, [forgotten, client]);

  const askWho = (body) => {
    if (usesGoogle() && account?.google_client_id) setSigning(() => () => begin(body));
    else setWaiting(body);
  };
  const begin = async (body) => {
    setBusy(true);
    setError('');
    try {
      go(await arenaAPI.start(body));
      client.invalidateQueries({ queryKey: ['arena', 'lobby'] });
    } catch (err) {
      if (err.response?.status === 401) { client.invalidateQueries({ queryKey: ['arena', 'account'] }); askWho(body); }
      else setError(errorText(err));
    } finally { setBusy(false); }
  };
  const start = (body) => (getKey() ? begin(body) : askWho(body));

  return (
    <div className="arena min-h-[calc(100vh-6.25rem)] sm:min-h-[calc(100vh-3.5rem)]" ref={top}>
      {isTab && (
        <nav aria-label="Battle" className="px-4 lg:px-8 border-b flex gap-6">
          {TABS.map(([id, label]) => <button key={id} type="button" aria-current={path === id ? 'page' : undefined} onClick={() => go(id)} className={cn('h-12 border-b-2 -mb-px text-[15px] transition-colors font-sans arena-focus -outline-offset-2 px-1 -mx-1', path === id ? 'border-arena-you font-semibold' : 'border-transparent text-arena-muted hover:text-arena-text')}>{label}</button>)}
        </nav>
      )}
      {lobby.isPending && getKey() && !isTab ? <div className="p-4"><Skeleton rows={6} /></div>
        : path === 'leaderboard' ? <Leaderboard me={me} season={lobby.data?.season} go={go} />
        : path === 'new' ? <NewBattle start={start} busy={busy} error={error} />
          : !isTab ? <Battle key={path} id={path} go={go} save={signIn} />
            : lobby.error && !lobby.data ? <div className="p-6"><Notice retry={lobby.refetch}>{errorText(lobby.error)}</Notice></div>
              : !lobby.data ? <div className="p-6 max-w-5xl mx-auto"><Skeleton /></div>
                : path === 'me' ? <Profile me={me} go={go} reload={() => client.invalidateQueries({ queryKey: ['arena'] })} signIn={signIn} />
                  : <Lobby data={lobby.data} start={start} busy={busy} error={error} go={go} />}

      {waiting && (
        <NameDialog
          onClose={() => setWaiting(null)}
          onDone={() => { setWaiting(null); saveSettings(); client.invalidateQueries({ queryKey: ['arena', 'account'] }); begin(waiting); }}
          signIn={signIn && (() => { setSigning(() => () => begin(waiting)); setWaiting(null); })}
        />
      )}
      {signing && <SignInDialog clientId={account?.google_client_id} onClose={() => setSigning(null)} onDone={() => { setSigning(null); signing(); }} />}
    </div>
  );
}

function Battle({ id, go, save }) {
  const client = useQueryClient();
  // Loaded once: from then on the battle room keeps itself up to date.
  const { data, error, refetch } = useQuery({ queryKey: ['arena', 'battle', id], queryFn: () => arenaAPI.battle(id), staleTime: Infinity, gcTime: 0, retry: (n, err) => n < 3 && !(err.response?.status < 500) });
  const finish = useCallback(() => {
    client.invalidateQueries({ queryKey: ['arena', 'lobby'] });
    client.invalidateQueries({ queryKey: ['arena', 'board'] });
    refetch();
  }, [client, refetch]);
  if (error && !data) return <div className="max-w-xl mx-auto p-6 space-y-4"><Notice retry={error.response ? undefined : refetch}>{errorText(error)}</Notice><Btn onClick={() => go('')}>All battles</Btn></div>;
  if (!data) return <div className="p-4"><Skeleton rows={6} /></div>;
  return data.result ? <BattleResult battle={data} again={() => go('')} home={() => go('')} save={save} /> : <Suspense fallback={<div className="p-4"><Skeleton rows={6} /></div>}><Terminal first={data} onFinish={finish} failed={Boolean(error)} leave={() => go('')} /></Suspense>;
}
