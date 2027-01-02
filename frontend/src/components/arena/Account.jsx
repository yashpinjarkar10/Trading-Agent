import { useEffect, useRef, useState } from 'react';
import { GoogleLogin, GoogleOAuthProvider } from '@react-oauth/google';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { arenaAPI, errorText, usesGoogle } from '../../services/arena';
import { Btn, NameField, Notice } from './bits';
import { resetSettings } from './settings';

/** { signed_in, email, picture, player, google_client_id }. Without a client id signing in is off and everyone is a guest. */
export const useAccount = () => useQuery({ queryKey: ['arena', 'account'], queryFn: arenaAPI.account, staleTime: 5 * 60_000 }).data;

/** Sign in with Google. A guest keeps their player; a new visitor picks a name. */
export function SignInDialog({ clientId, onDone, onClose }) {
  const ref = useRef(null);
  const client = useQueryClient();
  const again = usesGoogle();
  const guest = Boolean(useAccount()?.player) && !again;
  const [credential, setCredential] = useState(null);
  const [step, setStep] = useState({ status: 'start' });
  const [name, setName] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  useEffect(() => { ref.current?.showModal(); }, []);

  const send = async (token, more) => {
    setBusy(true);
    setError('');
    try {
      const answer = await arenaAPI.google(token, more);
      if (answer.status !== 'signed_in') { setCredential(token); setStep(answer); setBusy(false); return; }
      if (answer.key) resetSettings(); // another player's choices are on their way
      await client.resetQueries({ queryKey: ['arena'] });
      onDone();
    } catch (err) {
      if (err.response?.status === 401) setStep({ status: 'start' }); // Google's answer ran out: ask again
      setError(errorText(err));
      setBusy(false);
    }
  };

  return (
    <dialog ref={ref} onClose={onClose} aria-labelledby="sign-in-title" className="w-[min(26rem,calc(100vw-2rem))] rounded border border-arena-line bg-arena-panel text-arena-text font-sans p-6 backdrop:bg-black/70">
      {step.status === 'start' && (
        <>
          <h2 id="sign-in-title" className="text-xl font-bold">{again ? 'Sign in again' : guest ? 'Save your player' : 'Sign in'}</h2>
          <p className="mt-1 text-arena-muted">{again ? 'You were signed out. Use the same Google account to carry on.' : guest ? 'Keep your name, rating and battles, and play on any device.' : 'Get your player back, or make a new one.'} Others only see your player name, never your email.</p>
          {/* Google draws a white box around its button on dark pages unless this part is light. */}
          <div className="mt-5 min-h-[44px] flex justify-center" style={{ colorScheme: 'light' }} aria-busy={busy}>
            {busy ? <p role="status" className="text-arena-muted leading-[44px]">Signing you in</p> : (
              <GoogleOAuthProvider clientId={clientId} onScriptLoadError={() => setError('Google’s button couldn’t load. Check your connection or ad blocker, then try again.')}>
                <GoogleLogin theme="filled_blue" size="large" width="300" text="continue_with" onSuccess={(r) => send(r.credential)} onError={() => setError('Google didn’t finish the sign-in. Try again.')} />
              </GoogleOAuthProvider>
            )}
          </div>
          <div className="mt-3"><Notice>{error}</Notice></div>
          <div className="mt-5 flex justify-end"><Btn look="quiet" onClick={() => ref.current.close()}>Not now</Btn></div>
        </>
      )}

      {step.status === 'name_needed' && (
        <form onSubmit={(e) => { e.preventDefault(); send(credential, { name }); }}>
          <h2 id="sign-in-title" className="text-xl font-bold">Choose your name</h2>
          <p className="mt-1 text-arena-muted">Everyone sees it on the leaderboard.</p>
          <NameField value={name} onChange={setName} />
          <div className="mt-3"><Notice>{error}</Notice></div>
          <div className="mt-5 flex justify-end gap-2">
            <Btn look="quiet" onClick={() => ref.current.close()}>Cancel</Btn>
            <Btn look="primary" type="submit" disabled={busy || name.trim().length < 3}>Create player</Btn>
          </div>
        </form>
      )}

      {step.status === 'other_player' && (
        <>
          <h2 id="sign-in-title" className="text-xl font-bold">You already have a player</h2>
          <p className="mt-1 text-arena-muted">This Google account plays as <b className="text-arena-text">{step.name}</b>. If you switch, the battles you played here as <b className="text-arena-text">{step.guest}</b> stay behind and you can’t get back to them.</p>
          <div className="mt-3"><Notice>{error}</Notice></div>
          <div className="mt-5 flex flex-wrap justify-end gap-2">
            <Btn look="quiet" onClick={() => ref.current.close()}>Stay as {step.guest}</Btn>
            <Btn look="primary" disabled={busy} onClick={() => send(credential, { switch: true })}>Switch to {step.name}</Btn>
          </div>
        </>
      )}
    </dialog>
  );
}

export function useSignOut() {
  const client = useQueryClient();
  const [error, setError] = useState('');
  const signOut = async () => {
    setError('');
    try {
      await arenaAPI.signOut();
      resetSettings();
      await client.resetQueries({ queryKey: ['arena'] });
      return true;
    } catch (err) { setError(errorText(err)); return false; }
  };
  return [signOut, error];
}

/** At the end of My record: how this player is kept, and the way in or out. */
export function AccountLine({ signIn }) {
  const account = useAccount();
  const [signOut, error] = useSignOut();
  if (!account) return null;
  if (account.signed_in) return <><Btn onClick={signOut}>Sign out</Btn><p className="text-sm text-arena-muted break-words min-w-0">Signed in{account.email && ` as ${account.email}`}. Only you see this.</p><Notice>{error}</Notice></>;
  return <>{account.google_client_id && <Btn onClick={signIn}>Sign in to save it</Btn>}<p className="text-sm text-arena-muted">You’re a guest. Your record is tied to this browser, and clearing its data starts you over.</p></>;
}
