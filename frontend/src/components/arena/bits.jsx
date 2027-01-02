import { useEffect, useRef, useState } from 'react';
import { arenaAPI, errorText } from '../../services/arena';
import { cn } from '../../utils/cn';

export const pct = (n) => (n == null ? '–' : `${n > 0 ? '+' : n < 0 ? '−' : ''}${Math.abs(n).toFixed(2)}%`);
export const money = (n) => `${n < 0 ? '−' : ''}$${Math.abs(n).toLocaleString('en-US', { maximumFractionDigits: 0 })}`;
export const signed = (n) => `${n > 0 ? '+' : n < 0 ? '−' : ''}${Math.abs(n)}`;
export const tone = (n) => (n > 0.004 ? 'text-arena-up' : n < -0.004 ? 'text-arena-down' : 'text-arena-text');
export const RESULT = { you: 'Human won', ai: 'AI won', draw: 'Draw', none: 'Not counted' };
export const SIZES = { '5m': '5 minutes', '15m': '15 minutes', '1h': '1 hour', '1d': '1 day' };

const looks = {
  primary: 'bg-[#2962ff] text-white font-bold hover:bg-[#1e53e5]',
  play: 'h-14 px-12 bg-[#2962ff] text-white text-xl font-bold hover:bg-[#1e53e5] active:scale-[0.985]',
  plain: 'border border-arena-line bg-arena-raised text-arena-text hover:border-arena-muted',
  quiet: 'text-arena-muted hover:text-arena-text hover:bg-arena-raised',
  up: 'bg-arena-up text-arena font-bold hover:brightness-110',
  buy: 'bg-[#2962ff] text-white font-bold hover:bg-[#1e53e5]',
  down: 'bg-arena-down text-arena font-bold hover:brightness-110',
};
export function Btn({ look = 'plain', className, ...props }) {
  return (
    <button
      type="button"
      className={cn('inline-flex items-center justify-center gap-2 h-11 px-4 rounded text-[15px] whitespace-nowrap transition-colors arena-focus disabled:opacity-40 disabled:pointer-events-none', looks[look], className)}
      {...props}
    />
  );
}

/** A row of choices where one is on. */
export function Choices({ label, value, onChange, options, className }) {
  return (
    <div role="group" aria-label={label} className={cn('flex rounded border border-arena-line overflow-hidden', className)}>
      {options.map(([id, text]) => (
        <button
          key={id} type="button" aria-pressed={value === id} onClick={() => onChange(id)}
          className={cn('flex-1 min-h-10 px-3 text-sm whitespace-nowrap arena-focus -outline-offset-2 transition-colors', value === id ? 'bg-arena-text text-arena font-semibold' : 'text-arena-muted hover:text-arena-text hover:bg-arena-raised')}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

export function Notice({ children, retry }) {
  if (!children) return null;
  return (
    <p role="alert" className="border-l-4 border-arena-you bg-arena-raised px-3 py-2 text-[15px]">
      {children} {retry && <button type="button" onClick={retry} className="underline underline-offset-2 font-semibold arena-focus">Try again</button>}
    </p>
  );
}

export const NameField = ({ value, onChange }) => (
  <>
    <label className="block mt-4 text-sm font-semibold" htmlFor="player-name">Name</label>
    <input
      id="player-name" autoFocus required minLength={3} maxLength={20} value={value} onChange={(e) => onChange(e.target.value)} autoComplete="off"
      className="mt-1 w-full h-11 px-3 rounded border border-arena-line bg-arena text-base text-arena-text arena-focus"
    />
  </>
);

/** Asked once, just before the first battle. `signIn`: the way in for someone who already has a player. */
export function NameDialog({ onDone, onClose, current, signIn }) {
  const ref = useRef(null);
  const [name, setName] = useState(current || '');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  useEffect(() => { ref.current?.showModal(); }, []);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError('');
    try {
      await (current ? arenaAPI.rename(name) : arenaAPI.join(name));
      onDone();
    } catch (err) {
      setError(errorText(err));
      setBusy(false);
    }
  };

  return (
    <dialog ref={ref} onClose={onClose} aria-labelledby="name-title" className="w-[min(26rem,calc(100vw-2rem))] rounded border border-arena-line bg-arena-panel text-arena-text p-6 backdrop:bg-black/70">
      <form onSubmit={submit}>
        <h2 id="name-title" className="text-xl font-bold">{current ? 'Change your name' : 'Choose your name'}</h2>
        <p className="mt-1 text-arena-muted">Everyone sees it on the leaderboard.{!current && ' No sign-up. Your record stays in this browser.'}</p>
        <NameField value={name} onChange={setName} />
        <div className="mt-3"><Notice>{error}</Notice></div>
        <div className="mt-5 flex justify-end gap-2">
          <Btn look="quiet" onClick={() => ref.current.close()}>Cancel</Btn>
          <Btn look="primary" type="submit" disabled={busy || name.trim().length < 3}>{current ? 'Save' : 'Play as guest'}</Btn>
        </div>
        {signIn && <p className="mt-5 pt-4 border-t text-arena-muted">Played before? <button type="button" onClick={signIn} className="font-semibold text-arena-text underline underline-offset-4 arena-focus rounded-sm">Sign in with Google</button></p>}
      </form>
    </dialog>
  );
}
