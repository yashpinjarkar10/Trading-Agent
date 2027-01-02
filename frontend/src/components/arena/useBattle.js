import { useCallback, useEffect, useRef, useState } from 'react';
import { arenaAPI, errorText } from '../../services/arena';

export const SPEEDS = [1, 2, 4, 8]; // candles a second

/** Talks to the server one move at a time, and plays the candles. */
export default function useBattle(first) {
  const [battle, setBattle] = useState(first);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(2);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const cursor = useRef(first.cursor);
  const queue = useRef(Promise.resolve());
  const alive = useRef(true);
  const over = useRef(Boolean(first.result));
  const waiting = useRef(new Set());
  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);

  const send = useCallback((action, body = {}) => {
    const run = async () => {
      if (!alive.current || over.current) return null;
      const r = await arenaAPI.move(first.id, action, { after: cursor.current, ...body });
      cursor.current = Math.max(cursor.current, r.cursor);
      over.current = Boolean(r.result);
      if (alive.current) setBattle((b) => ({
        ...b, cursor: r.cursor, bars: r.bars.length ? [...b.bars, ...r.bars] : b.bars, result: r.result,
        you: { ...r.you, curve: grow(b.you.curve, r.bars.length, r.you.equity) },
        ai: { ...r.ai, curve: grow(b.ai.curve, r.bars.length, r.ai.equity) },
      }));
      if (r.stale && action !== 'step') throw Object.assign(new Error('stale'), { stale: true });
      return r;
    };
    const answer = queue.current.then(run);
    queue.current = answer.catch(() => {});
    return answer;
  }, [first.id]);

  const fail = (err) => { setPlaying(false); setError(errorText(err)); };

  /** A move the player asked for. Resolves to true when it worked. */
  const act = useCallback(async (action, body) => {
    // A held key or a double tap must not pile up moves.
    if (action !== 'modify' && waiting.current.has(action)) return false;
    waiting.current.add(action);
    setBusy(true);
    setError('');
    try { await send(action, body); return true; } catch (err) { fail(err); return false; } finally { waiting.current.delete(action); setBusy(false); }
  }, [send]);

  useEffect(() => {
    if (!playing) return;
    let timer;
    let stop = false;
    const beat = Math.max(1000 / speed, 250);
    const loop = async () => {
      const began = Date.now();
      try {
        const r = await send('step', { count: Math.max(1, Math.round((speed * beat) / 1000)) });
        if (!r || r.result) return setPlaying(false);
      } catch (err) { return fail(err); }
      if (!stop) timer = setTimeout(loop, Math.max(0, beat - (Date.now() - began)));
    };
    timer = setTimeout(loop, 120);
    return () => { stop = true; clearTimeout(timer); };
  }, [playing, speed, send]);

  // Nobody is watching, so don't play on.
  useEffect(() => {
    const onHide = () => document.hidden && setPlaying(false);
    document.addEventListener('visibilitychange', onHide);
    return () => document.removeEventListener('visibilitychange', onHide);
  }, []);

  return { battle, playing, setPlaying, speed, setSpeed, error, setError, busy, act };
}

function grow(curve, added, equity) {
  if (!added) return [...curve.slice(0, -1), equity];
  return [...curve, ...Array(added).fill(equity)];
}
