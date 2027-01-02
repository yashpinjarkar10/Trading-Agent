import api from './api';
import { load, save } from '../utils/storage';

// The key says who the player is on this browser. For a guest it is the only proof there is.
const KEY = 'trading_agent_arena_key';
let key = null; // kept here too, for browsers that block storage
export const getKey = () => key ?? load(KEY, null);
const setKey = (next) => { key = next; save(KEY, next); };
const auth = () => (getKey() ? { headers: { Authorization: `Bearer ${getKey()}` } } : {});
const get = async (path, params) => (await api.get(`/api/arena/${path}`, { ...auth(), params })).data;
const post = async (path, body = {}) => (await api.post(`/api/arena/${path}`, body, { ...auth(), timeout: 30_000 })).data;

export const arenaAPI = {
  markets: () => get('markets'),
  lobby: () => get('lobby'),
  leaderboard: (period) => get('leaderboard', { period }),
  join: async (name) => {
    const player = await post('players', { name });
    setKey(player.key);
    return player;
  },
  account: () => get('account'),
  /** See `sign_in` in the backend's store.py for the answers. `more`: name or switch */
  google: async (credential, more) => {
    const answer = await post('account/google', { credential, ...more });
    if (answer.key) setKey(answer.key);
    return answer;
  },
  signOut: async () => { await post('account/sign-out'); setKey(null); },
  rename: (name) => post('players/me', { name }),
  settings: (change) => post('players/me/settings', change),
  start: async (body) => (await post('battles', body)).id,
  battle: (id) => get(`battles/${id}`),
  /** action: step, order, modify, close or give-up */
  move: (id, action, body) => post(`battles/${id}/${action}`, body),
};

export function errorText(err, fallback = 'That didn’t work. Try again in a moment.') {
  if (err?.stale) return 'The chart had moved on. Look at the new candles, then try again.';
  if (!err?.response) return 'The server isn’t answering. Check your connection and try again.';
  const detail = err.response.data?.detail;
  return typeof detail === 'string' ? detail : fallback;
}
