import { COLORS } from '../arena/chartKit';

export const CHECKS = { trend: ['Trend', '#5b8cff'], momentum: ['Momentum', '#c792ea'], swing: ['Swing', '#4dd0e1'], volume: ['Volume', '#ffd54f'], levels: ['Levels', '#ff8a65'], candle: ['Candle', '#aed581'] };
export const VOTE = { 1: ['Buy', 'text-arena-up'], 0: ['–', 'text-arena-muted'], [-1]: ['Sell', 'text-arena-down'] };
export const ACT = { wait: 'Waiting', hold: 'Holding', close: 'Closing', buy: 'Buying', sell: 'Selling', out: 'Knocked out', target: 'Target hit' };

/** What the AI is thinking, or how it ended: it stops thinking once it is out. */
export const mindOf = ({ status, mind }, rules) => (status === 'active' ? mind : {
  ...mind, checks: mind?.checks || [], score: mind?.score || 0, needed: mind?.needed || 3, act: status,
  says: status === 'out' ? `Hit the ${rules.max_loss}% max loss. Finish ${rules.min_profit}% up with ${rules.min_trades} trades and you win.` : `Made ${rules.target}% first.`,
});
/** Its work on this candle, line by line. All of it is real. */
export const workOf = (mind) => (mind ? [
  ...mind.checks.map((c) => ({ id: c.id, tag: CHECKS[c.id][0], color: CHECKS[c.id][1], text: c.says })),
  { tag: 'Count', color: '#ffb04a', text: `${mind.checks.filter((c) => c.vote > 0).length} buy, ${mind.checks.filter((c) => c.vote < 0).length} sell, needs ${mind.needed} ahead` },
  { tag: 'Decide', color: '#ffb04a', text: mind.says },
] : []);

export const aiLevels = (ai) => (ai.position ? [
  { id: 'price', value: ai.position.entry, text: ai.position.side === 'buy' ? 'AI bought' : 'AI sold', color: COLORS.ai, solid: true },
  { id: 'sl', value: ai.position.sl, text: 'Stop', color: COLORS.down }, { id: 'tp', value: ai.position.tp, text: 'Target', color: COLORS.up },
].filter((l) => l.value) : []);
