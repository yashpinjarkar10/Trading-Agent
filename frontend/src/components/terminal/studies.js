/**
 * Indicators from lightweight-charts-indicators. The list is written to
 * public/indicators before the site starts; the code of each one loads when
 * it is added.
 */
const files = {};
function read(name) {
  files[name] ||= fetch(`/indicators/${name}.json`).then((r) => { if (!r.ok) throw new Error(`indicators ${r.status}`); return r.json(); });
  files[name].catch(() => { delete files[name]; });
  return files[name];
}

export const GROUP_NAMES = { s: 'Built-in', c: 'Community', p: 'Candlestick patterns' };
export const VOLUME = { id: 'volume', name: 'Volume', short: 'Vol', category: 'Volume', group: 's' };
/** [{ id, name, short, category, group, file }] */
export const studyList = async () => [VOLUME, ...(await read('list')).map(([id, name, short, category, group, file]) => ({ id, name, short, category, group: category === 'Candlestick Patterns' ? 'p' : group, file }))];

export async function loadStudy(id) {
  const row = (await studyList()).find((s) => s.id === id);
  if (!row) throw new Error(`no indicator ${id}`);
  const [defs, { loadIndicator }] = await Promise.all([read(row.file), import('lightweight-charts-indicators/loader')]);
  const code = await loadIndicator(id);
  if (!code) throw new Error(`no code for ${id}`);
  return { ...defs[id], calculate: code.calculate };
}

/** What people look for first, in TradingView's usual order. */
export const POPULAR = ['volume', 'ema', 'sma', 'vwap', 'rsi', 'macd', 'bb', 'supertrend', 'stoch', 'atr', 'ichimoku', 'parabolic-sar', 'ma-ribbon', 'zigzag', 'pivot-points-high-low', 'obv', 'dmi', 'donchian'];
