// The analysts write for each other: a call in a fixed phrase, code names for
// indicators and the key figures last. This puts their text in reading order.
const CALL = /^[ \t]*[*_#> ]*FINAL TRANSACTION PROPOSAL:?[*_ ]*(BUY|HOLD|SELL)?[*_ .]*$/gim;
const TABLE = /(?:^[ \t]*\|.*\|[ \t]*(?:\n|$)){3,}/gm;
const HEADING = /^(#{1,6})[ \t]+(.+?)[ \t#]*$/;
const NAMES = {
  close_200_sma: '200-day average', close_50_sma: '50-day average', close_10_ema: '10-day average',
  rsi: 'RSI', macd: 'MACD', macds: 'MACD signal', macdh: 'MACD histogram', atr: 'ATR', vwma: 'VWMA', mfi: 'MFI',
  boll: 'Bollinger band', boll_ub: 'Upper Bollinger band', boll_lb: 'Lower Bollinger band',
};
const CODE = new RegExp(`(\`?)\\b(${Object.keys(NAMES).join('|')})\\b\\1`, 'g');

const plain = (text) => text.replace(/[*_`]/g, '').replace(/^(?:\d+|[A-Z])[.)]\s+/, '').trim();

/** { call: 'buy' | 'hold' | 'sell' | null, key: the figures table, body, headings } */
export function readReport(text) {
  let call = null;
  let body = text.replace(/\r/g, '').replace(CALL, (_, word) => { call = word?.toLowerCase() ?? call; return ''; });
  body = body.replace(CODE, (_, tick, name) => NAMES[name]);

  const tables = [...body.matchAll(TABLE)];
  // The prompts ask for a summary table at the end. Any other table belongs where it is.
  const last = tables.at(-1);
  const above = last && body.slice(0, last.index).split('\n').filter((l) => HEADING.test(l)).at(-1);
  const isSummary = last && (body.slice(last.index + last[0].length).replace(/[-\s]/g, '').length < 400 || /summary|key/i.test(above ?? ''));
  const key = isSummary ? last[0].trim() : null;
  if (isSummary) body = body.slice(0, last.index) + body.slice(last.index + last[0].length);

  let lines = body.split('\n').filter((line) => !/^\s*-{3,}\s*$/.test(line));
  const first = lines.findIndex((line) => line.trim());
  if (first >= 0 && /^#\s/.test(lines[first])) lines = lines.slice(first + 1); // the page has its own title
  // "Ticker: AAPL" and the like, above the first heading
  const start = lines.findIndex((line) => HEADING.test(line));
  lines = lines.filter((line, i) => i > start || !/^\s*\*\*[^*]+:\*\*\s*\S.{0,80}$/.test(line));
  // A heading with nothing under it, such as the one the table was taken from
  lines = lines.filter((line, i) => {
    const mine = line.match(HEADING);
    if (!mine) return true;
    const next = lines.slice(i + 1).find((l) => l.trim());
    const after = next?.match(HEADING);
    return next && !(after && after[1].length <= mine[1].length);
  });

  const top = Math.min(...lines.map((line) => line.match(HEADING)?.[1].length ?? 9));
  const headings = [];
  lines = lines.map((line) => {
    const h = line.match(HEADING);
    if (!h) return line;
    const main = h[1].length === top;
    if (main) headings.push(plain(h[2]));
    return `${main ? '###' : '####'} ${plain(h[2])}`;
  });
  return { call, key, body: lines.join('\n').trim(), headings };
}

const COUNT = ['None', 'One', 'Two', 'Three', 'All four'];

/** "Two analysts say hold, one says buy": the calls in one sentence, most common first. */
export function verdict(calls) {
  const made = ['buy', 'hold', 'sell'].map((call) => [call, calls.filter((c) => c === call).length]).filter(([, n]) => n).sort((a, b) => b[1] - a[1]);
  if (!made.length) return null;
  return made.map(([call, n], i) => `${i ? COUNT[n].toLowerCase() : COUNT[n]}${i ? '' : n === 1 ? ' analyst' : n === 4 ? '' : ' analysts'} ${n === 1 ? 'says' : 'say'} ${call}`).join(', ');
}

const NUMBER = /^[~≈<>+\-−]?\s*[$₹€£¥]?\s*[+\-−]?[$₹€£¥]?\d/;
const NOTHING = /^(?:[—–-]|n\/?a)?$/i;
const MOOD = /^(bullish|bearish|neutral|mixed|cautious|positive|negative|unavailable)\b/i;
const short = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 2 });

// ₹16,628,784,824,320 is unreadable at a glance; ₹16.63T isn't.
const tidy = (text) => text.replace(/[*_`]/g, '').replace(/\d{1,3}(?:,\d{2,3}){3,}(?:\.\d+)?/g, (n) => short.format(Number(n.replace(/,/g, '')))).trim();

/** What a summary table's columns hold, worked out from the cells because every
 *  report names them differently. { years: { head, rows } } when there are figures
 *  side by side, otherwise { rows: [{ name, about, value, mood, says }] }. */
export function keyPoints(header, cells) {
  const head = header.map(tidy);
  const rows = cells.map((row) => row.map(tidy));
  const columns = head.map((_, i) => i).slice(1);
  const filled = (i) => rows.map((row) => row[i]).filter((cell) => !NOTHING.test(cell));
  const most = (i, test) => filled(i).length > 0 && filled(i).filter((cell) => test.test(cell)).length >= filled(i).length * 0.6;
  const length = (i) => filled(i).join('').length / (filled(i).length || 1);

  const numbers = columns.filter((i) => most(i, NUMBER) && length(i) < 28);
  if (numbers.length > 1 && numbers.length === columns.length) return { years: { head, rows } };
  const value = numbers.length === 1 ? numbers[0] : undefined;
  const mood = value === undefined ? columns.find((i) => most(i, MOOD) && length(i) < 40) : undefined;
  const text = columns.filter((i) => i !== value && i !== mood);
  let says = text.filter((i) => length(i) > 32);
  if (!says.length) says = text.slice(-1);
  const about = text.filter((i) => !says.includes(i));

  return {
    rows: rows.map((row) => {
      const word = mood !== undefined && row[mood].match(MOOD)?.[0];
      const rest = word && row[mood].slice(word.length).replace(/^[\s/,(:;-]+|\)$/g, '');
      return {
        name: row[0],
        about: about.map((i) => row[i]).filter((cell) => !NOTHING.test(cell)).join(', '),
        value: value === undefined ? null : row[value],
        mood: mood === undefined ? null : { word: word || row[mood] || 'Unclear', rest: rest || '' },
        says: says.map((i) => row[i]).filter((cell) => !NOTHING.test(cell)),
      };
    }),
  };
}
