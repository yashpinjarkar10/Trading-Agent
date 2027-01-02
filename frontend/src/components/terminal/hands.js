// What each check of the AI does with its hand on the chart. Every shape comes
// from the same candles and the same sums as backend/app/arena/bot.py.
const [H, L, C, V] = [2, 3, 4, 5];

const averages = (values, n) => { let last = values[0]; return values.map((v, i) => { if (i) last += ((v - last) * 2) / (n + 1); return last; }); };

/** The numbers behind the shapes, worked out once a candle. */
export function measure(bars) {
  const close = bars.map((b) => b[C]);
  const end = bars.length - 1;
  const [e12, e26] = [averages(close, 12), averages(close, 26)];
  const line = close.map((_, i) => e12[i] - e26[i]).slice(-13);
  const signal = averages(line, 9);
  const range = (from) => Array.from({ length: end - Math.max(from, 0) + 1 }, (_, i) => Math.max(from, 0) + i);
  const before = range(end - 50).slice(0, -1);
  const usual = range(end - 20).slice(0, -1);
  return {
    bars, end, range, fast: averages(close, 21), slow: averages(close, 55), macd: line.map((v, i) => v - signal[i]),
    top: before.reduce((a, i) => (bars[i][H] > bars[a][H] ? i : a), before[0]), low: before.reduce((a, i) => (bars[i][L] < bars[a][L] ? i : a), before[0]),
    usual: usual.reduce((sum, i) => sum + bars[i][V], 0) / (usual.length || 1),
  };
}

const UP = '#22ab94';
const DOWN = '#f7525f';
const poly = (g, points) => { g.beginPath(); points.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke(); };
/** The part of a line drawn so far, and the point where the hand is. */
export function along(points, p) {
  const at = Math.max(0, Math.min(1, p)) * (points.length - 1);
  const i = Math.min(Math.floor(at), points.length - 2);
  const [a, b] = [points[i], points[i + 1]];
  const tip = [a[0] + (b[0] - a[0]) * (at - i), a[1] + (b[1] - a[1]) * (at - i)];
  return { tip, done: [...points.slice(0, i + 1), tip] };
}

/**
 * For each check: `path`, where the hand goes, and `draw(g, p)`, what it has
 * drawn at p (0 to 1). `c` turns candles and prices into pixels.
 */
export const MOVES = {
  // Traces EMA 21, with EMA 55 beside it
  trend(m, c, color) {
    const at = m.range(m.end - 40);
    const [fast, slow] = [m.fast, m.slow].map((e) => at.map((i) => [c.x(i), c.y(e[i])]));
    return { path: fast, draw(g, p) {
      const [a, b] = [along(fast, p).done, along(slow, p).done];
      g.fillStyle = m.fast[m.end] > m.slow[m.end] ? UP : DOWN;
      g.save(); g.globalAlpha *= 0.16; g.beginPath(); [...a, ...[...b].reverse()].forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.fill(); g.restore();
      g.strokeStyle = color; g.lineWidth = 2; poly(g, a); g.strokeStyle = '#b388ff'; g.lineWidth = 1.5; poly(g, b);
    } };
  },
  // RSI weighs up moves against down moves: it walks the last 14 closes
  momentum(m, c) {
    const at = m.range(m.end - 14);
    const path = at.map((i) => [c.x(i), c.y(m.bars[i][C])]);
    return { path, draw(g, p) {
      const { done } = along(path, p);
      g.lineWidth = 2.5; g.lineCap = 'round';
      for (let i = 1; i < done.length; i += 1) { g.strokeStyle = done[i][1] <= done[i - 1][1] ? UP : DOWN; poly(g, [done[i - 1], done[i]]); }
    } };
  },
  // Builds the MACD bars under the newest candles
  swing(m, c) {
    const at = m.range(m.end - 12);
    const most = Math.max(...m.macd.map(Math.abs)) || 1;
    const base = c.h * 0.84;
    const tall = Math.min(c.h * 0.11, 34);
    const path = at.map((i, k) => [c.x(i), base - (m.macd[k] / most) * tall]);
    const wide = Math.max(2, Math.abs(c.x(m.end) - c.x(m.end - 1)) * 0.62);
    return { path, draw(g, p) {
      g.strokeStyle = '#ffffff40'; g.lineWidth = 1; poly(g, [[path[0][0] - wide, base], [path[path.length - 1][0] + wide, base]]);
      path.forEach(([x, y], k) => { const grown = Math.max(0, Math.min(1, p * path.length - k)); if (!grown) return; g.fillStyle = m.macd[k] >= 0 ? UP : DOWN; g.fillRect(x - wide / 2, base, wide, (y - base) * grown || 1); });
    } };
  },
  // Counts up the last 20 volumes, draws their average, then holds the newest against it
  volume(m, c, color) {
    const at = m.range(m.end - 20);
    const most = Math.max(...at.map((i) => m.bars[i][V])) || 1;
    const tall = c.h * 0.2;
    const top = (v) => c.h - 2 - (v / most) * tall;
    const wide = Math.max(2, Math.abs(c.x(m.end) - c.x(m.end - 1)) * 0.62);
    const path = at.map((i) => [c.x(i), top(m.bars[i][V])]);
    return { path, draw(g, p) {
      path.forEach(([x, y], k) => { const grown = Math.max(0, Math.min(1, p * path.length - k)); if (!grown) return; g.save(); g.globalAlpha *= k === path.length - 1 ? 1 : 0.4; g.fillStyle = color; g.fillRect(x - wide / 2, c.h, wide, (y - c.h) * grown); g.restore(); });
      g.strokeStyle = '#ffffffb0'; g.lineWidth = 1; g.setLineDash([4, 3]); poly(g, [[path[0][0], top(m.usual)], [along(path, p).tip[0], top(m.usual)]]); g.setLineDash([]);
    } };
  },
  // Pulls a line from the 50-candle high to now, then from the low
  levels(m, c, color) {
    const now = c.x(m.end);
    const [top, low] = [[m.top, H], [m.low, L]].map(([i, k]) => [[c.x(i), c.y(m.bars[i][k])], [Math.min(now + 26, c.w - 4), c.y(m.bars[i][k])]]);
    return { path: [...top, ...low], draw(g, p) {
      g.strokeStyle = color; g.fillStyle = color; g.lineWidth = 2;
      [[top, p * 3], [low, p * 3 - 2]].forEach(([line, q]) => { if (q <= 0) return; poly(g, along(line, q).done); g.beginPath(); g.arc(line[0][0], line[0][1], 3.5, 0, 7); g.fill(); });
    } };
  },
  // Draws a box round the last two candles
  candle(m, c, color) {
    const two = [m.bars[m.end - 1], m.bars[m.end]];
    const gap = Math.max(5, Math.abs(c.x(m.end) - c.x(m.end - 1)));
    const from = [c.x(m.end - 1) - gap * 0.8, c.y(Math.max(...two.map((b) => b[H]))) - 6];
    const to = [c.x(m.end) + gap * 0.8, c.y(Math.min(...two.map((b) => b[L]))) + 6];
    return { path: [from, to], draw(g, p) {
      const [x, y] = along([from, to], p).tip;
      g.strokeStyle = color; g.lineWidth = 1.5; g.fillStyle = `${color}26`; g.beginPath(); g.rect(from[0], from[1], x - from[0], y - from[1]); g.fill(); g.stroke();
    } };
  },
  // The order itself: from the entry out to the target, with the stop on the other side
  order(m, c, color, order) {
    const entry = order?.entry ?? order?.price ?? m.bars[m.end][C];
    const from = [c.x(m.end), c.y(entry)];
    if (!order?.tp) return { path: [[from[0], from[1] - 1], from], draw(g, p) { g.strokeStyle = color; g.lineWidth = 2; g.beginPath(); g.arc(from[0], from[1], 4 + p * 8, 0, 7); g.stroke(); } };
    const to = [Math.min(from[0] + c.w * 0.16, c.w - 8), c.y(order.tp)];
    const stop = c.y(order.sl);
    return { path: [from, to], draw(g, p) {
      const [x, y] = along([from, to], p).tip;
      g.fillStyle = `${UP}40`; g.fillRect(from[0], from[1], x - from[0], y - from[1]); g.fillStyle = `${DOWN}40`; g.fillRect(from[0], from[1], x - from[0], (stop - from[1]) * p);
      g.strokeStyle = color; g.lineWidth = 2; poly(g, [from, [x, from[1]]]);
    } };
  },
};
