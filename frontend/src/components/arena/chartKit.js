/** Everything the battle charts need beyond Lightweight Charts itself: theme, time labels, candle sizes and the trade layer. */

export const BASE_TIME = 978_307_200; // day 1, same as backend/app/arena/market.py
const DAY = 86_400;
export const COLORS = { up: '#22ab94', down: '#f7525f', you: '#5b8cff', ai: '#ffb04a', text: '#9a9a9a', line: '#333333', grid: '#1c1c1c' };
const FONT = "-apple-system, BlinkMacSystemFont, 'Trebuchet MS', Roboto, Ubuntu, sans-serif";

const cross = { color: '#6b6b6b', width: 1, style: 3, labelBackgroundColor: '#333333' };
export const THEME = {
  autoSize: true,
  layout: {
    background: { color: 'transparent' }, textColor: COLORS.text, fontFamily: FONT, fontSize: 11,
    attributionLogo: false, // credited in the lobby instead: the logo sits where the phone's drawing button goes
    panes: { separatorColor: COLORS.line, separatorHoverColor: '#33333399' },
  },
  grid: { horzLines: { color: COLORS.grid }, vertLines: { color: COLORS.grid } },
  crosshair: { mode: 0, horzLine: cross, vertLine: cross },
  rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.14, bottom: 0.1 } },
  timeScale: { borderColor: COLORS.line, timeVisible: true, rightOffset: 9, minBarSpacing: 1.5 },
  handleScroll: { vertTouchDrag: false }, // a finger moving up or down scrolls the page
};
export const CANDLES = { upColor: COLORS.up, downColor: COLORS.down, borderVisible: false, wickUpColor: COLORS.up, wickDownColor: COLORS.down };

const two = (n) => String(n).padStart(2, '0');
/** "Day 12 10:30" while the date is a secret, the real date once it isn't. */
export function timeLabel(seconds, { hidden, daily }) {
  const clock = `${two(Math.floor((seconds % DAY) / 3600))}:${two(Math.floor((seconds % 3600) / 60))}`;
  const day = hidden
    ? `Day ${Math.floor((seconds - BASE_TIME) / DAY) + 1}`
    : new Date(seconds * 1000).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
  return daily ? day : `${day}, ${clock}`;
}
/** `kind` is Lightweight Charts' TickMarkType: 3 and up are times of day. */
export const axisLabel = (seconds, kind, { hidden, daily }) => {
  if (!daily && kind >= 3) return `${two(Math.floor((seconds % DAY) / 3600))}:${two(Math.floor((seconds % 3600) / 60))}`;
  if (hidden) return `Day ${Math.floor((seconds - BASE_TIME) / DAY) + 1}`;
  return new Date(seconds * 1000).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', ...(daily && { year: '2-digit' }), timeZone: 'UTC' });
};

/** Bigger candles you can look at during a battle: id -> [label, seconds]. */
export const VIEWS = {
  '5m': [['5m', 300], ['15m', 900], ['1h', 3600]],
  '15m': [['15m', 900], ['1h', 3600], ['4h', 14_400]],
  '1h': [['1h', 3600], ['4h', 14_400], ['1d', DAY]],
  '1d': [['1d', DAY], ['5d', DAY * 5]],
};

/**
 * The candle each bar belongs to, as that candle's first time. Days are counted
 * and start with the market's first bar, as the server does while dates are
 * hidden, so a chart has the same candles during the battle and after it.
 */
export function candleTimes(bars, size, base) {
  if (size === base) return bars.map(([t]) => t);
  const opens = bars.reduce((least, [t]) => Math.min(least, t % DAY), DAY);
  let day = -1;
  let date = null;
  let group = null;
  let time = null;
  return bars.map(([t]) => {
    if (Math.floor(t / DAY) !== date) { date = Math.floor(t / DAY); day += 1; }
    const now = Math.floor((day * DAY + (t % DAY) - opens) / size);
    if (now !== group) { group = now; time = t; }
    return time;
  });
}

export function joinBars(bars, times) {
  const out = [];
  bars.forEach(([, open, high, low, close, volume], i) => {
    const last = out[out.length - 1];
    if (last && last.time === times[i]) {
      last.high = Math.max(last.high, high);
      last.low = Math.min(last.low, low);
      last.close = close;
      last.volume += volume;
    } else out.push({ time: times[i], open, high, low, close, volume });
  });
  return out;
}

/**
 * A drawing point past the newest candle is stored as a guessed time, which a
 * night or weekend would make wrong. Keeps it the same number of candles away.
 */
export function keepAhead(drawings, before, after, size) {
  const [old, end] = [before.length - 1, after.length - 1];
  const moved = (v) => {
    if (Array.isArray(v)) return v.map(moved);
    if (!v || typeof v !== 'object') return v;
    if (typeof v.time !== 'number') return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, moved(x)]));
    if (v.time <= before[old].time) return v;
    const i = old + Math.round((v.time - before[old].time) / size);
    return { ...v, time: after[i]?.time ?? after[end].time + (i - end) * size };
  };
  drawings.drawings().forEach((d) => { const next = moved(d); if (JSON.stringify(next) !== JSON.stringify(d)) drawings.update(next); });
}

export function ema(bars, n) {
  let last = bars[0]?.close;
  return bars.map((b) => ({ time: b.time, value: (last += ((b.close - last) * 2) / (n + 1)) })).slice(n);
}

/** Lightweight Charts layer with the price lines, the risk and reward zone, and the trades. */
export class TradeLayer {
  levels = [];
  zone = null;
  trades = [];
  labels = [];

  attached({ chart, series, requestUpdate }) { Object.assign(this, { chart, series, requestUpdate }); }

  set(state) {
    Object.assign(this, state);
    this.labels = this.levels.map((l) => ({
      coordinate: () => this.y(l.value) ?? -99, text: () => this.series.priceFormatter().format(l.value), textColor: () => '#0f0f0f', backColor: () => l.color,
    }));
    this.requestUpdate?.();
  }

  y(price) { return this.series.priceToCoordinate(price); }

  x(time) { return this.chart.timeScale().timeToCoordinate(time); }

  /** The draggable line under a pointer. A finger has to be near the label, or it would catch swipes. */
  hit(x, y, touch) {
    const [width, height] = [this.chart.timeScale().width(), this.chart.panes()[0].getHeight()];
    if (y < 0 || y > height || x > width || (touch && x < width - 170)) return null;
    const near = this.levels.filter((l) => l.drag).map((l) => [this.y(l.value), l]).filter(([at]) => at >= 0 && at <= height).map(([at, l]) => [Math.abs(at - y), l]).filter(([gap]) => gap <= (touch ? 20 : 7));
    return near.sort((a, b) => a[0] - b[0])[0]?.[1] ?? null;
  }

  hitTest(x, y) { return this.hit(x, y) && { cursorStyle: 'ns-resize', externalId: 'level', zOrder: 'top' }; }

  priceAxisViews() { return this.labels; }

  paneViews() { return this.views; }

  views = [
    { zOrder: () => 'bottom', renderer: () => ({ draw: (target) => target.useMediaCoordinateSpace((space) => this.drawZone(space)) }) },
    { zOrder: () => 'top', renderer: () => ({ draw: (target) => target.useMediaCoordinateSpace((space) => { this.drawTrades(space); this.drawLevels(space); }) }) },
  ];

  /** Risk and reward boxes, as the long and short position tools draw them. A box stays on its candles. */
  drawZone({ context: c }) {
    const box = (from, to, { entry, sl, tp }, strong) => {
      const y = this.y(entry);
      [[sl, strong ? '#f7525f33' : '#f7525f1c'], [tp, strong ? '#22ab9433' : '#22ab941c']].forEach(([price, color]) => {
        if (price == null) return;
        c.fillStyle = color;
        c.fillRect(from, y, to - from, this.y(price) - y);
      });
    };
    const gap = this.chart.timeScale().options().barSpacing;
    this.trades.forEach((t) => { if (t.to != null && t.sl) box(this.x(t.from), Math.max(this.x(t.to), this.x(t.from) + gap), t); });
    if (!this.zone) return;
    const from = this.x(this.zone.time);
    if (from !== null) box(from, Math.max(from + gap * 16, this.x(this.zone.until) ?? 0), this.zone, true);
  }

  /** Arrow in, dashed line, dot out. */
  drawTrades({ context: c }) {
    this.trades.forEach((t) => {
      const [x, y, d] = [this.x(t.from), this.y(t.entry), t.buy ? 1 : -1];
      if (x === null || y === null) return;
      c.fillStyle = t.color;
      c.beginPath();
      c.moveTo(x, y + 3 * d); c.lineTo(x - 6, y + 14 * d); c.lineTo(x + 6, y + 14 * d);
      c.fill();
      if (t.to == null) return;
      const [x2, y2] = [this.x(t.to), this.y(t.exit)];
      Object.assign(c, { strokeStyle: t.out, fillStyle: t.out, lineWidth: 1.5 });
      c.setLineDash([3, 3]);
      c.beginPath(); c.moveTo(x, y); c.lineTo(x2, y2); c.stroke();
      c.setLineDash([]);
      c.beginPath(); c.arc(x2, y2, 4, 0, Math.PI * 2); c.fill();
    });
  }

  drawLevels({ context: c, mediaSize: { width } }) {
    c.font = `600 11px ${FONT}`;
    c.textBaseline = 'middle';
    this.levels.forEach((l) => {
      const y = Math.round(this.y(l.value)) + 0.5;
      const text = l.drag ? `⇕ ${l.text}` : l.text;
      const w = c.measureText(text).width + 12;
      Object.assign(c, { strokeStyle: l.color, fillStyle: l.color, lineWidth: l.drag ? 1.5 : 1 });
      c.setLineDash(l.solid ? [] : [5, 4]);
      c.beginPath(); c.moveTo(0, y); c.lineTo(width, y); c.stroke();
      c.setLineDash([]);
      if (this.small) return;
      c.beginPath(); c.roundRect(width - w - 6, y - 9, w, 18, 2); c.fill();
      c.fillStyle = '#0f0f0f';
      c.fillText(text, width - w, y + 0.5);
    });
  }
}
