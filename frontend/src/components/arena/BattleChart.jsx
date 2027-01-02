import { useEffect, useMemo, useRef } from 'react';
import { CandlestickSeries, LineSeries, createChart } from 'lightweight-charts';
import { cn } from '../../utils/cn';
import { CANDLES, COLORS, THEME, TradeLayer, VIEWS, axisLabel, candleTimes, ema, joinBars, timeLabel } from './chartKit';

const NONE = [];

/**
 * A chart to look at: candles, one side's trades and its price lines. The
 * player's own chart is terminal/ProChart. `averages`: EMA lengths to draw.
 * `focus`: show from this bar to the end. `small`: no axes, for a thumbnail. `spy`: a ref that gets { x(bar), y(price), size } in pixels, for drawing on top.
 */
export default function BattleChart({ bars, side, color, precision, timeframe, view, hidden, levels = NONE, averages = NONE, focus, small, label, className, spy }) {
  const boxRef = useRef(null);
  const kit = useRef(null);
  const base = VIEWS[timeframe][0][1];
  const size = view || base;
  const daily = size >= 86_400;
  const times = useMemo(() => candleTimes(bars, size, base), [bars, size, base]);
  const data = useMemo(() => joinBars(bars, times), [bars, times]);
  const lengths = averages.join();

  useEffect(() => {
    const chart = createChart(boxRef.current, {
      ...THEME,
      ...(small && { handleScroll: false, handleScale: false, rightPriceScale: { visible: false }, grid: { horzLines: { visible: false }, vertLines: { visible: false } } }),
      timeScale: { ...THEME.timeScale, rightOffset: small ? 4 : 9, barSpacing: small ? 4 : 7, visible: !small },
      ...(small && { crosshair: { horzLine: { visible: false, labelVisible: false }, vertLine: { visible: false, labelVisible: false } } }),
    });
    const candles = chart.addSeries(CandlestickSeries, { ...CANDLES, priceLineVisible: !small });
    const layer = new TradeLayer();
    layer.small = small;
    candles.attachPrimitive(layer);
    const lines = lengths ? lengths.split(',').map((n, i) => [Number(n), chart.addSeries(LineSeries, { color: [COLORS.ai, '#b388ff'][i % 2], lineWidth: 1, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false })]) : [];
    kit.current = { chart, candles, layer, lines, shown: [], key: null };
    return () => { kit.current = null; chart.remove(); };
  }, [small, lengths]);

  useEffect(() => {
    const { chart, candles } = kit.current;
    candles.applyOptions({ priceFormat: { type: 'price', precision, minMove: 10 ** -precision } });
    chart.applyOptions({
      localization: { timeFormatter: (t) => timeLabel(t, { hidden, daily }) },
      timeScale: { tickMarkFormatter: (t, kind) => axisLabel(t, kind, { hidden, daily }) },
    });
  }, [precision, daily, hidden, small, lengths]);

  useEffect(() => {
    const k = kit.current;
    const from = k.shown.length - 1;
    if (k.key === size && from >= 0 && data.length > from && data[from].time === k.shown[from].time) data.slice(from).forEach((bar) => k.candles.update(bar));
    else {
      k.candles.setData(data);
      const first = focus && times[focus];
      if (first) k.chart.timeScale().setVisibleLogicalRange({ from: data.findIndex((b) => b.time === first) - 3, to: data.length + 2 });
      else if (k.key) k.chart.timeScale().scrollToPosition(small ? 4 : 9, false);
      k.key = size;
    }
    if (spy) spy.current = { x: (i) => k.chart.timeScale().timeToCoordinate(times[i]), y: (v) => k.candles.priceToCoordinate(v), size: () => k.chart.paneSize() };
    k.lines.forEach(([n, line]) => line.setData(ema(data, n)));
    k.shown = data;
  }, [data, size, focus, times, small, lengths, spy]);

  useEffect(() => {
    const at = (i) => times[Math.min(i, times.length - 1)];
    const trades = (side?.trades || []).map((t) => ({ buy: t.side === 'buy', color, out: t.pnl >= 0 ? COLORS.up : COLORS.down, from: at(t.opened), entry: t.entry, to: at(t.closed), exit: t.exit }));
    if (side?.position) trades.push({ buy: side.position.side === 'buy', color, from: at(side.position.opened), entry: side.position.entry });
    kit.current.layer.set({ levels, trades });
  }, [levels, side, times, color, small, lengths]);

  return <div ref={boxRef} role="img" aria-label={label} className={cn('absolute inset-0', className)} />;
}
