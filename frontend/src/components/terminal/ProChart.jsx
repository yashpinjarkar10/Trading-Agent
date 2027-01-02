import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import { AreaSeries, BarSeries, BaselineSeries, CandlestickSeries, HistogramSeries, LineSeries, createChart } from 'lightweight-charts';
import { DrawingManager } from 'lightweight-charts-drawing';
import { IndicatorRenderer } from 'lightweight-charts-indicators/render';
import { CANDLES, COLORS, THEME, TradeLayer, VIEWS, axisLabel, candleTimes, joinBars, keepAhead, timeLabel } from '../arena/chartKit';
import { calm } from '../arena/motion';
import Legend from './Legend';
import { loadStudy } from './studies';

const PINE = { 300: '5', 900: '15', 3600: '60', 14400: '240', 86400: '1D', 432000: '5D' };
const STYLES = {
  candles: [CandlestickSeries, CANDLES],
  hollow: [CandlestickSeries, { ...CANDLES, upColor: 'rgba(0,0,0,0)', borderVisible: true, borderUpColor: COLORS.up, borderDownColor: COLORS.down }],
  heikin: [CandlestickSeries, CANDLES],
  bars: [BarSeries, { upColor: COLORS.up, downColor: COLORS.down, thinBars: false }],
  line: [LineSeries, { color: '#5b8cff', lineWidth: 2 }],
  area: [AreaSeries, { lineColor: '#5b8cff', topColor: '#5b8cff55', bottomColor: '#5b8cff00', lineWidth: 2 }],
  baseline: [BaselineSeries, { topLineColor: COLORS.up, bottomLineColor: COLORS.down, topFillColor1: '#22ab9444', topFillColor2: '#22ab9408', bottomFillColor1: '#f7525f08', bottomFillColor2: '#f7525f44', lineWidth: 2 }],
};
const SINGLE = new Set(['line', 'area', 'baseline']);

function heikin(bars) {
  let last;
  return bars.map((b) => {
    const close = (b.open + b.high + b.low + b.close) / 4;
    const open = last ? (last.open + last.close) / 2 : (b.open + b.close) / 2;
    last = { time: b.time, open, close, high: Math.max(b.high, open, close), low: Math.min(b.low, open, close), volume: b.volume };
    return last;
  });
}

/** The prices a candle visits while it forms: out to one end, across to the other, then to the close. */
function path(from, bar) {
  const ends = bar.close >= bar.open ? [bar.low, bar.high] : [bar.high, bar.low];
  const stops = [from.close, ...ends, bar.close];
  const total = stops.slice(1).reduce((sum, v, i) => sum + Math.abs(v - stops[i]), 0) || 1;
  return (part) => {
    let left = part * total;
    let [high, low, price] = [from.high, from.low, from.close];
    for (let i = 1; i < stops.length && left >= 0; i += 1) {
      const gap = stops[i] - stops[i - 1];
      price = Math.abs(gap) <= left ? stops[i] : stops[i - 1] + Math.sign(gap) * left;
      left -= Math.abs(gap);
      high = Math.max(high, price);
      low = Math.min(low, price);
    }
    return { time: bar.time, open: from.open, high, low, close: price };
  };
}

/**
 * The player's chart: chart types, drawing tools, indicators, price scale and
 * trading from the chart. `studies`: [{ key, id, inputs, hidden }].
 * `levels`: price lines, dragged through `onLevel(id, value, done)`.
 * The ref offers undo, redo, clear, edit, remove, zoom, reset and picture.
 */
const ProChart = forwardRef(function ProChart({
  title, bars, side, precision, timeframe, view, type, scale, studies, levels, zone, onLevel, tool, onToolDone, magnet, stay, locked, unseen,
  saved, onDrawings, onPick, onPrice, onStudy, form = 0, label,
}, ref) {
  const boxRef = useRef(null);
  const plusRef = useRef(null);
  const kit = useRef(null);
  const drag = useRef(null);
  const reach = useRef([]);
  const keep = useRef(saved || '[]'); // drawings, carried over when the chart is rebuilt
  const calls = useRef({});
  const link = useRef({}); // the legend's tell(time) and place()
  const base = VIEWS[timeframe][0][1];
  const size = view || base;
  const daily = size >= 86_400;
  const times = useMemo(() => candleTimes(bars, size, base), [bars, size, base]);
  const data = useMemo(() => joinBars(bars, times), [bars, times]);
  const [loaded, setLoaded] = useState({}); // indicator id -> its definition
  const [legend, setLegend] = useState([]);
  const [writing, setWriting] = useState(null);
  calls.current = { onLevel, onToolDone, onDrawings, onPick, onPrice, onStudy, precision, levels, data, tool, locked };

  useEffect(() => {
    const box = boxRef.current;
    const chart = createChart(box, { ...THEME, timeScale: { ...THEME.timeScale, barSpacing: box.clientWidth < 500 ? 7 : 9 } });
    const [kind, options] = STYLES[type];
    const main = chart.addSeries(kind, options);
    const volume = chart.addSeries(HistogramSeries, { priceScaleId: 'volume', priceFormat: { type: 'volume' }, lastValueVisible: false, priceLineVisible: false });
    chart.priceScale('volume').applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
    const layer = new TradeLayer();
    main.attachPrimitive(layer);
    const drawings = new DrawingManager(chart, main, { touchHitTolerance: 16, clampToPane: true, dragToPlace: true, bars: () => calls.current.data });
    drawings.importJSON(keep.current);
    const k = { chart, main, volume, layer, drawings, studies: new Map(), shown: [], key: '', past: [keep.current], future: [], frame: 0, hover: null };
    kit.current = k;
    k.draw = (bar, how = 'update') => {
      const shape = (b) => (SINGLE.has(type) ? { time: b.time, value: b.close } : b);
      if (how === 'set') main.setData((type === 'heikin' ? heikin(bar) : bar).map(shape));
      else main.update(shape(type === 'heikin' ? heikin(calls.current.data).at(-1) : bar));
    };

    main.applyOptions({
      autoscaleInfoProvider: (original) => {
        const info = original();
        if (!info?.priceRange) return info;
        let { minValue: from, maxValue: to } = info.priceRange;
        const range = to - from;
        reach.current.filter((v) => v > from - range && v < to + range).forEach((v) => { from = Math.min(from, v - range * 0.04); to = Math.max(to, v + range * 0.04); });
        return { ...info, priceRange: { minValue: from, maxValue: to } };
      },
    });

    // Drawings: undo steps, saving, the one picked, text editing
    const note = () => {
      const now = drawings.exportJSON();
      if (now === keep.current) return;
      keep.current = now;
      k.past.push(now);
      if (k.past.length > 60) k.past.shift();
      k.future = [];
      calls.current.onDrawings?.(now);
    };
    k.note = note;
    const pick = () => { const ids = drawings.selection(); calls.current.onPick?.(ids.length === 1 ? drawings.get(ids[0]) : null); };
    drawings.on('tool', (now) => { if (!now) calls.current.onToolDone?.(); });
    drawings.on('gestureEnd', note);
    drawings.on('remove', note);
    drawings.on('update', pick);
    drawings.on('selection', pick);
    drawings.on('add', (d) => { if (calls.current.locked) drawings.update({ ...d, locked: true }); });
    drawings.on('textEdit', (d, at) => setWriting({ id: d.id, text: d.text || '', ...at }));

    const onCross = (e) => {
      k.hover = e.point && e.time ? e.time : null;
      link.current.tell?.(k.hover);
      const plus = plusRef.current;
      const inPrice = e.point && e.paneIndex === 0 && !calls.current.tool && !drag.current;
      plus.style.display = inPrice ? 'grid' : 'none';
      if (inPrice) { plus.style.transform = `translateY(${e.point.y - 9}px)`; plus.style.right = `${chart.priceScale('right').width() + 1}px`; k.at = main.coordinateToPrice(e.point.y); }
    };
    chart.subscribeCrosshairMove(onCross);

    // Dragging a price line. Caught on the way down, so neither the chart nor the drawings react to it.
    const spot = (e) => { const r = box.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const price = (e) => Number(main.coordinateToPrice(Math.max(4, Math.min(spot(e)[1] - drag.current.offset, chart.panes()[0].getHeight() - 4))).toFixed(calls.current.precision));
    const down = (e) => {
      if (e.button || drawings.tool()) return;
      const [x, y] = spot(e);
      const level = layer.hit(x, y, e.pointerType !== 'mouse');
      if (!level) return;
      drag.current = { id: level.id, pointer: e.pointerId, moved: false, start: level.value, from: y, offset: y - layer.y(level.value) };
      box.setPointerCapture(e.pointerId);
      e.stopPropagation();
    };
    const hold = (e) => { if (drag.current) { e.stopPropagation(); if (e.cancelable) e.preventDefault(); } };
    const move = (e) => {
      if (drag.current?.pointer !== e.pointerId) return;
      e.stopPropagation();
      if (!drag.current.moved && Math.abs(spot(e)[1] - drag.current.from) < 3) return; // a click, not a drag
      drag.current.moved = true;
      drag.current.value = price(e);
      calls.current.onLevel?.(drag.current.id, drag.current.value, false);
    };
    const up = (e) => {
      if (drag.current?.pointer !== e.pointerId) return;
      const { id, moved, value, start } = drag.current;
      const cancelled = e.type === 'pointercancel';
      drag.current = null;
      if (moved) calls.current.onLevel?.(id, cancelled ? start : value, cancelled ? 'cancel' : true);
      k.fit();
    };
    k.fit = () => {
      if (drag.current) return; // or the scale would run away from the finger
      reach.current = calls.current.levels.map((l) => l.value);
      main.applyOptions({}); // asks for the range again
    };
    const catching = [['pointerdown', down], ['mousedown', hold], ['touchstart', hold], ['touchmove', hold], ['pointermove', move], ['pointerup', up], ['pointercancel', up]];
    catching.forEach(([t, fn]) => box.addEventListener(t, fn, { capture: true, passive: false }));
    const observer = new ResizeObserver(() => requestAnimationFrame(() => link.current.place?.()));
    observer.observe(box);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(k.frame);
      catching.forEach(([t, fn]) => box.removeEventListener(t, fn, { capture: true }));
      kit.current = null;
      drag.current = null;
      drawings.destroy();
      chart.remove();
    };
  }, [type]);

  useEffect(() => {
    const { chart, main } = kit.current;
    main.applyOptions({ priceFormat: { type: 'price', precision, minMove: 10 ** -precision } });
    chart.applyOptions({
      localization: { timeFormatter: (t) => timeLabel(t, { hidden: true, daily }) },
      timeScale: { tickMarkFormatter: (t, kind) => axisLabel(t, kind, { hidden: true, daily }) },
    });
  }, [precision, daily, type]);

  useEffect(() => { kit.current.chart.priceScale('right').applyOptions({ mode: { normal: 0, log: 1, percent: 2 }[scale.mode], autoScale: scale.auto }); }, [scale, type]);

  // Candles. A new size loads everything; otherwise only new candles go in, and a single one forms before your eyes.
  useEffect(() => {
    const k = kit.current;
    const from = k.shown.length - 1;
    const before = k.shown[from];
    cancelAnimationFrame(k.frame);
    if (k.key === size && before && data.length > from && data[from].time === before.time) {
      k.draw(before); // in case the last one was still forming
      if (data.length > k.shown.length) keepAhead(k.drawings, k.shown, data, size);
      const last = data[data.length - 1];
      const added = data.length - k.shown.length;
      const whole = added > 1 || (!added && last.close === before.close && last.high === before.high && last.low === before.low) || !form || calm() || type === 'heikin';
      if (whole) data.slice(from).forEach((bar) => k.draw(bar));
      else {
        if (added) k.draw(data[from]);
        const at = path(added ? { open: last.open, high: last.open, low: last.open, close: last.open } : before, last);
        const began = performance.now();
        const grow = (now) => {
          const part = Math.min(1, Math.max(0, (now - began) / form));
          k.draw(part < 1 ? at(part) : last);
          if (part < 1) k.frame = requestAnimationFrame(grow);
        };
        k.draw(at(0));
        k.frame = requestAnimationFrame(grow);
      }
    } else {
      k.draw(data, 'set');
      if (type === 'baseline') k.main.applyOptions({ baseValue: { type: 'price', price: data[Math.max(0, data.length - 100)].close } });
      k.chart.timeScale().scrollToPosition(9, false);
      k.key = size;
      k.drawings.setInterval(PINE[size]);
    }
    k.shown = data;
  }, [data, size, type]); // eslint-disable-line react-hooks/exhaustive-deps -- a new speed only matters for the next candle

  const volumeOn = studies.some((s) => s.id === 'volume' && !s.hidden);
  useEffect(() => {
    kit.current.volume.setData(volumeOn && data.some((b) => b.volume) ? data.map((b) => ({ time: b.time, value: b.volume, color: b.close >= b.open ? '#22ab9466' : '#f7525f66' })) : []);
  }, [data, volumeOn, type]);

  // Indicators: fetch the code of new ones
  const wanted = [...new Set(studies.map((s) => s.id))].join();
  useEffect(() => {
    let live = true;
    wanted.split(',').filter((id) => id && id !== 'volume').forEach((id) => {
      loadStudy(id).then((def) => live && setLoaded((all) => (all[id] ? all : { ...all, [id]: def })), () => live && calls.current.onStudy?.('failed', id));
    });
    return () => { live = false; };
  }, [wanted]);

  // ...and draw them. Adding, hiding or removing one lays out the panes again; a new candle only adds to them.
  useEffect(() => {
    const k = kit.current;
    const plan = studies.filter((s) => s.id !== 'volume' && loaded[s.id]);
    const shape = plan.map((s) => `${s.key}${s.hidden ? '-' : '+'}`).join();
    if (shape !== k.shape) {
      k.studies.forEach((r) => r.clear());
      k.studies.clear();
      k.shape = shape;
    }
    let pane = 0;
    const context = { timeframe: PINE[size], mintick: 10 ** -precision, backgroundColor: '#0f0f0f', foregroundColor: '#dbdbdb', symbolType: 'stock', now: data[data.length - 1].time * 1000, lastBarConfirmed: true };
    const rows = [];
    plan.forEach((s) => {
      const def = loaded[s.id];
      const own = !def.overlay;
      if (s.hidden) { rows.push({ ...s, def, pane: 0, values: [] }); return; }
      if (own) pane += 1;
      try {
        const inputs = { ...def.defaultInputs, ...s.inputs };
        const result = def.calculate(data, inputs, context);
        if (!k.studies.has(s.key)) k.studies.set(s.key, new IndicatorRenderer(k.chart, { paneIndex: own ? pane : 1, mainSeries: k.main }));
        k.studies.get(s.key).render(def, result, data, { inputs, reuseSeries: true, autoscale: false });
        const values = (def.plotConfig || []).filter((p) => p.color !== 'transparent' && p.display !== 'none' && result.plots?.[p.id]).slice(0, 5)
          .map((p) => ({ color: p.color, points: new Map(result.plots[p.id].map((v) => [v.time, v])) }));
        rows.push({ ...s, def, pane: own ? pane : 0, values });
      } catch (err) {
        console.warn('Indicator', s.id, err);
        if (own) pane -= 1;
        k.studies.get(s.key)?.clear();
        k.studies.delete(s.key);
        calls.current.onStudy?.('broken', s.key, def.name);
      }
    });
    k.chart.panes().forEach((p, i) => { if (k.sized !== shape) p.setStretchFactor(i ? 1 : 3.4); });
    k.sized = shape;
    setLegend(rows);
    requestAnimationFrame(() => link.current.place?.());
  }, [data, studies, loaded, size, precision, type]);

  useEffect(() => {
    const at = (i) => times[Math.min(i, times.length - 1)];
    const trades = side.trades.map((t) => ({ buy: t.side === 'buy', color: COLORS.you, out: t.pnl >= 0 ? COLORS.up : COLORS.down, sl: t.sl, tp: t.tp, from: at(t.opened), entry: t.entry, to: at(t.closed), exit: t.exit }));
    if (side.position) trades.push({ buy: side.position.side === 'buy', color: COLORS.you, from: at(side.position.opened), entry: side.position.entry });
    kit.current.layer.set({ levels, zone: zone && { ...zone, time: at(zone.at), until: times[times.length - 1] }, trades });
  }, [levels, zone, side, times, type]);
  const prices = levels.map((l) => l.value).join();
  useEffect(() => kit.current.fit(), [prices, type]);

  useEffect(() => { kit.current.drawings.setTool(tool || null); }, [tool, type]);
  useEffect(() => { kit.current.drawings.setMagnet(magnet); }, [magnet, type]);
  useEffect(() => { kit.current.drawings.setStayInDrawingMode(stay); }, [stay, type]);
  useEffect(() => { kit.current.drawings.setDrawingsVisible(!unseen); }, [unseen, type]);
  useEffect(() => { const { drawings } = kit.current; drawings.drawings().forEach((d) => Boolean(d.locked) !== locked && drawings.update({ ...d, locked })); }, [locked, type]);

  useImperativeHandle(ref, () => {
    const swap = (from, to) => {
      const k = kit.current;
      if (from === 'past' ? k.past.length < 2 : !k.future.length) return;
      const step = k[from].pop();
      k[to].push(step);
      keep.current = from === 'past' ? k.past[k.past.length - 1] : step;
      k.drawings.importJSON(keep.current);
      calls.current.onPick?.(null);
      calls.current.onDrawings?.(keep.current);
    };
    const change = (fn) => { fn(kit.current.drawings); kit.current.note(); };
    return {
      undo: () => swap('past', 'future'),
      redo: () => swap('future', 'past'),
      clear: () => change((d) => d.clear()),
      edit: (drawing) => change((d) => d.update(drawing)),
      copy: (drawing) => change((d) => { const copy = { ...drawing, points: drawing.points.map((p) => ({ ...p })) }; delete copy.id; const gap = Math.abs(drawing.points[0].price || 0) * 0.004; copy.points.forEach((p) => { p.price -= gap; }); d.select([d.add(copy)]); }),
      add: (drawing) => change((d) => d.add(drawing)),
      remove: (id) => change((d) => d.remove(id)),
      select: (id) => kit.current.drawings.select(id ? [id] : []),
      drawings: () => kit.current.drawings.drawings(),
      zoom: (by) => { const t = kit.current.chart.timeScale(); t.applyOptions({ barSpacing: Math.min(60, Math.max(1.5, t.options().barSpacing * by)) }); },
      reset: () => { const c = kit.current.chart; c.timeScale().applyOptions({ barSpacing: 9 }); c.timeScale().scrollToPosition(9, true); c.priceScale('right').applyOptions({ autoScale: true }); },
      picture: () => kit.current.chart.takeScreenshot(true),
    };
  }, []);

  const finishText = () => {
    if (!writing) return;
    const { drawings, note } = kit.current;
    const d = drawings.get(writing.id);
    if (d) { if (writing.text.trim()) drawings.update({ ...d, text: writing.text }); else if (!d.text) drawings.remove(d.id); }
    note();
    setWriting(null);
  };

  return (
    <div role="img" aria-label={label} className="absolute inset-0">
      <div ref={boxRef} className="absolute inset-0" />
      <Legend {...{ kit, link, title, data, precision, rows: legend, studies, onStudy }} />
      <button ref={plusRef} type="button" tabIndex={-1} title="Order at this price" aria-label="Order at this price" style={{ display: 'none' }} onClick={() => onPrice?.(Number(kit.current.at.toFixed(precision)))} className="absolute top-0 z-[6] w-[18px] h-[18px] place-items-center rounded-[3px] bg-[#2962ff] text-white text-sm leading-none hover:bg-[#1e53e5]">+</button>
      {writing && (
        <textarea
          autoFocus rows={2} value={writing.text} aria-label="Text" placeholder="Add text" onChange={(e) => setWriting({ ...writing, text: e.target.value })} onBlur={finishText}
          onKeyDown={(e) => { e.stopPropagation(); if (e.key === 'Escape' || (e.key === 'Enter' && !e.shiftKey)) { e.preventDefault(); e.target.blur(); } }}
          style={{ left: writing.x, top: writing.y }} className="absolute z-20 w-48 p-2 rounded border border-[#2962ff] bg-arena-panel text-sm text-arena-text outline-none"
        />
      )}
    </div>
  );
});
export default ProChart;
