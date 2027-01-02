import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ClipboardList, Keyboard, Layers, Trash2, X } from 'lucide-react';
import { cn } from '../../utils/cn';
import OrderPanel, { checkPlan, resultAt } from '../arena/OrderPanel';
import TradeList from '../arena/TradeList';
import VersusIntro from '../arena/VersusIntro';
import { Notice, money } from '../arena/bits';
import { COLORS, VIEWS } from '../arena/chartKit';
import { cue } from '../arena/motion';
import { useSetting } from '../arena/settings';
import useBattle from '../arena/useBattle';
import BotDesk from './BotDesk';
import BotWindow from './BotWindow';
import DrawingBar from './DrawingBar';
import Icon from './Icon';
import IndicatorDialog from './IndicatorDialog';
import { on, tile } from './Menu';
import ProChart from './ProChart';
import ReplayBar from './ReplayBar';
import StudySettings from './StudySettings';
import ToolRail from './ToolRail';
import TopBar from './TopBar';
import { HOTKEYS, TOOLS } from './tools';

const FIRST = { type: 'candles', studies: [{ key: 'volume', id: 'volume' }], favorites: [], magnet: 'off', stay: false, scale: { mode: 'normal', auto: true } };
const WIDE = () => window.innerWidth >= 1024;

/** The live battle: a full trading terminal, with the AI at work in the corner. */
export default function Terminal({ first, onFinish, failed, leave }) {
  const { battle, playing, setPlaying, speed, setSpeed, error, setError, busy, act } = useBattle(first);
  const { you, rules, bars, precision, timeframe, result } = battle;
  const [saved, setSaved] = useSetting('layout', FIRST);
  const layout = { ...FIRST, ...saved };
  const change = (next) => setSaved({ ...layout, ...next });
  const [intro, setIntro] = useState(first.cursor === first.context - 1);
  const [view, setView] = useState(VIEWS[timeframe][0][1]);
  const [plan, setPlan] = useState(null);
  const [moving, setMoving] = useState(null); // a line being dragged on an open trade
  const [tool, setTool] = useState(null);
  const [locked, setLocked] = useState(false);
  const [unseen, setUnseen] = useState(false);
  const [picked, setPicked] = useState(null);
  const [drawn, setDrawn] = useState(() => (saved.battle === first.id && saved.drawings) || '[]');
  const [panel, setPanel] = useState(() => (WIDE() ? 'order' : null));
  const [tools, setTools] = useState(WIDE); // the tool rail, on a phone
  const [finding, setFinding] = useState(false);
  const [settingUp, setSettingUp] = useState(null);
  const [desk, setDesk] = useState(false);
  const chart = useRef(null);
  const root = useRef(null);
  const close = bars[bars.length - 1][4];
  const over = Boolean(result);
  const title = battle.name || 'Mystery chart';

  useEffect(() => {
    if (!result) return;
    cue(result.winner === 'you' ? 'win' : 'lose');
    const timer = setTimeout(onFinish, 1100); // long enough to see the last candle
    return () => clearTimeout(timer);
  }, [result, onFinish]);

  const step = useCallback(() => { setPlaying(false); act('step'); }, [act, setPlaying]);
  const startPlan = useCallback((side, at) => {
    if (you.position || you.pending || over) { setPanel('order'); return; }
    setPlaying(false); // time to think
    setError('');
    setPanel('order');
    setDesk(false);
    if (plan?.side === side && !at) return; // already set up: keep what was dragged
    const recent = bars.slice(-14);
    const swing = Math.max((recent.reduce((sum, b) => sum + b[2] - b[3], 0) / recent.length) * 1.5, close * 0.0005);
    const from = at?.price ?? close;
    const d = side === 'buy' ? 1 : -1;
    // Entry, stop and target are prices from here on. Only the player moves them.
    setPlan((p) => ({ side, type: 'market', price: close, sl: from - d * swing, tp: from + d * swing * 2, risk: p?.risk || rules.risk / 2, at: bars.length - 1, source: p?.source, ...at }));
  }, [bars, close, plan?.side, you.position, you.pending, over, rules.risk, setPlaying, setError]);

  /** An order at a price on the chart: a limit when it is a better price than now, else a stop. */
  const typeAt = (side, price) => (Math.abs(price - close) < close * 0.0002 ? 'market' : (price < close) === (side === 'buy') ? 'limit' : 'stop');
  const orderAt = (price) => { const side = plan?.side || (price < close ? 'buy' : 'sell'); startPlan(side, { price, type: typeAt(side, price) }); };
  const tradeDrawing = (drawing) => {
    const { kind, points, style } = drawing;
    if (you.position || you.pending || over) { setError('One trade at a time. Close or cancel the current one first.'); return; }
    const side = kind === 'long-position' ? 'buy' : 'sell';
    const d = side === 'buy' ? 1 : -1;
    const { price } = points[0];
    startPlan(side, { price, type: typeAt(side, price), sl: price - d * style.stopLevel, tp: price + d * style.profitLevel, source: drawing });
    chart.current.remove(drawing.id); // the order's own box takes its place; cancelling brings it back
  };
  const cancelPlan = useCallback(() => { if (plan?.source) chart.current.add(plan.source); setPlan(null); }, [plan]);

  const place = useCallback(async () => {
    const { entry, tp, problem } = checkPlan(plan, close, rules);
    if (problem) return;
    const cents = (v) => Number(v.toFixed(precision)); // exactly the prices on screen
    if (await act('order', { side: plan.side, type: plan.type, sl: cents(plan.sl), tp: cents(tp), risk: plan.risk, ...(plan.type !== 'market' && { price: cents(entry) }) })) { setPlan(null); cue('open'); }
  }, [plan, close, rules, act, precision]);

  useEffect(() => {
    const onKey = (e) => {
      if (intro || e.target.closest('input, textarea, select, dialog')) return;
      const key = e.key.toLowerCase();
      const button = e.target.closest('button');
      if ((e.metaKey || e.ctrlKey) && !e.altKey && (key === 'z' || key === 'y')) chart.current[key === 'y' || e.shiftKey ? 'redo' : 'undo']();
      else if (e.metaKey || e.ctrlKey) return;
      else if (e.altKey) { if (!HOTKEYS[e.code]) return; setTool(HOTKEYS[e.code]); }
      else if (e.key === '/') setFinding(true);
      else if (e.key === 'Escape') { if (desk) setDesk(false); else { cancelPlan(); setTool(null); } }
      else if (over) return;
      else if ((e.key === ' ' && !button) || e.key === 'ArrowRight') step();
      else if (key === 'p') setPlaying((p) => !p);
      else if (key === 'b') startPlan('buy');
      else if (key === 's') startPlan('sell');
      else if (key === 'c' && you.position) act('close', { target: 'trade' });
      else if (e.key === 'Enter' && plan && !button) place();
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [intro, over, desk, act, step, startPlan, cancelPlan, place, plan, you.position, setPlaying]);

  const open = you.position || you.pending;
  useEffect(() => { if (open) setPlan(null); }, [open]); // an order that went through although its answer got lost
  const [levels, zone] = useMemo(() => {
    const line = (id, value, text, color, drag, solid) => ({ id, value, text, color, drag, solid });
    const cash = (n) => `${n > 0 ? '+' : ''}${money(n)}`;
    const ratio = (n) => `1:${Number(n.toFixed(2))}`;
    if (plan) {
      const { entry, tp, rr, loss, gain } = checkPlan(plan, close, rules);
      return [[
        line('price', entry, plan.type === 'market' ? 'Entry' : `${plan.side} ${plan.type}`, COLORS.you, plan.type !== 'market', true),
        line('sl', plan.sl, `Stop ${money(-loss)}`, COLORS.down, true), line('tp', tp, `Target ${cash(gain)}  ${ratio(Math.max(rr, 0))}`, COLORS.up, true),
      ], { at: plan.at, entry, sl: plan.sl, tp }];
    }
    if (!open) return [[], null];
    const now = { ...open, ...moving };
    const box = { at: open.opened ?? open.placed, entry: now.entry ?? now.price, sl: now.sl, tp: now.tp };
    if (you.pending) {
      const { rr, loss, gain } = checkPlan(now, close, rules);
      return [[
        line('price', now.price, `${open.side} ${open.type}`, COLORS.you, true, true), line('sl', now.sl, `Stop ${money(-loss)}`, COLORS.down, true),
        ...(now.tp ? [line('tp', now.tp, `Target ${cash(gain)}  ${ratio(rr)}`, COLORS.up, true)] : []),
      ], box];
    }
    return [[
      line('price', Number(open.entry.toFixed(precision)), `${open.side === 'buy' ? 'Long' : 'Short'} ${cash(resultAt(open, close, rules))}`, COLORS.you, false, true),
      line('sl', now.sl, `Stop ${cash(resultAt(open, now.sl, rules))}`, COLORS.down, true),
      ...(now.tp ? [line('tp', now.tp, `Target ${cash(resultAt(open, now.tp, rules))}`, COLORS.up, true)] : []),
    ], box];
  }, [plan, close, rules, open, moving, you.pending, precision]);

  /** Keeps a dragged line where the order can really be: a stop can't cross the entry, and so on. */
  const allowed = (id, value) => {
    const o = plan || open;
    const d = o.side === 'buy' ? 1 : -1;
    const tick = 10 ** -precision;
    const below = (v, limit) => (d > 0 ? Math.min(v, limit) : Math.max(v, limit)); // on the stop's side of `limit`
    const above = (v, limit) => (d > 0 ? Math.max(v, limit) : Math.min(v, limit)); // on the target's side
    let v = value;
    if (you.position && !plan) {
      if (id === 'tp') return above(v, close + d * tick);
      v = below(v, close - d * tick);
      // The most this trade may risk, unless its stop is already further out
      const most = (rules.start * rules.risk) / 100 / o.qty;
      return above(v, below((o.entry * (d + rules.fee) - most) / (d - rules.fee) + d * tick, o.sl));
    }
    const entry = plan?.type === 'market' ? close : o.price;
    const gap = Math.max(entry * 0.0006, tick);
    if (id === 'sl') return below(v, (o.type === 'stop' ? close : entry) - d * gap);
    if (id === 'tp') return above(v, entry + d * gap);
    if (!plan) v = (o.type === 'limit' ? below : above)(v, close + (o.type === 'limit' ? -d : d) * tick); // a placed order keeps its type
    v = above(v, o.sl + d * gap);
    return o.tp ? below(v, o.tp - d * gap) : v;
  };

  const onLevel = async (id, raw, done) => {
    if (done === 'cancel' || !(plan || open)) { setMoving(null); return; } // the trade closed while its line was held
    const value = Number(allowed(id, raw).toFixed(precision));
    if (plan) {
      const type = id === 'price' ? ((value < close) === (plan.side === 'buy') ? 'limit' : 'stop') : plan.type;
      setPlan((p) => p && { ...p, type, [id]: value });
      return;
    }
    if (!done) { setPlaying(false); setMoving({ [id]: value }); return; }
    await act('modify', { [id]: value });
    setMoving(null); // back to the server's price if it said no
  };

  const { studies } = layout;
  const addStudy = (id) => {
    if (id === 'volume' && studies.some((s) => s.id === id)) return;
    if (studies.length >= 12) { setError('That’s 12 indicators already. Remove one first.'); setFinding(false); return; }
    change({ studies: [...studies, { key: `${id}-${Date.now()}`, id }] });
  };
  const onStudy = (what, key, name) => {
    if (what === 'settings') return setSettingUp(key);
    if (what === 'hide') return change({ studies: studies.map((s) => (s.key === key ? { ...s, hidden: !s.hidden } : s)) });
    if (what === 'failed') setError('An indicator didn’t load. Add it again.');
    if (what === 'broken') setError(`${name} can’t draw on this chart, so it was removed.`);
    return change({ studies: studies.filter((s) => (what === 'failed' ? s.id !== key : s.key !== key)) });
  };
  const edited = studies.find((s) => s.key === settingUp);
  const list = useMemo(() => JSON.parse(drawn), [drawn]);
  const keepDrawings = (json) => { setDrawn(json); change({ battle: first.id, drawings: json.length < 200_000 ? json : '[]' }); };

  // A mouse click must not leave the button focused, or Space would press it again instead of moving the chart.
  const unfocus = (e) => { if (e.detail && e.target.closest('button')) document.activeElement?.blur?.(); };

  const rail = <ToolRail {...{ tool, setTool, locked, setLocked, unseen, setUnseen }} magnet={layout.magnet} setMagnet={(magnet) => change({ magnet })} stay={layout.stay} setStay={(stay) => change({ stay })} count={list.length} onClear={() => { setPicked(null); chart.current.clear(); }} />;
  const message = error ? <Notice>{error}</Notice> : over && failed ? <Notice retry={onFinish}>Your result didn’t load.</Notice> : null;

  return (
    <div ref={root} className="arena fixed inset-0 z-40 !bg-[#2a2a2a] text-sm" onClick={unfocus}>
      {intro && <VersusIntro battle={battle} onDone={() => setIntro(false)} />}
      <div inert={intro ? '' : undefined} className="h-full flex flex-col gap-1">
        <TopBar {...{ battle, title, view, setView, leave, root, chart, setError }} type={layout.type} setType={(type) => { setPicked(null); change({ type }); }} openIndicators={() => setFinding(true)} tools={tools} setTools={setTools} giveUp={() => act('give-up')} />

        <div className="relative flex-1 min-h-0 flex gap-1">
          {tools && <div className="absolute left-0 inset-y-0 z-20 lg:static shrink-0 rounded-md max-lg:border max-lg:border-arena-line">{rail}</div>}
          <main aria-label="Your chart" className="relative isolate flex-1 min-w-0 rounded-md bg-arena overflow-hidden">
            <ProChart
              ref={chart} {...{ bars, precision, timeframe, view, levels, zone, onLevel, tool, locked, unseen, studies, onStudy }} title={title} side={you} type={layout.type} scale={layout.scale} magnet={layout.magnet} stay={layout.stay}
              saved={drawn} onDrawings={keepDrawings} onPick={setPicked} onToolDone={() => setTool(null)} onPrice={orderAt} form={playing ? Math.min(260, 700 / speed) : 260} label={`Your chart, ${title}`}
            />
            {picked && !desk && <DrawingBar drawing={picked} chart={chart} onTrade={tradeDrawing} />}
            {tool && <p className="lg:hidden absolute top-10 left-1/2 -translate-x-1/2 z-[7] flex items-center gap-1 pl-3 rounded bg-[#1f1f1f] border border-arena-line whitespace-nowrap">{TOOLS[tool].label}<button type="button" aria-label="Stop drawing" onClick={() => setTool(null)} className={cn(tile, 'w-9 h-9')}><X className="w-4 h-4" /></button></p>}
            {message && <div className="absolute z-10 left-3 right-3 bottom-9 max-w-md mx-auto">{message}</div>}
            <Pops side={you} />
          </main>

          <div className="max-lg:contents lg:w-[300px] shrink-0 lg:flex flex-col gap-1">
            {panel && (
              <aside aria-label={{ order: 'Order', drawings: 'Drawings', keys: 'Shortcuts' }[panel]} className="z-30 bg-arena rounded-md flex flex-col overflow-hidden max-lg:absolute max-lg:inset-x-0 max-lg:bottom-0 max-lg:max-h-[75%] max-lg:border max-lg:border-arena-line max-lg:arena-in lg:flex-1 lg:min-h-0">
                <header className="flex items-center justify-between pl-4 pr-2 h-11 border-b shrink-0"><h2 className="font-semibold text-[15px]">{{ order: 'Trade', drawings: 'Drawings', keys: 'Shortcuts' }[panel]}</h2><button type="button" aria-label="Close panel" onClick={() => setPanel(null)} className={cn(tile, 'w-9 h-9')}><X className="w-5 h-5" strokeWidth={1.5} /></button></header>
                <div className="flex-1 min-h-0 overflow-y-auto p-3.5">
                  {panel === 'order' && (
                    <>
                      <OrderPanel {...{ battle, close, plan, setPlan, cancelPlan, startPlan, place, act, busy: busy || over }} />
                      <h3 className="mt-5 pt-4 border-t font-semibold">Your trades</h3>
                      <p className="mt-0.5 mb-2 text-arena-muted">{you.counted >= rules.min_trades ? 'Enough trades for a win to count.' : `${you.counted} of ${rules.min_trades} trades needed for a win to count. Hold each for at least one candle.`}</p>
                      <TradeList side={{ ...you, position: null, pending: null }} battle={battle} hidden empty="" />
                    </>
                  )}
                  {panel === 'drawings' && (list.length ? (
                    <ul className="-mx-2">{list.map((d) => (
                      <li key={d.id} className={cn('flex items-center rounded', picked?.id === d.id ? 'bg-[#2962ff33]' : 'hover:bg-arena-raised')}>
                        <button type="button" onClick={() => chart.current.select(d.id)} className="flex-1 min-w-0 h-10 px-2 flex items-center gap-2 text-left arena-focus -outline-offset-2"><Icon name={TOOLS[d.kind]?.icon} /><span className="truncate">{d.text || TOOLS[d.kind]?.label || d.kind}</span></button>
                        <button type="button" aria-label="Delete drawing" onClick={() => chart.current.remove(d.id)} className={cn(tile, 'w-9 h-9 text-arena-muted')}><Trash2 className="w-4 h-4" /></button>
                      </li>
                    ))}</ul>
                  ) : <p className="text-arena-muted">Nothing drawn yet. Pick a tool on the left.</p>)}
                  {panel === 'keys' && <Keys />}
                </div>
              </aside>
            )}
            {!desk && <BotWindow battle={battle} view={view} playing={playing} onOpen={() => setDesk(true)} tight={Boolean(plan)} className={cn('max-lg:absolute max-lg:z-[15] max-lg:right-[72px] max-lg:top-11 max-lg:w-[206px] max-lg:border max-lg:border-arena-ai/50 max-lg:shadow-[0_8px_28px_rgba(0,0,0,0.55)]', panel ? 'shrink-0' : 'lg:flex-1')} />}
          </div>
          <nav aria-label="Panels" className="hidden lg:flex w-[45px] bg-arena rounded-md flex-col items-center gap-1 py-1.5 shrink-0">
            {[['order', 'Trade', ClipboardList], ['drawings', 'Drawings', Layers], ['keys', 'Shortcuts', Keyboard]].map(([id, name, Glyph]) => <button key={id} type="button" title={name} aria-label={name} aria-pressed={panel === id} onClick={() => setPanel(panel === id ? null : id)} className={cn(tile, 'w-9 h-9', panel === id && on)}><Glyph className="w-5 h-5" strokeWidth={1.5} /></button>)}
          </nav>

          {desk && <BotDesk battle={battle} view={view} playing={playing} onClose={() => setDesk(false)} />}
        </div>

        <ReplayBar {...{ battle, close, playing, setPlaying, speed, setSpeed, step, startPlan, over, chart }} scale={layout.scale} setScale={(scale) => change({ scale })} openOrder={() => setPanel(panel === 'order' ? null : 'order')} />
      </div>
      {finding && <IndicatorDialog studies={studies} add={addStudy} favorites={layout.favorites} setFavorites={(favorites) => change({ favorites })} onClose={() => setFinding(false)} />}
      {edited && <StudySettings study={edited} onChange={(inputs) => change({ studies: studies.map((s) => (s.key === settingUp ? { ...s, inputs } : s)) })} onClose={() => setSettingUp(null)} />}
    </div>
  );
}

const MAC = /Mac/.test(navigator.userAgent);
const KEYS = [['Space or →', 'Next candle'], ['P', 'Play or pause'], ['B', 'Buy'], ['S', 'Sell'], ['Enter', 'Place the order'], ['C', 'Close the trade'], ['/', 'Indicators'], [MAC ? '⌘ Z' : 'Ctrl Z', 'Undo a drawing'], ['Delete', 'Remove the picked drawing'], ['Esc', 'Cancel'], ...Object.values(TOOLS).filter((t) => t.key).map((t) => [MAC ? t.key.replace('Alt', '⌥') : t.key, t.label])];
const Keys = () => <dl>{KEYS.map(([key, what]) => <div key={key} className="flex items-center justify-between h-9"><dt className="order-2"><kbd className="px-2 py-1 rounded border border-arena-line bg-arena-panel font-sans text-xs">{key}</kbd></dt><dd className="text-arena-muted">{what}</dd></div>)}</dl>;

/** The result of each trade, floated over the chart as it closes. */
function Pops({ side }) {
  const seen = useRef(side.trades.length);
  const [pop, setPop] = useState(null);
  useEffect(() => {
    if (side.trades.length <= seen.current) return;
    seen.current = side.trades.length;
    const t = side.trades[side.trades.length - 1];
    setPop({ n: side.trades.length, pnl: t.pnl, r: t.r });
    cue(t.pnl >= 0 ? 'gain' : 'loss');
  }, [side.trades]);
  useEffect(() => { if (!pop) return; const t = setTimeout(() => setPop(null), 2400); return () => clearTimeout(t); }, [pop]);
  if (!pop) return null;
  return <p key={pop.n} className={cn('arena-pop absolute left-1/2 top-[18%] z-10 w-max -ml-20 px-4 py-2 rounded font-bold text-lg tabular-nums text-arena pointer-events-none', pop.pnl >= 0 ? 'bg-arena-up' : 'bg-arena-down')}>{pop.pnl > 0 ? '+' : ''}{money(pop.pnl)} <span className="text-sm font-semibold">{pop.r > 0 ? '+' : pop.r < 0 ? '−' : ''}{Math.abs(pop.r).toFixed(1)}R</span></p>;
}
