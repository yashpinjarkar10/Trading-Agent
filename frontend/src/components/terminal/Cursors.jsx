import { useEffect, useMemo, useRef } from 'react';
import { cn } from '../../utils/cn';
import { calm } from '../arena/motion';
import { CHECKS, VOTE } from './bot';
import { MOVES, along, measure } from './hands';

const IDS = Object.keys(CHECKS);
const AI = '#ffb04a';
const ease = (t) => t * t * (3 - 2 * t);
const part = (t, from, to) => Math.max(0, Math.min(1, (t - from) / (to - from)));
// One job: out to the chart, the measuring, a look at the answer, then over to its row to vote
const [OUT, DONE, READ] = [0.16, 0.6, 0.78];

/**
 * The AI's hands. Each candle sends six, one per check: a hand goes to the part
 * of the chart its check reads, draws what it measures there, shows the answer
 * and files it in its row. In quiet moments one hand at a time goes over its
 * work again. `say(id)` is called as each answer is found, `say('order')` when
 * they are all in.
 */
export default function Cursors({ root, hub, spy, bars, mind, order, candle, playing, say, small }) {
  const canvas = useRef(null);
  const facts = useMemo(() => measure(bars), [bars]);
  const now = useRef({});
  now.current = { facts, mind, order, playing, say };
  const plan = useRef({ jobs: [], queue: [], fresh: false, again: 0, next: 0 });

  // A new candle: check everything. An order or an exit gets its own hand, straight away.
  useEffect(() => {
    plan.current.fresh = true;
    if (['buy', 'sell', 'close'].includes(now.current.mind?.act)) plan.current.deed = now.current.mind.act;
  }, [candle]);

  useEffect(() => {
    if (calm()) return undefined;
    const g = canvas.current.getContext('2d');
    let frame;
    const spot = (name, b) => { const el = root.current.querySelector(`[data-spot="${name}"]`); const r = el?.getBoundingClientRect(); return r && { x: r.left - b.left, y: r.top - b.top, w: r.width, h: r.height, el }; };

    const launch = (t, p) => {
      const { playing: fast } = now.current;
      if (p.deed) { p.jobs.push({ id: 'order', deed: p.deed, t0: t, ms: 1700 }); p.deed = null; }
      if (p.fresh && !p.queue.length) { p.fresh = false; p.round = true; p.queue = [...IDS]; p.next = Math.max(t, p.next); }
      if (t < p.next) return;
      if (p.queue.length) {
        if (p.jobs.some((j) => j.id === p.queue[0])) return;
        p.jobs.push({ id: p.queue.shift(), t0: t, ms: fast ? 1250 : 1900, tell: true, last: !p.queue.length });
        p.next = t + (fast ? 320 : small ? 720 : 450);
      } else if (!p.jobs.length) {
        if (p.round) { p.round = false; p.next = t + 1400; return; } // all in: a pause before going over it again
        p.jobs.push({ id: IDS[p.again % IDS.length], t0: t, ms: 2600 });
        p.again += 1;
        p.next = t + 3100;
      }
    };

    const tick = (t) => {
      frame = requestAnimationFrame(tick);
      const b = root.current.getBoundingClientRect();
      const [w, h, d] = [Math.round(b.width), Math.round(b.height), window.devicePixelRatio || 1];
      if (canvas.current.width !== Math.round(w * d) || canvas.current.height !== Math.round(h * d)) { canvas.current.width = Math.round(w * d); canvas.current.height = Math.round(h * d); }
      g.setTransform(d, 0, 0, d, 0, 0);
      g.clearRect(0, 0, w, h);
      const view = spy.current;
      const box = spot('chart', b);
      if (!view || !box?.w || !now.current.mind) return; // a phone's small card has no chart to work on
      const p = plan.current;
      launch(t, p);
      const size = view.size();
      const c = { x: (i) => view.x(i) ?? 0, y: (v) => view.y(v) ?? size.height / 2, w: size.width, h: size.height };
      const m = hub.current.getBoundingClientRect();
      const home = [m.left - b.left + m.width / 2, m.top - b.top + m.height * 0.45];

      p.jobs = p.jobs.filter((job) => {
        const at = (t - job.t0) / job.ms;
        const check = now.current.mind.checks.find((x) => x.id === job.id);
        const row = spot(job.id === 'order' ? 'ticket' : `row-${job.id}`, b);
        if (at >= 1 || (!check && job.id !== 'order')) { if (row) row.el.style.boxShadow = ''; return false; }
        const color = CHECKS[job.id]?.[1] || AI;
        const inside = ([x, y]) => [box.x + Math.max(2, Math.min(c.w - 2, x)), box.y + Math.max(2, Math.min(c.h - 2, y))];
        const move = MOVES[job.id](now.current.facts, c, color, job.deed === 'close' ? null : now.current.order);
        const work = ease(part(at, OUT, DONE));

        // what it has drawn, kept inside the chart
        g.save();
        g.beginPath(); g.rect(box.x, box.y, c.w, c.h); g.clip(); g.translate(box.x, box.y);
        g.globalAlpha = 1 - part(at, 0.86, 1);
        if (at > OUT) move.draw(g, work);
        g.restore();

        // where the hand is
        const [from, to] = [inside(move.path[0]), inside(move.path[move.path.length - 1])];
        const goal = row ? [row.x + row.w - (small ? 16 : 62), row.y + row.h / 2] : home;
        const glide = (a, z, q) => { const s = ease(q); return [a[0] + (z[0] - a[0]) * s, a[1] + (z[1] - a[1]) * s - Math.sin(s * Math.PI) * Math.min(18, Math.abs(z[0] - a[0]) * 0.08)]; };
        const [x, y] = at < OUT ? glide(home, from, at / OUT) : at < DONE ? inside(along(move.path, work).tip) : at < READ ? to : glide(to, goal, part(at, READ, 0.95));
        const seen = Math.min(part(at, 0, 0.05), 1 - part(at, 0.96, 1));

        if (at > DONE && !job.told) { job.told = true; if (job.tell) now.current.say(job.id); if (job.last) now.current.say('order'); }
        if (row) row.el.style.boxShadow = `inset ${small ? '0 -2px' : '3px 0'} ${color}`;
        if (at > 0.95 && !job.filed && row) { job.filed = true; row.el.animate([{ backgroundColor: `${color}55` }, { backgroundColor: 'transparent' }], { duration: 500 }); }

        // the arm
        g.globalAlpha = seen * 0.55; g.strokeStyle = color; g.lineWidth = 1.5; g.lineCap = 'round';
        const sag = (small ? 6 : 20) + Math.abs(x - home[0]) * 0.08;
        g.beginPath(); g.moveTo(...home); g.bezierCurveTo(home[0] + (x - home[0]) * 0.3, home[1] + sag, x - (x - home[0]) * 0.25, y + sag, x + 3, y + 5); g.stroke();
        // a click as it starts, as it finishes and as it files
        [OUT, DONE, 0.95].forEach((when) => { const q = part(at, when, when + 0.1); if (q > 0 && q < 1) { g.globalAlpha = 1 - q; g.lineWidth = 2; g.beginPath(); g.arc(x, y, 3 + q * 11, 0, 7); g.stroke(); } });
        // the cursor
        const s = small ? 0.85 : 1.1;
        g.globalAlpha = seen; g.fillStyle = color; g.strokeStyle = '#0f0f0f'; g.lineWidth = 1.2; g.lineJoin = 'round';
        g.beginPath(); [[0, 0], [0, 14], [4, 10.4], [6.6, 15.8], [9.2, 14.6], [6.6, 9.3], [12, 9.3]].forEach(([px, py], i) => (i ? g.lineTo(x + px * s, y + py * s) : g.moveTo(x, y))); g.closePath(); g.fill(); g.stroke();
        // its name while it works, then its answer
        const answer = at > DONE;
        const text = job.id === 'order' ? { buy: 'Buying', sell: 'Selling', close: 'Closing the trade' }[job.deed] : answer ? check.says : CHECKS[job.id][0];
        const vote = answer && check?.vote ? VOTE[check.vote][0] : '';
        g.font = `600 ${small ? 10.5 : 12}px -apple-system, BlinkMacSystemFont, 'Trebuchet MS', sans-serif`;
        g.textBaseline = 'middle';
        const tall = small ? 17 : 21;
        const [tw, vw] = [g.measureText(text).width + 12, vote ? g.measureText(vote).width + 12 : 0];
        const left = Math.max(4, Math.min(w - tw - vw - 4, x + 12 * s));
        const top = Math.min(h - tall - 4, y + 15 * s);
        g.beginPath(); g.roundRect(left, top, tw + vw, tall, 4); g.fill();
        if (vote) { g.fillStyle = check.vote > 0 ? '#22ab94' : '#f7525f'; g.beginPath(); g.roundRect(left + tw, top, vw, tall, [0, 4, 4, 0]); g.fill(); }
        g.fillStyle = '#0f0f0f'; g.fillText(text, left + 6, top + tall / 2 + 0.5);
        if (vote) g.fillText(vote, left + tw + 6, top + tall / 2 + 0.5);
        g.globalAlpha = 1;
        return true;
      });
    };
    frame = requestAnimationFrame(tick);
    const box = root.current;
    return () => { cancelAnimationFrame(frame); box?.querySelectorAll('[data-spot]').forEach((el) => { el.style.boxShadow = ''; }); };
  }, [root, hub, spy, small]);

  if (calm()) return null;
  return <canvas ref={canvas} aria-hidden="true" className={cn(!small && 'hidden lg:block', 'absolute inset-0 z-10 w-full h-full pointer-events-none')} />;
}
