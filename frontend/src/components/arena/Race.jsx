import { COLORS } from './chartKit';
import { pct } from './bits';
import { cn } from '../../utils/cn';

/** Both accounts through the battle. The gap between them has the colour of whoever was ahead. */
export default function Race({ battle, names }) {
  const { you: { curve: you }, ai: { curve: ai }, rules: { start, target, max_loss: loss } } = battle;
  const count = Math.min(you.length, ai.length);
  const back = (v) => (v / start - 1) * 100;
  const [mine, theirs] = [you, ai].map((c) => c.slice(0, count).map(back));
  const all = [0, ...mine, ...theirs];
  const top = Math.max(...all);
  const low = Math.min(...all);
  const room = (top - low || 1) * 0.1;
  const y = (v) => ((top + room - v) / (top - low + 2 * room)) * 100;
  const x = (i) => (i / Math.max(count - 1, 1)) * 100;
  const line = (c) => c.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(2)} ${y(v).toFixed(2)}`).join('');
  // Cut where the two lines cross, so each piece has one leader
  const gaps = { you: '', ai: '' };
  for (let i = 1; i < count; i += 1) {
    const [a, b] = [mine[i - 1] - theirs[i - 1], mine[i] - theirs[i]];
    const piece = (x1, m1, t1, x2, m2, t2, who) => { gaps[who] += `M${x1.toFixed(2)} ${y(m1).toFixed(2)}L${x2.toFixed(2)} ${y(m2).toFixed(2)}L${x2.toFixed(2)} ${y(t2).toFixed(2)}L${x1.toFixed(2)} ${y(t1).toFixed(2)}Z`; };
    if (a * b < 0) {
      const part = a / (a - b);
      const at = x(i - 1 + part);
      const meet = mine[i - 1] + (mine[i] - mine[i - 1]) * part;
      piece(x(i - 1), mine[i - 1], theirs[i - 1], at, meet, meet, a > 0 ? 'you' : 'ai');
      piece(at, meet, meet, x(i), mine[i], theirs[i], b > 0 ? 'you' : 'ai');
    } else piece(x(i - 1), mine[i - 1], theirs[i - 1], x(i), mine[i], theirs[i], a + b >= 0 ? 'you' : 'ai');
  }
  const ends = [['you', mine[count - 1], names.you, 'text-arena-you'], ['ai', theirs[count - 1], names.ai, 'text-arena-ai']].sort((a, b) => b[1] - a[1]);
  const spots = ends.map(([, v]) => y(v));
  if (spots[1] - spots[0] < 22) { const mid = Math.max(14, Math.min(86, (spots[0] + spots[1]) / 2)); spots[0] = mid - 11; spots[1] = mid + 11; }
  const marks = [[0, 'Start'], ...(top >= target * 0.9 ? [[target, `+${target}% target`]] : []), ...(low <= -loss * 0.9 ? [[-loss, `−${loss}% max loss`]] : [])];
  const stroke = { fill: 'none', strokeWidth: 3, strokeLinejoin: 'round', strokeLinecap: 'round', vectorEffect: 'non-scaling-stroke' };
  return (
    <figure className="relative h-[260px] sm:h-[360px] pr-[112px] sm:pr-[170px]" role="img" aria-label={`${names.you} finished ${pct(mine[count - 1])}, ${names.ai} ${pct(theirs[count - 1])}`}>
      <div className="relative h-full">
        {marks.map(([v, name]) => <div key={name} className="absolute inset-x-0 border-t border-dashed" style={{ top: `${y(v)}%` }}><span className={cn('absolute left-0 text-sm text-arena-muted', v ? 'bottom-0.5' : 'top-1')}>{name}</span></div>)}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="race absolute inset-0 w-full h-full overflow-visible">
          <path d={gaps.you} fill={COLORS.you} opacity="0.22" /><path d={gaps.ai} fill={COLORS.ai} opacity="0.2" />
          <path d={line(theirs)} stroke={COLORS.ai} {...stroke} /><path d={line(mine)} stroke={COLORS.you} {...stroke} />
        </svg>
        {ends.map(([id, v, name, color], i) => (
          <p key={id} className={cn('race-end absolute left-full pl-3 sm:pl-5 -translate-y-1/2 leading-tight w-[112px] sm:w-[170px]', color)} style={{ top: `${spots[i]}%` }}><span className="block truncate text-sm sm:text-base font-semibold">{name}</span><span className="block text-2xl sm:text-4xl font-extrabold tracking-tight">{pct(v)}</span></p>
        ))}
      </div>
    </figure>
  );
}
