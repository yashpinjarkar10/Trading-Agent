import { cn } from '../../utils/cn';

const COLORS = { Bronze: '#d98a5b', Silver: '#c3cbd6', Gold: '#f0bd45', Platinum: '#7fe0d6', Diamond: '#7ea8ff' };

/** A tier's emblem (RhosGFX Vector Ranks). */
export const Emblem = ({ name, className }) => <img src={`/ranks/${name.toLowerCase()}.svg`} alt="" draggable="false" className={cn('shrink-0 object-contain', className)} />;

export function Tier({ name, className }) {
  return <span className={cn('inline-flex items-center gap-1.5 whitespace-nowrap', className)} style={{ color: COLORS[name] }}><Emblem name={name} className="h-[1.5em] w-[1.6em]" />{name}</span>;
}

/** How far the next tier is. */
export function Progress({ me: { elo, tier: { name, from, next } } }) {
  if (!next) return <p className="text-arena-muted">The top tier. Stay above {from} to keep it.</p>;
  const low = Math.max(from, next.from - 100); // Bronze starts at 0, which would leave its bar always full
  const done = Math.max(3, Math.min(100, ((elo - low) / (next.from - low)) * 100));
  return (
    <div>
      <div className="flex items-center gap-3">
        <div className="flex-1 h-2.5 rounded-full bg-arena-line overflow-hidden"><div className="h-full rounded-full" style={{ width: `${done}%`, background: `linear-gradient(90deg, ${COLORS[name]}88, ${COLORS[name]})` }} /></div>
        <Emblem name={next.name} className="h-8 w-9" />
      </div>
      <p className="mt-1 text-arena-muted"><b className="text-arena-text">{next.from - elo} points</b> to {next.name}</p>
    </div>
  );
}
