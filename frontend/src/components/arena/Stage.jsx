import { useMemo } from 'react';
import { COLORS } from './chartKit';

const COUNT = 46;
const STEP = 15;
const [WIDTH, HEIGHT] = [COUNT * STEP, 400];

/** An example chart, the same each time. It ends half way up, where the player takes over. */
function example() {
  let seed = 11;
  const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  let price = 0;
  const bars = Array.from({ length: COUNT }, (_, i) => {
    const open = price;
    price += (random() - 0.5) * 34 + Math.sin(i / 6.5) * 9;
    return [open, Math.max(open, price) + random() * 13, Math.min(open, price) - random() * 13, price];
  });
  return bars.map((b) => b.map((v) => HEIGHT / 2 - (v - price)));
}

/** The past, up to the line where the battle starts. */
export function Past() {
  const bars = useMemo(example, []);
  return (
    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="xMaxYMid slice" className="absolute inset-y-0 right-0 w-full max-lg:max-w-[310px] h-full [mask-image:linear-gradient(to_right,transparent,black_45%)]" aria-hidden="true">
      {bars.map(([open, high, low, close], i) => {
        const color = close <= open ? COLORS.up : COLORS.down;
        const x = i * STEP + STEP / 2;
        return <g key={i} className="stage-candle" style={{ animationDelay: `${i * 16}ms` }} fill={color}><rect x={x - 0.75} y={high} width="1.5" height={low - high} /><rect x={x - 5} y={Math.min(open, close)} width="10" height={Math.max(Math.abs(close - open), 1.5)} /></g>;
      })}
    </svg>
  );
}
