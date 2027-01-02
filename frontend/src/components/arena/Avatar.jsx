import { createAvatar } from '@dicebear/core';
import * as lorelei from '@dicebear/lorelei';
import { Crown } from 'lucide-react';
import { cn } from '../../utils/cn';

const SKIES = [['#7fa8ff', '#2b4fb0'], ['#c3a1ff', '#6238a8'], ['#7ddcc9', '#1f7769'], ['#ff9db5', '#a8365a'], ['#ffc78a', '#b0641c'], ['#a9c0d1', '#4a6274'], ['#cfe08a', '#68842a']];
export const METALS = { 1: ['#ffe9a3', '#e0a52c', '#8a5a10'], 2: ['#f6f8fb', '#aeb8c6', '#5d6877'], 3: ['#f7c19a', '#c47840', '#6e3a17'] };
const portraits = new Map();
const portrait = (id) => {
  if (!portraits.has(id)) portraits.set(id, createAvatar(lorelei, { seed: id }).toDataUri());
  return portraits.get(id);
};

/** A player's portrait (Lorelei, by DiceBear). The id picks it, so it never changes. `place` 1 to 3 adds a ring of that metal and its emblem. */
export default function Avatar({ id, place, className }) {
  let n = 0;
  for (const c of id) n = (n * 31 + c.charCodeAt(0)) >>> 0;
  const [light, dark] = SKIES[n % SKIES.length];
  const metal = METALS[place];
  return (
    <span aria-hidden="true" className={cn('relative inline-block shrink-0 aspect-square', className)}>
      {metal && <span className="absolute inset-0 rounded-full" style={{ background: `conic-gradient(from 210deg, ${metal[2]}, ${metal[0]}, ${metal[1]}, ${metal[2]}, ${metal[1]}, ${metal[0]}, ${metal[2]})`, boxShadow: `0 0 36px ${metal[1]}55` }} />}
      <span className={cn('absolute rounded-full overflow-hidden', metal ? 'inset-[5%]' : 'inset-0')} style={{ background: `linear-gradient(${light}, ${dark})` }}><img src={portrait(id)} alt="" draggable="false" className="w-full h-full" /></span>
      {place === 1 && <Crown className="absolute left-1/2 -translate-x-1/2 bottom-[102%] w-[30%] h-auto" color={metal[1]} fill={metal[1]} strokeWidth={1.5} />}
      {metal && <img src={`/ranks/${['first', 'second', 'third'][place - 1]}.svg`} alt="" draggable="false" className="absolute left-1/2 -translate-x-1/2 top-[80%] h-[38%] max-w-none drop-shadow-[0_3px_5px_rgba(0,0,0,0.7)]" />}
    </span>
  );
}
