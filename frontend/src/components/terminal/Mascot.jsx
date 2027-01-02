import { cn } from '../../utils/cn';

/** The AI: a candle with a face. It looks up when it wants to buy and down when it wants to sell. */
export default function Mascot({ act = 'wait', className }) {
  const look = { buy: -3, sell: 3, close: 2 }[act] || 0;
  return (
    <svg viewBox="0 0 64 92" className={cn('bot', className)} aria-hidden="true">
      <path d="M32 2v14M32 76v14" stroke="#ffb04a" strokeWidth="5" strokeLinecap="round" />
      <rect x="8" y="15" width="48" height="62" rx="7" fill="#ffb04a" />
      <rect x="14" y="27" width="36" height="25" rx="5" fill="#171717" />
      {act === 'out' ? <path d="m21 35 8 8m0-8-8 8m14-8 8 8m0-8-8 8" stroke="#ffe2b8" strokeWidth="3" strokeLinecap="round" /> : (
        <g className="bot-eyes" style={{ transform: `translateY(${look}px)` }} fill="#ffe2b8"><rect x="22" y="33" width="6" height="12" rx="3" /><rect x="36" y="33" width="6" height="12" rx="3" /></g>
      )}
      <path d={['buy', 'hold', 'target'].includes(act) ? 'M25 62q7 6 14 0' : ['close', 'out'].includes(act) ? 'M25 65q7-5 14 0' : 'M26 63h12'} stroke="#171717" strokeWidth="3" strokeLinecap="round" fill="none" />
    </svg>
  );
}
