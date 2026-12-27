import { cn } from '../../utils/cn';

const tones = {
  neutral: 'bg-bg-subtle text-text-secondary',
  accent: 'bg-accent-soft text-accent',
  red: 'bg-accent-red/10 text-accent-red',
  amber: 'bg-accent-gold/25 text-accent-amber',
};

export default function Badge({ tone = 'neutral', className, children, dot: _dot, ...props }) {
  return (
    <span
      className={cn('inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-xs font-medium whitespace-nowrap', tones[tone], className)}
      {...props}
    >
      {children}
    </span>
  );
}
