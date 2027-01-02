import { cn } from '../../utils/cn';

/** A light that travels round the edge. From Magic UI (MIT), magicui.design/docs/components/shine-border. */
export default function ShineBorder({ width = 2, seconds = 9, colors, className }) {
  const mask = 'linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0)';
  return <div aria-hidden="true" className={cn('shine pointer-events-none absolute inset-0 rounded-[inherit]', className)} style={{ padding: width, animationDuration: `${seconds}s`, backgroundImage: `radial-gradient(transparent, transparent, ${colors.join(',')}, transparent, transparent)`, backgroundSize: '300% 300%', mask, WebkitMask: mask, WebkitMaskComposite: 'xor', maskComposite: 'exclude' }} />;
}
