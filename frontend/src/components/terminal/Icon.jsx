import { cn } from '../../utils/cn';

// Icons from OpenTrader (MIT, see assets/tv/LICENSE), by file name.
const files = import.meta.glob('../../assets/tv/*.svg', { query: '?raw', import: 'default', eager: true });
const icons = Object.fromEntries(Object.entries(files).map(([path, svg]) => [path.split('/').pop().slice(0, -4), svg]));

export default function Icon({ name, size = 28, className }) {
  return <span aria-hidden="true" style={{ width: size, height: size }} className={cn('inline-block shrink-0 [&>svg]:w-full [&>svg]:h-full', className)} dangerouslySetInnerHTML={{ __html: icons[name] || '' }} />;
}
