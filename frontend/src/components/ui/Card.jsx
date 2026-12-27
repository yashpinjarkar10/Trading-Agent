import { cn } from '../../utils/cn';

export function Card({ className, children, ...props }) {
  return <section className={cn('border rounded-lg bg-bg', className)} {...props}>{children}</section>;
}

export function CardHeader({ className, children, ...props }) {
  return (
    <div className={cn('flex items-center justify-between gap-3 px-4 pt-4 pb-2', className)} {...props}>
      {children}
    </div>
  );
}

export function CardTitle({ className, children, icon: _icon, ...props }) {
  return <h2 className={cn('font-bold text-text-primary', className)} {...props}>{children}</h2>;
}

export function CardBody({ className, children, ...props }) {
  return <div className={cn('px-4 pb-4 pt-2', className)} {...props}>{children}</div>;
}
