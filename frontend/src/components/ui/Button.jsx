import { forwardRef } from 'react';
import { cn } from '../../utils/cn';

const variants = {
  primary: 'bg-accent-fill text-white font-semibold hover:bg-accent-press',
  secondary: 'border border-border-strong text-text-primary hover:bg-bg-subtle',
  ghost: 'text-text-secondary hover:text-text-primary hover:bg-bg-subtle',
};

const sizes = {
  sm: 'h-8 px-2.5 text-sm gap-1.5',
  md: 'h-10 px-4 text-sm gap-2',
  icon: 'h-9 w-9',
};

const Button = forwardRef(function Button(
  { variant = 'primary', size = 'md', className, children, ...props },
  ref,
) {
  return (
    <button
      ref={ref}
      className={cn(
        'inline-flex items-center justify-center rounded transition-colors focus-ring disabled:opacity-45 disabled:pointer-events-none whitespace-nowrap',
        variants[variant],
        sizes[size],
        className,
      )}
      {...props}
    >
      {children}
    </button>
  );
});

export default Button;
