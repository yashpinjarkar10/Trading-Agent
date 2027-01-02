const shade = (name) => `rgb(var(--${name}) / <alpha-value>)`;

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        // Set in styles/index.css.
        bg: { DEFAULT: shade('bg'), elevated: shade('bg-elevated'), subtle: shade('bg-subtle') },
        border: { DEFAULT: shade('border'), strong: shade('border-strong') },
        text: { primary: shade('text'), secondary: shade('text-secondary'), muted: shade('text-muted') },
        // Green and red are kept for prices only.
        accent: {
          DEFAULT: shade('accent'), fill: shade('accent-fill'), press: shade('accent-press'), soft: shade('accent-soft'),
          gold: shade('accent-gold'), green: shade('up'), red: shade('down'), amber: '#8a5a00',
        },
        // Battle looks like a trading terminal. Blue is always the human, amber always the AI.
        arena: {
          DEFAULT: '#0f0f0f', panel: '#171717', raised: '#262626', line: '#333333',
          text: '#dbdbdb', muted: '#9a9a9a', you: '#5b8cff', ai: '#ffb04a', up: '#22ab94', down: '#f7525f',
        },
      },
      fontFamily: {
        sans: ['"Schibsted Grotesk"', 'system-ui', 'sans-serif'],
        serif: ['"Source Serif 4"', 'Georgia', 'serif'],
      },
    },
  },
  plugins: [],
};
