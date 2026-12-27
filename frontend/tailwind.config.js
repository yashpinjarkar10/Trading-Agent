/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        bg: { DEFAULT: '#ffffff', elevated: '#ffffff', subtle: '#f7f3f6', deep: '#3b1230' },
        border: { DEFAULT: '#e4dae1', strong: '#bfaab8' },
        text: { primary: '#20131c', secondary: '#54434e', muted: '#7a6773' },
        // Plum is the brand. Green and red are kept for prices only.
        accent: {
          DEFAULT: '#7a2360',
          soft: '#f3e6ef',
          gold: '#f3b63f',
          green: '#0a7a4c',
          red: '#bf2f2a',
          amber: '#8a5a00',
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
