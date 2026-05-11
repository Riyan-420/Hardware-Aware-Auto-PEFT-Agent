/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        accent:   '#38bdf8',
        surface:  '#0d0d0d',
        card:     'rgba(255,255,255,0.03)',
        border:   'rgba(255,255,255,0.08)',
        muted:    '#555',
        success:  '#34d399',
        warning:  '#fb923c',
        danger:   '#f87171',
        gold:     '#f59e0b',
      },
      fontFamily: {
        display: ['Space Grotesk', 'sans-serif'],
        sans:    ['Inter', 'sans-serif'],
        mono:    ['"JetBrains Mono"', 'monospace'],
      },
      animation: {
        'pulse-slow':  'pulse 4s cubic-bezier(0.4,0,0.6,1) infinite',
        'spin-slow':   'spin 8s linear infinite',
        'grad-shift':  'gradShift 10s ease-in-out infinite',
        'orb-float':   'orbFloat 6s ease-in-out infinite',
        'scan':        'scan 3s ease-in-out infinite',
      },
      keyframes: {
        gradShift: {
          '0%,100%': { transform: 'translate(0%,0%) scale(1)' },
          '33%':     { transform: 'translate(4%,3%) scale(1.08)' },
          '66%':     { transform: 'translate(-3%,4%) scale(0.95)' },
        },
        orbFloat: {
          '0%,100%': { transform: 'translateY(0px)' },
          '50%':     { transform: 'translateY(-20px)' },
        },
        scan: {
          '0%':   { transform: 'translateY(-100%)' },
          '100%': { transform: 'translateY(100%)' },
        },
      },
    },
  },
  plugins: [],
};
