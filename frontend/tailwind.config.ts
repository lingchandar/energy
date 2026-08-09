import type { Config } from 'tailwindcss';

const config: Config = {
  darkMode: 'class',
  content: ['./src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        void: '#0A0D12',
        surface: '#10141C',
        raised: '#161B24',
        overlay: '#1D2330',
        hairline: '#232935',
        'text-primary': '#E8EBF0',
        'text-secondary': '#A6AFBF',
        'text-muted': '#6B7688',
        buy: '#2FE6A8',
        hold: '#E8B339',
        avoid: '#FF5D5D',
        focus: '#5B8DEF',
      },
      fontFamily: {
        display: ['Space Grotesk', 'sans-serif'],
        body: ['Inter', 'sans-serif'],
        mono: ['IBM Plex Mono', 'monospace'],
      },
      borderRadius: {
        sm: '4px',
        DEFAULT: '6px',
      },
    },
  },
  plugins: [],
};

export default config;
