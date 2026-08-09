/**
 * QuantAlpha design tokens.
 * Trading-terminal aesthetic: dense, dark, low-chroma surfaces with a
 * narrow set of high-signal accent colors reserved for score/action states.
 */

export const colors = {
  bg: {
    void: '#0A0D12',      // page background
    surface: '#10141C',   // panels/cards
    raised: '#161B24',    // hovered rows, popovers
    overlay: '#1D2330',   // modals
  },
  border: {
    hairline: '#232935',
    focus: '#5B8DEF',
  },
  text: {
    primary: '#E8EBF0',
    secondary: '#A6AFBF',
    muted: '#6B7688',
  },
  signal: {
    buy: '#2FE6A8',    // phosphor teal-green
    hold: '#E8B339',   // amber
    avoid: '#FF5D5D',  // signal red
    focus: '#5B8DEF',  // interactive blue
  },
} as const;

export const fonts = {
  display: "'Space Grotesk', sans-serif", // headers, mode labels
  body: "'Inter', sans-serif",             // UI copy
  mono: "'IBM Plex Mono', monospace",      // tickers, prices, scores
} as const;

/** Maps a 0-100 engine/overall score to a signal color for bars/badges. */
export function scoreToColor(score: number): string {
  if (score >= 70) return colors.signal.buy;
  if (score >= 45) return colors.signal.hold;
  return colors.signal.avoid;
}

export function actionToColor(action: 'BUY' | 'HOLD' | 'AVOID'): string {
  return { BUY: colors.signal.buy, HOLD: colors.signal.hold, AVOID: colors.signal.avoid }[action];
}
