'use client';

import { TradingMode } from '@/shared/types/stock';
import { MODE_META } from '@/shared/utils/scoring';

const MODES: TradingMode[] = ['SWING', 'POSITION', 'LONG_TERM'];

// Segment widths are proportional to log10(days) so the dial visually
// encodes what it controls — a genuinely wider band for a longer horizon,
// not three equal buttons with a mode name printed on them.
const logDays = MODES.map((m) => Math.log10(MODE_META[m].days));
const minLog = Math.min(...logDays);
const spans = logDays.map((v) => v - minLog + 1); // +1 floor so swing keeps visible width
const totalSpan = spans.reduce((a, b) => a + b, 0);

export function ModeSwitcher({
  selected,
  onChange,
}: {
  selected: TradingMode;
  onChange: (mode: TradingMode) => void;
}) {
  return (
    <div
      role="tablist"
      aria-label="Trading mode"
      className="flex h-11 w-full overflow-hidden rounded border border-hairline bg-surface"
    >
      {MODES.map((mode, i) => {
        const meta = MODE_META[mode];
        const isActive = mode === selected;
        const widthPct = (spans[i] / totalSpan) * 100;
        return (
          <button
            key={mode}
            role="tab"
            aria-selected={isActive}
            onClick={() => onChange(mode)}
            style={{ width: `${widthPct}%` }}
            className={[
              'group relative flex flex-col items-start justify-center px-3 transition-colors',
              'focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus focus-visible:outline-offset-[-2px]',
              isActive ? 'bg-raised' : 'hover:bg-raised/50',
              i > 0 ? 'border-l border-hairline' : '',
            ].join(' ')}
          >
            {isActive && <span className="absolute inset-x-0 top-0 h-[2px] bg-focus" />}
            <span
              className={`font-display text-sm font-medium ${isActive ? 'text-text-primary' : 'text-text-secondary'}`}
            >
              {meta.label}
            </span>
            <span className="font-mono text-[10px] uppercase tracking-wide text-text-muted">
              {meta.horizon}
            </span>
          </button>
        );
      })}
    </div>
  );
}
