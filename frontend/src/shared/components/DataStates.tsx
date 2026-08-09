import { actionToColor, colors } from '@/styles/theme';
import { RecommendationAction } from '@/shared/types/stock';

/** Skeleton block — pass className to size it (e.g. "h-4 w-24"). */
export function Skeleton({ className = '' }: { className?: string }) {
  return (
    <div
      className={`animate-pulse rounded-sm bg-hairline/60 ${className}`}
      aria-hidden="true"
    />
  );
}

/** Standard error state for any panel — includes retry affordance. */
export function ErrorState({
  message = 'Could not load this data.',
  onRetry,
}: {
  message?: string;
  onRetry?: () => void;
}) {
  return (
    <div className="flex flex-col items-start gap-2 rounded border border-avoid/30 bg-avoid/5 p-4">
      <p className="font-mono text-sm text-avoid">⚠ {message}</p>
      {onRetry && (
        <button
          onClick={onRetry}
          className="rounded-sm border border-avoid/40 px-3 py-1 text-xs font-medium text-avoid transition hover:bg-avoid/10 focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus"
        >
          Retry
        </button>
      )}
    </div>
  );
}

/** Empty state — used when a query succeeds but returns nothing. */
export function EmptyState({ title, hint }: { title: string; hint?: string }) {
  return (
    <div className="flex flex-col items-start gap-1 rounded border border-hairline bg-surface p-6">
      <p className="font-display text-sm text-text-secondary">{title}</p>
      {hint && <p className="text-xs text-text-muted">{hint}</p>}
    </div>
  );
}

/** Small pill showing BUY / HOLD / AVOID, colored by action. */
export function ActionBadge({ action }: { action: RecommendationAction }) {
  const color = actionToColor(action);
  return (
    <span
      className="rounded-sm px-2 py-0.5 font-mono text-xs font-semibold tracking-wide"
      style={{ color, backgroundColor: `${color}1A`, border: `1px solid ${color}4D` }}
    >
      {action}
    </span>
  );
}

/** Thin horizontal score bar (0-100), colored by score band. */
export function ScoreBar({ score, colorOverride }: { score: number; colorOverride?: string }) {
  const color = colorOverride ?? (score >= 70 ? colors.signal.buy : score >= 45 ? colors.signal.hold : colors.signal.avoid);
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-hairline">
      <div
        className="h-full rounded-full transition-all"
        style={{ width: `${Math.max(0, Math.min(100, score))}%`, backgroundColor: color }}
      />
    </div>
  );
}
