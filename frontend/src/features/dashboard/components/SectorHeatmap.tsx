'use client';

import { SectorPerformance } from '@/shared/types/stock';
import { formatPercent } from '@/shared/utils/formatters';
import { Skeleton, ErrorState, EmptyState } from '@/shared/components/DataStates';

interface Props {
  sectors: SectorPerformance[];
  status: 'idle' | 'loading' | 'success' | 'error';
  error: string | null;
  onRetry: () => void;
}

// Maps -5%..+5% change to a green->neutral->red intensity band.
function heatColor(changePercent: number): string {
  const clamped = Math.max(-5, Math.min(5, changePercent));
  if (clamped >= 0) {
    const intensity = clamped / 5; // 0 → surface, 1 → strong buy
    return `rgba(47, 230, 168, ${0.08 + intensity * 0.32})`;
  }
  const intensity = Math.abs(clamped) / 5;
  return `rgba(255, 93, 93, ${0.08 + intensity * 0.32})`;
}

export function SectorHeatmap({ sectors, status, error, onRetry }: Props) {
  if (status === 'error') return <ErrorState message={error ?? 'Could not load sector data.'} onRetry={onRetry} />;

  if (status === 'loading' || status === 'idle') {
    return (
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        {Array.from({ length: 6 }).map((_, i) => (
          <Skeleton key={i} className="h-20 w-full" />
        ))}
      </div>
    );
  }

  if (sectors.length === 0) {
    return <EmptyState title="No sector data yet" hint="Check back once today's session data lands." />;
  }

  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
      {sectors.map((s) => (
        <div
          key={s.sector}
          className="flex flex-col justify-between rounded border border-hairline p-3"
          style={{ backgroundColor: heatColor(s.avgChangePercent) }}
        >
          <span className="font-body text-xs font-medium text-text-primary">{s.sector}</span>
          <div className="mt-2 flex items-end justify-between">
            <span className="font-mono text-lg font-semibold text-text-primary">
              {formatPercent(s.avgChangePercent)}
            </span>
            <span className="font-mono text-[10px] text-text-muted">{s.stockCount} stks</span>
          </div>
          <span className="mt-1 truncate font-mono text-[10px] text-text-muted">Top: {s.topStock}</span>
        </div>
      ))}
    </div>
  );
}
