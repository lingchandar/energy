'use client';

import { MarketIndex } from '@/shared/types/stock';
import { formatPercent } from '@/shared/utils/formatters';
import { Skeleton, ErrorState } from '@/shared/components/DataStates';

interface Props {
  indices: MarketIndex[];
  status: 'idle' | 'loading' | 'success' | 'error';
  error: string | null;
  onRetry: () => void;
}

export function MarketOverview({ indices, status, error, onRetry }: Props) {
  if (status === 'error') {
    return <ErrorState message={error ?? 'Could not load market indices.'} onRetry={onRetry} />;
  }

  if (status === 'loading' || status === 'idle') {
    return (
      <div className="flex gap-6 border-b border-hairline pb-3">
        {[0, 1, 2].map((i) => (
          <div key={i} className="flex flex-col gap-1.5">
            <Skeleton className="h-3 w-20" />
            <Skeleton className="h-4 w-24" />
          </div>
        ))}
      </div>
    );
  }

  return (
    <div className="flex flex-wrap gap-x-8 gap-y-3 border-b border-hairline pb-3">
      {indices.map((idx) => {
        const positive = idx.changePercent >= 0;
        return (
          <div key={idx.name} className="flex flex-col">
            <span className="font-mono text-[11px] uppercase tracking-wide text-text-muted">{idx.name}</span>
            <div className="flex items-baseline gap-2">
              <span className="font-mono text-base font-medium text-text-primary">
                {idx.value.toLocaleString('en-IN')}
              </span>
              <span className={`font-mono text-xs ${positive ? 'text-buy' : 'text-avoid'}`}>
                {positive ? '▲' : '▼'} {formatPercent(idx.changePercent)}
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );
}
