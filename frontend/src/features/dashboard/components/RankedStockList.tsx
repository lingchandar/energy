'use client';

import { RankedStock } from '@/shared/types/stock';
import { Skeleton, ErrorState, EmptyState } from '@/shared/components/DataStates';
import { RankedStockRow } from './RankedStockRow';

interface Props {
  rankedStocks: RankedStock[];
  status: 'idle' | 'loading' | 'success' | 'error';
  error: string | null;
  onRetry: () => void;
}

function HeaderRow() {
  return (
    <div className="grid grid-cols-[2rem_minmax(0,1.6fr)_1fr_1fr_1fr_1fr] gap-3 border-b border-hairline px-3 py-2 font-mono text-[11px] uppercase tracking-wide text-text-muted">
      <span>#</span>
      <span>Symbol</span>
      <span>Price</span>
      <span>9 Engines</span>
      <span>Score</span>
      <span className="text-right">Signal</span>
    </div>
  );
}

export function RankedStockList({ rankedStocks, status, error, onRetry }: Props) {
  if (status === 'error') {
    return <ErrorState message={error ?? 'Could not load ranked stocks.'} onRetry={onRetry} />;
  }

  if (status === 'loading' || status === 'idle') {
    return (
      <div className="rounded border border-hairline">
        <HeaderRow />
        {Array.from({ length: 8 }).map((_, i) => (
          <div key={i} className="flex items-center gap-3 border-b border-hairline px-3 py-2.5">
            <Skeleton className="h-4 w-4" />
            <Skeleton className="h-4 w-24" />
            <Skeleton className="h-4 w-16" />
            <Skeleton className="h-4 w-20" />
            <Skeleton className="h-4 w-12" />
          </div>
        ))}
      </div>
    );
  }

  if (rankedStocks.length === 0) {
    return <EmptyState title="No ranked stocks for this mode" hint="Try switching horizon or check back after the next scan." />;
  }

  return (
    <div className="rounded border border-hairline">
      <HeaderRow />
      {rankedStocks.map((rs) => (
        <RankedStockRow key={rs.stock.symbol} ranked={rs} />
      ))}
    </div>
  );
}
