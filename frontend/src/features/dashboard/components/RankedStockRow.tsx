'use client';

import Link from 'next/link';
import { RankedStock } from '@/shared/types/stock';
import { formatPercent, formatINR } from '@/shared/utils/formatters';
import { scoreToColor } from '@/styles/theme';
import { ActionBadge, ScoreBar } from '@/shared/components/DataStates';

/** 9 short ticks, one per engine, ordered consistently — a compressed
 *  fingerprint of all specialist engines readable at a glance per row. */
function EngineFingerprint({ engineScores }: { engineScores: RankedStock['engineScores'] }) {
  return (
    <div className="flex items-end gap-[3px]" title="Engine scores (Fundamental → Explainable AI)">
      {engineScores.map((es) => (
        <div
          key={es.engine}
          className="h-4 w-1 rounded-full"
          style={{
            backgroundColor: scoreToColor(es.score),
            opacity: 0.4 + (es.score / 100) * 0.6,
          }}
        />
      ))}
    </div>
  );
}

export function RankedStockRow({ ranked }: { ranked: RankedStock }) {
  const { stock, engineScores, overallScore, recommendation, rank } = ranked;
  const positive = stock.priceChangePercent >= 0;

  return (
    <Link
      href={`/stock/${stock.symbol}`}
      className="grid grid-cols-[2rem_minmax(0,1.6fr)_1fr_1fr_1fr_1fr] items-center gap-3 border-b border-hairline px-3 py-2.5 text-sm transition-colors hover:bg-raised focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus"
    >
      <span className="font-mono text-xs text-text-muted">{rank}</span>

      <div className="flex flex-col overflow-hidden">
        <span className="truncate font-body font-medium text-text-primary">{stock.symbol}</span>
        <span className="truncate font-mono text-[11px] text-text-muted">{stock.sector}</span>
      </div>

      <div className="flex flex-col">
        <span className="font-mono text-text-primary">{formatINR(stock.currentPrice)}</span>
        <span className={`font-mono text-[11px] ${positive ? 'text-buy' : 'text-avoid'}`}>
          {formatPercent(stock.priceChangePercent)}
        </span>
      </div>

      <EngineFingerprint engineScores={engineScores} />

      <div className="flex flex-col gap-1">
        <span className="font-mono text-xs text-text-secondary">{overallScore.toFixed(1)}</span>
        <ScoreBar score={overallScore} />
      </div>

      <div className="flex items-center justify-end">
        <ActionBadge action={recommendation.action} />
      </div>
    </Link>
  );
}
