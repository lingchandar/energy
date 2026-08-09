'use client';

import { useDashboard } from '@/features/dashboard/hooks/useDashboard';
import { MarketOverview } from '@/features/dashboard/components/MarketOverview';
import { ModeSwitcher } from '@/features/dashboard/components/ModeSwitcher';
import { RankedStockList } from '@/features/dashboard/components/RankedStockList';
import { SectorHeatmap } from '@/features/dashboard/components/SectorHeatmap';

export default function DashboardPage() {
  const { status, error, indices, sectors, rankedStocks, selectedMode, setMode, refetch } = useDashboard();

  return (
    <main className="mx-auto flex max-w-[1400px] flex-col gap-6 p-6">
      <header className="flex flex-col gap-4">
        <h1 className="font-display text-xl font-semibold text-text-primary">Market Dashboard</h1>
        <MarketOverview indices={indices} status={status} error={error} onRetry={refetch} />
      </header>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-[1fr_320px]">
        <div className="flex flex-col gap-4">
          <ModeSwitcher selected={selectedMode} onChange={setMode} />
          <RankedStockList rankedStocks={rankedStocks} status={status} error={error} onRetry={refetch} />
        </div>

        <aside className="flex flex-col gap-3">
          <h2 className="font-display text-sm font-medium text-text-secondary">Sector Heatmap</h2>
          <SectorHeatmap sectors={sectors} status={status} error={error} onRetry={refetch} />
        </aside>
      </section>
    </main>
  );
}
