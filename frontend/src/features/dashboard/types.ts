import { MarketIndex, RankedStock, SectorPerformance, TradingMode } from '@/shared/types/stock';

export interface DashboardSnapshot {
  indices: MarketIndex[];
  sectors: SectorPerformance[];
  rankedStocks: Record<TradingMode, RankedStock[]>;
  asOf: string; // ISO timestamp
}
