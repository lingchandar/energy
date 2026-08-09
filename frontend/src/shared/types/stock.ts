// ── Enums ─────────────────────────────────────────────
export type TradingMode = 'SWING' | 'POSITION' | 'LONG_TERM';

export type RecommendationAction = 'BUY' | 'STRONG_BUY' | 'HOLD' | 'SELL' | 'AVOID';

export type EngineName =
  | 'FUNDAMENTAL'
  | 'CASH_FLOW'
  | 'TECHNICAL'
  | 'SENTIMENT'
  | 'MACRO'
  | 'SECTOR'
  | 'RISK'
  | 'PREDICTION'
  | 'EXPLAINABLE_AI';

// ── Engine Scoring ────────────────────────────────────
export interface EngineScore {
  engine: EngineName;
  score: number;              // 0–100
  weight: number;             // 0–1, mode-dependent weighting
  confidence: number;         // 0–100
  summary: string;
  lastUpdated: string;        // ISO timestamp
}

// ── Explainable AI ────────────────────────────────────
export interface ExplainabilityFactor {
  factor: string;
  engine: EngineName;
  assessment: string;
  impact: 'POSITIVE' | 'NEGATIVE' | 'NEUTRAL';
  weightInDecision: number;   // 0–1
}

// ── Recommendation ────────────────────────────────────
export interface Recommendation {
  action: RecommendationAction;
  confidence: number;         // 0–100
  mode: TradingMode;
  entryZone: { low: number; high: number };
  stopLoss: number;
  target: number;
  riskRewardRatio: number;
  rationale: string;
  explainability: ExplainabilityFactor[];
  generatedAt: string;
}

// ── Core Stock ────────────────────────────────────────
export interface Stock {
  symbol: string;
  exchange: 'NSE' | 'BSE';
  companyName: string;
  sector: string;
  industry: string;
  currentPrice: number;
  priceChange: number;
  priceChangePercent: number;
  marketCap: number;
  volume: number;
  logoUrl?: string;
}

// ── Composite: Stock + Scoring ─────────────────────────
export interface RankedStock {
  stock: Stock;
  engineScores: EngineScore[];
  overallScore: number;       // 0–100, mode-weighted
  recommendation: Recommendation;
  rank?: number;
}

// ── Price chart data ──────────────────────────────────
export interface OHLCVCandle {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

// ── Sector heatmap ────────────────────────────────────
export interface SectorPerformance {
  sector: string;
  avgChangePercent: number;
  topStock: string;
  stockCount: number;
}

// ── Market overview (dashboard-level) ──────────────────
export interface MarketIndex {
  name: string;              // "NIFTY 50", "SENSEX", "NIFTY BANK"
  value: number;
  change: number;
  changePercent: number;
}
