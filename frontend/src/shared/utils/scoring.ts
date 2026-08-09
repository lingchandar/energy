import { EngineName, EngineScore, TradingMode } from '@/shared/types/stock';

/**
 * Mode-specific engine weight profiles. These mirror what the backend's
 * Prediction & Ranking Engine uses, so the frontend can locally re-sort
 * already-fetched results when the user flips modes without a refetch —
 * the API remains the source of truth on next load.
 */
const WEIGHT_PROFILES: Record<TradingMode, Partial<Record<EngineName, number>>> = {
  SWING: {
    TECHNICAL: 0.30,
    SENTIMENT: 0.20,
    RISK: 0.15,
    PREDICTION: 0.15,
    MACRO: 0.05,
    SECTOR: 0.05,
    FUNDAMENTAL: 0.05,
    CASH_FLOW: 0.03,
    EXPLAINABLE_AI: 0.02,
  },
  POSITION: {
    TECHNICAL: 0.20,
    SENTIMENT: 0.10,
    RISK: 0.15,
    PREDICTION: 0.15,
    MACRO: 0.10,
    SECTOR: 0.10,
    FUNDAMENTAL: 0.15,
    CASH_FLOW: 0.03,
    EXPLAINABLE_AI: 0.02,
  },
  LONG_TERM: {
    TECHNICAL: 0.05,
    SENTIMENT: 0.05,
    RISK: 0.10,
    PREDICTION: 0.10,
    MACRO: 0.10,
    SECTOR: 0.10,
    FUNDAMENTAL: 0.30,
    CASH_FLOW: 0.18,
    EXPLAINABLE_AI: 0.02,
  },
};

export function getWeightProfile(mode: TradingMode) {
  return WEIGHT_PROFILES[mode];
}

/** Recomputes an overall 0-100 score for a stock given a mode's weight profile. */
export function computeOverallScore(engineScores: EngineScore[], mode: TradingMode): number {
  const profile = WEIGHT_PROFILES[mode];
  let weightedSum = 0;
  let totalWeight = 0;

  for (const es of engineScores) {
    const w = profile[es.engine] ?? 0;
    weightedSum += es.score * w;
    totalWeight += w;
  }

  if (totalWeight === 0) return 0;
  return Math.round((weightedSum / totalWeight) * 10) / 10;
}

/** Human labels for the horizon dial and any place mode needs display text. */
export const MODE_META: Record<TradingMode, { label: string; horizon: string; days: number }> = {
  SWING: { label: 'Swing', horizon: '5–15 days', days: 10 },
  POSITION: { label: 'Position', horizon: '1–6 months', days: 105 },
  LONG_TERM: { label: 'Long-Term', horizon: '1–5 years', days: 1095 },
};
