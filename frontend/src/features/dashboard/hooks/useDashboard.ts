import { useEffect, useMemo } from 'react';
import { useDashboardStore } from '../store/dashboardStore';
import { computeOverallScore } from '@/shared/utils/scoring';

export function useDashboard() {
  const { status, error, snapshot, selectedMode, fetchSnapshot, setMode } = useDashboardStore();

  useEffect(() => {
    if (status === 'idle') fetchSnapshot();
  }, [status, fetchSnapshot]);

  // Re-rank the currently selected mode's list locally (instant UI feedback),
  // falling back to backend order if scores are already mode-tagged.
  const rankedStocks = useMemo(() => {
    if (!snapshot) return [];
    const list = snapshot.rankedStocks[selectedMode] ?? [];
    return [...list]
      .map((rs) => ({ ...rs, overallScore: computeOverallScore(rs.engineScores, selectedMode) }))
      .sort((a, b) => b.overallScore - a.overallScore)
      .map((rs, i) => ({ ...rs, rank: i + 1 }));
  }, [snapshot, selectedMode]);

  return {
    status,
    error,
    indices: snapshot?.indices ?? [],
    sectors: snapshot?.sectors ?? [],
    rankedStocks,
    selectedMode,
    setMode,
    refetch: fetchSnapshot,
  };
}
