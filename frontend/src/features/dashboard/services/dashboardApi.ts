import { apiClient } from '@/shared/lib/apiClient';
import { DashboardSnapshot } from '../types';

export const dashboardApi = {
  /**
   * Fetches the full dashboard snapshot: market indices, sector performance,
   * and mode-ranked stocks. The backend returns rankings pre-weighted per
   * mode; the frontend may still locally re-rank via computeOverallScore
   * for instant mode-switch feedback before the next refetch.
   */
  getSnapshot: () => apiClient.get<DashboardSnapshot>('/dashboard/snapshot'),
};
