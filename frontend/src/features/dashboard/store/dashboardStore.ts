import { create } from 'zustand';
import { TradingMode } from '@/shared/types/stock';
import { ApiError } from '@/shared/lib/apiClient';
import { dashboardApi } from '../services/dashboardApi';
import { DashboardSnapshot } from '../types';

type Status = 'idle' | 'loading' | 'success' | 'error';

interface DashboardState {
  status: Status;
  error: string | null;
  snapshot: DashboardSnapshot | null;
  selectedMode: TradingMode;

  fetchSnapshot: () => Promise<void>;
  setMode: (mode: TradingMode) => void;
}

export const useDashboardStore = create<DashboardState>((set) => ({
  status: 'idle',
  error: null,
  snapshot: null,
  selectedMode: 'SWING',

  fetchSnapshot: async () => {
    set({ status: 'loading', error: null });
    try {
      const snapshot = await dashboardApi.getSnapshot();
      set({ snapshot, status: 'success' });
    } catch (err) {
      const message = err instanceof ApiError ? err.message : 'Unexpected error loading dashboard.';
      set({ status: 'error', error: message });
    }
  },

  setMode: (mode) => set({ selectedMode: mode }),
}));
