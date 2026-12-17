/** Marketing guided setup + data sync (Digital Marketing Manager): data hooks for /api/v1/marketing. */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/lib/api-client";

const M = "/api/v1/marketing";

export interface SetupAction { kind: "link" | "grant" | "sync"; label: string; to?: string }
export interface SetupStep {
  key: string; title: string; why: string; status: "done" | "todo" | "attention" | "optional"; detail: string; action: SetupAction | null;
}
export interface SyncRun {
  id: string; provider_type: string; label: string; trigger: string; status: string; campaigns: number; metrics: number;
  error: string | null; started_at: string | null; finished_at: string | null;
}
export interface MarketingSetup {
  steps: SetupStep[]; done: number; total: number; campaigns: number; has_data_source: boolean; sample_data: boolean;
  last_runs: SyncRun[]; can_manage: boolean; tip: string | null;
}
export interface SyncResult { provider_type: string; label: string; name: string; status: "ok" | "failed"; campaigns: number; metrics: number; error: string | null }

export function useMarketingSetup() {
  return useQuery<MarketingSetup>({
    queryKey: ["marketing-setup"] as const, retry: false, refetchInterval: 60_000,
    queryFn: () => apiClient.get<MarketingSetup>(`${M}/setup`),
  });
}

function useMarketingAction<R>(run: () => Promise<R>) {
  const qc = useQueryClient();
  return useMutation<R, Error, void>({
    mutationFn: run,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["marketing-setup"] });
      void qc.invalidateQueries({ queryKey: ["campaigns"] });
    },
  });
}

export const useGrantMarketingRead = () => useMarketingAction(() => apiClient.post<{ granted: number }>(`${M}/setup/grant-read`, {}));
export const useSyncMarketing = () => useMarketingAction(() => apiClient.post<{ results: SyncResult[]; message: string | null }>(`${M}/sync`, {}));
export const useLoadSampleData = () => useMarketingAction(() => apiClient.post<{ campaigns: number; metrics: number }>(`${M}/sample-data`, {}));
export const useRemoveSampleData = () => useMarketingAction(() => apiClient.delete<{ removed: number }>(`${M}/sample-data`));
