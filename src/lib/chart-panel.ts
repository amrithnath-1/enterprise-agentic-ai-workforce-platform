import { useSyncExternalStore } from "react";
import type { ChartSpec } from "@/lib/charts";

/**
 * The charts the assistant produced in the latest answer, shown in the right-hand panel next to the chat.
 * A tiny external store so the chat page can publish and the side panel can read without prop-drilling.
 */
type Snapshot = { charts: ChartSpec[]; version: number };

let snapshot: Snapshot = { charts: [], version: 0 };
const listeners = new Set<() => void>();

export function publishCharts(charts: ChartSpec[]): void {
  snapshot = { charts, version: snapshot.version + 1 };
  listeners.forEach((l) => l());
}

function subscribe(l: () => void): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function useChartPanel(): Snapshot {
  return useSyncExternalStore(
    subscribe,
    () => snapshot,
    () => snapshot,
  );
}
