import { useEffect, useRef, useState } from "react";
import { Link } from "@tanstack/react-router";
import { ActivityStream } from "./ActivityStream";
import { ActiveTasks } from "./ActiveTasks";
import { ProactiveInsights } from "./ProactiveInsights";
import { HistoryPanel } from "./HistoryPanel";
import { ChatCharts } from "./ChatChart";
import { useChartPanel } from "@/lib/chart-panel";
import { cn } from "@/lib/utils";

const TABS = ["Charts", "History", "Activity", "Tasks", "Insights"] as const;
export type ContextTab = (typeof TABS)[number];
type Tab = ContextTab;

const FOOTER: Record<Tab, { label: string; to: string } | null> = {
  Charts: null,
  History: null,
  Activity: { label: "View full activity", to: "/recents" },
  Tasks: { label: "View all tasks", to: "/workspace" },
  Insights: { label: "View all insights", to: "/workspace" },
};

/**
 * Contextual panel. Strictly ONE tab's content is rendered at a time.
 */
export function ContextPanel({
  className,
  defaultTab = "Activity",
}: {
  className?: string;
  defaultTab?: Tab;
}) {
  const [tab, setTab] = useState<Tab>(defaultTab);
  const footer = FOOTER[tab];
  const { charts, version } = useChartPanel();
  const seen = useRef(version);
  // A new answer with charts opens the Charts tab by itself, so the graph appears beside the chat.
  useEffect(() => {
    if (version !== seen.current) {
      seen.current = version;
      if (charts.length > 0) setTab("Charts");
    }
  }, [version, charts.length]);

  return (
    <section className={cn("flex min-h-0 flex-col bg-surface", className)}>
      <div className="flex h-11 shrink-0 items-stretch border-b border-border">
        {TABS.map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            aria-pressed={tab === t}
            className={cn(
              "flex-1 border-b-2 px-3 text-[12px] transition-colors",
              tab === t
                ? "border-foreground text-foreground"
                : "border-transparent text-muted-foreground hover:text-foreground",
            )}
          >
            {t}
            {t === "Charts" && charts.length > 0 && (
              <span className="ml-1 rounded-full bg-foreground px-1.5 text-[10px] text-background">
                {charts.length}
              </span>
            )}
          </button>
        ))}
      </div>

      <div className="min-h-0 flex-1 overflow-hidden">
        {tab === "Charts" && (
          <div className="h-full overflow-y-auto p-3">
            {charts.length > 0 ? (
              <ChatCharts charts={charts} />
            ) : (
              <p className="px-1 py-6 text-center text-[12px] text-muted-foreground">
                Graphs appear here when an answer includes one. Try asking for a chart, for example
                "show spend by campaign".
              </p>
            )}
          </div>
        )}
        {tab === "History" && <HistoryPanel />}
        {tab === "Activity" && <ActivityStream />}
        {tab === "Tasks" && <ActiveTasks />}
        {tab === "Insights" && <ProactiveInsights />}
      </div>

      {footer && (
        <div className="shrink-0 border-t border-border px-3 py-2">
          <Link
            to={footer.to}
            className="font-mono text-[10px] tracking-[0.14em] text-muted-foreground hover:text-foreground"
          >
            {footer.label.toUpperCase()} →
          </Link>
        </div>
      )}
    </section>
  );
}
