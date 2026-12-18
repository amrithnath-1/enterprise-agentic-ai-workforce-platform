/**
 * MarketingSetupCard - a guided checklist on the marketing dashboard: what is connected, what is missing, and one-click
 * actions (allow read access, pull the numbers in now, try sample data). Everything shown comes from the server; the
 * buttons only appear for administrators, and the server refuses everyone else anyway.
 */
import { useState } from "react";
import { Link } from "@tanstack/react-router";
import { toast } from "sonner";
import { AlertTriangle, ArrowRight, CheckCircle2, Circle, Loader2, RefreshCw } from "lucide-react";
import { cn } from "@/lib/utils";
import { apiErrorMessage } from "@/lib/api-client";
import {
  useGrantMarketingRead, useLoadSampleData, useMarketingSetup, useRemoveSampleData, useSyncMarketing,
  type SetupAction, type SetupStep,
} from "@/hooks/use-marketing-setup";

const btn = "inline-flex items-center gap-1.5 border border-border px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-muted-foreground hover:text-foreground disabled:opacity-50";
const btnPrimary = "inline-flex items-center gap-1.5 border border-primary bg-primary px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-primary-foreground disabled:opacity-50";

function StepIcon({ status }: { status: SetupStep["status"] }) {
  if (status === "done") return <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-success" aria-label="Done" />;
  if (status === "attention") return <AlertTriangle className="mt-0.5 size-4 shrink-0 text-warning" aria-label="Needs attention" />;
  if (status === "optional") return <Circle className="mt-0.5 size-4 shrink-0 text-muted-foreground/40" aria-label="Optional" />;
  return <Circle className="mt-0.5 size-4 shrink-0 text-muted-foreground" aria-label="To do" />;
}

export function MarketingSetupCard() {
  const q = useMarketingSetup();
  const grant = useGrantMarketingRead();
  const sync = useSyncMarketing();
  const sample = useLoadSampleData();
  const unsample = useRemoveSampleData();
  const [open, setOpen] = useState(false);
  const d = q.data;
  if (!d) return null;                                   // not loaded, or the module is off: show nothing rather than an error
  const complete = d.done === d.total;
  const showAll = !complete || open;
  const fail = (e: unknown) => toast.error(apiErrorMessage(e));

  const run = (a: SetupAction) => {
    if (a.kind === "grant") {
      grant.mutate(undefined, { onSuccess: (r) => toast.success(r.granted ? `The marketing assistant can now read your data (${r.granted} permission(s), read only).` : "Already allowed."), onError: fail });
    } else if (a.kind === "sync") {
      sync.mutate(undefined, {
        onSuccess: (r) => {
          const bad = r.results.filter((x) => x.status === "failed");
          if (!r.results.length) toast.message(r.message ?? "Nothing is connected yet.");
          else if (bad.length) toast.error(`${bad[0]!.label}: ${bad[0]!.error ?? "the update failed"}`);
          else toast.success(`Updated: ${r.results.reduce((n, x) => n + x.campaigns, 0)} campaign(s) checked, ${r.results.reduce((n, x) => n + x.metrics, 0)} figure(s) changed.`);
        },
        onError: fail,
      });
    }
  };

  return (
    <section aria-label="Marketing setup" data-testid="marketing-setup" className="border-b border-border bg-surface">
      <header className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5">
        <div className="min-w-0">
          <h2 className="label-xs text-foreground">{complete ? "Marketing data is set up" : "Get your marketing data flowing"}</h2>
          <p className="mt-0.5 text-[12px] text-muted-foreground">
            {complete ? "Your numbers update automatically every few hours." : `${d.done} of ${d.total} steps done. Each step says what it is for.`}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {d.can_manage && complete && d.has_data_source && (
            <button type="button" className={btn} disabled={sync.isPending} onClick={() => run({ kind: "sync", label: "Update now" })}>
              {sync.isPending ? <Loader2 className="size-3 animate-spin" /> : <RefreshCw className="size-3" />} UPDATE NOW
            </button>
          )}
          {complete && <button type="button" className={btn} onClick={() => setOpen(!open)}>{open ? "HIDE STEPS" : "SHOW STEPS"}</button>}
        </div>
      </header>
      {showAll && (
        <>
          <div className="mx-4 mb-2 h-1 bg-muted" aria-hidden><div className="h-full bg-foreground transition-[width] duration-500" style={{ width: `${(100 * d.done) / d.total}%` }} /></div>
          <ol className="divide-y divide-border border-t border-border">
            {d.steps.map((s) => (
              <li key={s.key} className="flex flex-wrap items-start justify-between gap-3 px-4 py-2.5">
                <div className="flex min-w-0 flex-1 items-start gap-2.5">
                  <StepIcon status={s.status} />
                  <div className="min-w-0">
                    <p className="text-[13px] font-medium">{s.title}</p>
                    <p className="text-[12px] text-muted-foreground">{s.why}</p>
                    <p className={cn("mt-0.5 text-[12px]", s.status === "attention" ? "text-warning" : "text-foreground")}>{s.detail}</p>
                  </div>
                </div>
                {s.action && (s.action.kind === "link" && s.action.to ? (
                  <Link to={s.action.to as "/integrations"} className={btn}>{s.action.label.toUpperCase()} <ArrowRight className="size-3" /></Link>
                ) : (
                  <button type="button" className={s.status === "done" ? btn : btnPrimary} disabled={grant.isPending || sync.isPending} onClick={() => run(s.action!)}>
                    {(s.action.kind === "grant" ? grant.isPending : sync.isPending) && <Loader2 className="size-3 animate-spin" />} {s.action.label.toUpperCase()}
                  </button>
                ))}
              </li>
            ))}
          </ol>
          {(d.can_manage || d.sample_data) && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border px-4 py-2.5 text-[12px] text-muted-foreground">
              <span>{d.sample_data ? "Sample campaigns are loaded. They are made-up figures, clearly labelled “[Sample]”." : (d.tip ?? "")}</span>
              {d.can_manage && (d.sample_data
                ? <button type="button" className={btn} disabled={unsample.isPending} onClick={() => unsample.mutate(undefined, { onSuccess: (r) => toast.success(`Removed ${r.removed} sample campaign(s).`), onError: fail })}>REMOVE SAMPLE DATA</button>
                : (!d.has_data_source && d.campaigns === 0 && <button type="button" className={btn} disabled={sample.isPending} onClick={() => sample.mutate(undefined, { onSuccess: () => toast.success("Sample campaigns added. Ask the assistant about them."), onError: fail })}>TRY WITH SAMPLE DATA</button>))}
            </div>
          )}
          {d.last_runs.length > 0 && d.can_manage && (
            <details className="border-t border-border px-4 py-2 text-[12px]">
              <summary className="cursor-pointer text-muted-foreground">Recent updates</summary>
              <ul className="mt-1.5 space-y-1">
                {d.last_runs.map((r) => (
                  <li key={r.id} className="flex flex-wrap justify-between gap-2">
                    <span>{r.label} · {r.trigger === "schedule" ? "automatic" : "manual"}{r.error ? ` · ${r.error}` : ""}</span>
                    <span className={cn("font-mono text-[10px]", r.status === "failed" ? "text-destructive" : "text-muted-foreground")}>{(r.started_at ?? "").slice(0, 16).replace("T", " ")} · {r.status.toUpperCase()}</span>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}
    </section>
  );
}
