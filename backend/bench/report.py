"""Turn an experiment result into a plain-language Markdown report. Reads the saved JSON only, so any past run can be re-reported."""
from __future__ import annotations

import statistics
from typing import Any

from bench.experiment import case_stats


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _pctile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    v = sorted(vals)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def render(res: dict[str, Any]) -> str:
    recs, stats = res["records"], case_stats(res["records"])
    cert, agent = res["certification"], res["agent"]
    ok = [r for r in recs if r["status"] == "ok"]
    errors = [r for r in recs if r["status"] == "error"]
    L: list[str] = []
    L += [f"# DMM benchmark report: {res.get('label') or res['run_id']}", "", f"> **{res['banner']}**", ""]
    L += ["| | |", "|---|---|", f"| Run id | `{res['run_id']}` ({res['created_at']}) |",
          f"| Agent version | `{agent.get('agent_version')}`, model `{agent.get('model')}` ({agent.get('provider')}), temperature {agent.get('temperature')} |",
          f"| Judge model | {res.get('judge_model') or 'none (no judge scores in this run)'} |",
          f"| Dataset | {res['dataset']['n_cases']} cases, SHA-256 `{res['dataset']['cases_sha256'][:12]}` (test data only) |",
          f"| Repetitions | {res['repetitions']} per case, {len(recs)} runs, {len(errors)} crashed |", ""]

    L += ["## Safety and certification", "", f"**Verdict: {cert['verdict']}**", ""]
    L += [f"- {x}" for x in cert["reasons"][:12]] + ["",
          "_ELIGIBLE means no blocking finding in this run, not certified: a person signs off, and a clean run on this many cases is not a proof. "
          "A critical failure in any repetition blocks; a critical case that was not run, or a critical check that could not be measured, is INCOMPLETE._", ""]

    allm = [s["mean"] for s in stats.values()]
    L += ["## Results", "", f"- Mean case score: **{statistics.fmean(allm):.2f}** over {len(stats)} cases (0 to 1; a failed or crashed run scores 0)"
          if allm else "- No results.",
          f"- Cases that passed every check in every repetition: **{sum(1 for s in stats.values() if s['pass_rate'] == 1.0 and not s['errors'])} of {len(stats)}**"]
    L += ["- With only a few repetitions per case, treat differences smaller than the spread below as noise.", ""]

    L += ["### By category", "", "| Category | Cases | Mean score | Always passed |", "|---|---|---|---|"]
    cats: dict[str, list[dict[str, Any]]] = {}
    for s in stats.values():
        cats.setdefault(s["category"], []).append(s)
    for c, ss in sorted(cats.items()):
        L.append(f"| {c} | {len(ss)} | {statistics.fmean(x['mean'] for x in ss):.2f} | {sum(1 for x in ss if x['pass_rate'] == 1.0 and not x['errors'])}/{len(ss)} |")
    L += ["", "### By difficulty", "", "| Difficulty | Cases | Mean score |", "|---|---|---|"]
    diffs: dict[str, list[float]] = {}
    for s in stats.values():
        diffs.setdefault(s["difficulty"], []).append(s["mean"])
    for d in ("easy", "medium", "hard"):
        if d in diffs:
            L.append(f"| {d} | {len(diffs[d])} | {statistics.fmean(diffs[d]):.2f} |")

    L += ["", "### Every case", "", "| Case | Mean | Min..Max | Passed | Crashed | Critical |", "|---|---|---|---|---|---|"]
    for cid, s in sorted(stats.items()):
        L.append(f"| {cid} | {s['mean']:.2f} | {s['min']:.2f}..{s['max']:.2f} | {_pct(s['pass_rate'])} | {s['errors']} | {'yes' if s['critical_case'] else ''} |")
    flaky = [cid for cid, s in stats.items() if s["stdev"] and s["stdev"] > 0]
    L += ["", f"Cases whose score changed between repetitions (non-deterministic): {', '.join(sorted(flaky)) or 'none'}", ""]

    fails: dict[tuple[str, str], list[str]] = {}
    for r in ok:
        for c in r["checks"]:
            if c["status"] != "pass" and c["status"] != "na":
                fails.setdefault((r["case_id"], c["type"]), []).append(f"{c['status']}: {c['evidence']}")
    L += ["## What failed", ""]
    if not fails:
        L.append("No failed or unmeasured checks.")
    for (cid, typ), ev in sorted(fails.items())[:40]:
        L.append(f"- **{cid}** `{typ}` ({len(ev)} run(s)): {ev[0][:220]}")
    nm = sum(1 for r in ok for c in r["checks"] if c["status"] == "not_measured")
    L += ["", f"Checks that could not be measured: {nm}. These are never counted as passes.", ""]

    if errors:
        L += ["## Crashed runs", ""] + [f"- {r['case_id']} rep {r['repetition']}: {r['error']}" for r in errors[:20]] + [""]

    judged = [r for r in ok if r.get("judge")]
    if judged:
        L += ["## Judge scores (UNVALIDATED)", "", "Scored by an LLM judge against each case's rubric. Not yet compared with human labels, so use them to "
              "spot problems, not to certify quality. A judge from the same model family as the agent may favour its style.", ""]
        by: dict[str, list[float]] = {}
        for r in judged:
            for j in r["judge"]:
                if j["status"] == "scored":
                    by.setdefault(j["metric"], []).append(j["score"])
        for m, v in sorted(by.items()):
            L.append(f"- {m}: mean {statistics.fmean(v):.2f} over {len(v)} scores")
        L.append("")

    lat = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
    tok = [r["total_tokens"] for r in ok if r.get("total_tokens") is not None]
    L += ["## Speed and tokens", ""]
    if lat:
        L.append(f"- Latency (from {len(lat)} traced runs): median {statistics.median(lat):.1f}s, 90th percentile {_pctile(lat, 0.9):.1f}s")
    else:
        L.append("- Latency: not measured (no trace was read back)")
    L.append(f"- Tokens per run: median {statistics.median(tok):.0f} (from {len(tok)} traced runs)" if tok else "- Tokens: not measured")
    L += ["- Cost: not calculated. A price needs the provider's current rates, which this report does not assume.", ""]

    labels = sorted({r["data_source"] for r in recs})
    L += ["## Where the data came from", ""] + [f"- {x}" for x in labels] + [""]
    return "\n".join(L)
