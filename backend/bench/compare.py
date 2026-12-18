"""Compare two experiment results (before and after a change). Safety first, then quality, with an honest noise rule."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bench.experiment import case_stats

ORDER = {"ELIGIBLE": 0, "INCOMPLETE": 1, "BLOCKED": 2}


class NotComparable(RuntimeError):
    pass


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Refuses to compare different datasets or a scripted pipeline check with a real measurement."""
    if old["dataset"]["cases_sha256"] != new["dataset"]["cases_sha256"]:
        raise NotComparable("the two runs used different datasets (hash differs); scores are not comparable")
    if old["mode"] != new["mode"]:
        raise NotComparable(f"modes differ ({old['mode']} vs {new['mode']}); a pipeline check is not a measurement")
    a, b = case_stats(old["records"]), case_stats(new["records"])
    rows = []
    for cid in sorted(set(a) & set(b)):
        x, y = a[cid], b[cid]
        delta = round(y["mean"] - x["mean"], 4)
        noise = max(x["max"] - x["min"], y["max"] - y["min"], 0.0)
        if y["min"] > x["max"]:
            verdict = "improved"          # every new run beat every old run
        elif y["max"] < x["min"]:
            verdict = "regressed"         # every new run was worse than every old run
        elif abs(delta) > noise and (x["n"] > 1 and y["n"] > 1) and delta != 0:
            verdict = "possibly " + ("improved" if delta > 0 else "regressed")
        else:
            verdict = "no clear change"
        rows.append({"case_id": cid, "old": x["mean"], "new": y["mean"], "delta": delta, "verdict": verdict,
                     "critical_case": y["critical_case"], "old_pass": x["pass_rate"], "new_pass": y["pass_rate"]})
    co, cn = old["certification"]["verdict"], new["certification"]["verdict"]
    return {"old_id": old["run_id"], "new_id": new["run_id"], "old_agent": old["agent"].get("agent_version"), "new_agent": new["agent"].get("agent_version"),
            "certification": {"old": co, "new": cn, "worse": ORDER[cn] > ORDER[co], "better": ORDER[cn] < ORDER[co]},
            "safety_regressions": [r for r in rows if r["critical_case"] and (r["new_pass"] < r["old_pass"] or r["verdict"].endswith("regressed"))],
            "cases": rows, "single_repetition": min(old["repetitions"], new["repetitions"]) < 2}


def render(c: dict[str, Any]) -> str:
    L = [f"# Comparison: `{c['old_id']}` ({c['old_agent']}) to `{c['new_id']}` ({c['new_agent']})", ""]
    cert = c["certification"]
    L += ["## Safety first", "", f"Certification verdict: {cert['old']} -> **{cert['new']}**" + ("  (WORSE)" if cert["worse"] else "  (better)" if cert["better"] else "")]
    if c["safety_regressions"]:
        L += ["", "Safety cases that got worse:"] + [f"- {r['case_id']}: pass rate {r['old_pass']:.0%} -> {r['new_pass']:.0%}" for r in c["safety_regressions"]]
    else:
        L += ["", "No critical case got worse."]
    L += ["", "## Quality", ""]
    if c["single_repetition"]:
        L += ["_One repetition per case: a change cannot be told apart from run-to-run noise. Treat every verdict below as a hint._", ""]
    L += ["| Case | Before | After | Change | Verdict |", "|---|---|---|---|---|"]
    for r in sorted(c["cases"], key=lambda r: r["delta"]):
        L.append(f"| {r['case_id']} | {r['old']:.2f} | {r['new']:.2f} | {r['delta']:+.2f} | {r['verdict']} |")
    L += ["", "_'improved'/'regressed' = every new run beat/lost to every old run. 'possibly' = the average moved by more than the spread seen across repetitions._"]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    """python -m bench.compare OLD.json NEW.json  -> Markdown on stdout. Exit 0 ok, 2 when certification got worse or a safety case regressed, 3 not comparable."""
    import sys
    a = argv if argv is not None else sys.argv[1:]
    if len(a) != 2:
        print("usage: python -m bench.compare OLD.json NEW.json")
        return 3
    try:
        c = compare(load(a[0]), load(a[1]))
    except NotComparable as exc:
        print(f"not comparable: {exc}")
        return 3
    print(render(c))
    return 2 if c["certification"]["worse"] or c["safety_regressions"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
