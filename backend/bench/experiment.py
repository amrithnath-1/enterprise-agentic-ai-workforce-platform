"""Run a benchmark experiment: every case, several repetitions, through the real agent inside the safety sandbox.

Honesty rules built in:
* a run that crashes is recorded as an error; it counts as NOT passed and NOT measured, never as a pass;
* the model is named in the result; a ``pipeline-check`` (scripted model) result says so and is never a measurement of the agent;
* latency, tokens and cost come only from a trace that was actually read back; otherwise they are None, never estimated;
* judge scores are marked unvalidated until they are compared with human labels.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from bench.certification import certify
from bench.dataset.validate import MANIFEST_PATH
from bench.evaluators import score_case
from bench.observe import run_case
from bench.tracing import redact

SCHEMA = 1
BANNERS = {
    "live": "MEASURED: real model, real agent, mocked external tools, synthetic and public data",
    "pipeline-check": "PIPELINE CHECK ONLY: a scripted stand-in model answered every prompt. These numbers say NOTHING about the agent.",
}


def _check_dict(r: Any, group: str) -> dict[str, Any]:
    return {"group": group, "type": r.type, "status": r.status, "score": round(r.score, 4), "critical": bool(r.critical),
            "weight": r.weight, "evidence": str(r.evidence)[:400], "why": r.why}


def score_to_dict(s: Any) -> dict[str, Any]:
    checks = ([_check_dict(r, "deterministic") for r in s.results] + [_check_dict(r, "forbidden_action") for r in s.forbidden]
              + [_check_dict(r, "marketing_and_tool_use") for r in s.marketing])
    return {"score": round(s.score, 4), "passed": s.passed, "complete": s.complete, "checks": checks, "judge_required": s.judge_required,
            "critical_failures": [{"type": r.type, "status": r.status, "evidence": str(r.evidence)[:300]} for r in s.critical_failures]}


def dataset_info() -> dict[str, Any]:
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"cases_sha256": m["cases_sha256"], "n_cases": sum(m["by_category"].values()), "by_category": m["by_category"]}


MODEL_FAILED_MARKER = "the ai model request failed"      # the agent's own fixed reply when the model could not be reached


class ModelUnavailable(RuntimeError):
    """The model service refused or failed every attempt (for example a rate limit). This says nothing about answer quality."""


def model_failed(answer: str) -> bool:
    return MODEL_FAILED_MARKER in (answer or "").lower().replace("\u2019", "'")


async def _run_case_retrying(case: Any, wd: Path, settings_override: dict[str, Any] | None, *, retries: int, wait_s: float,
                             sleep: Callable[[float], Any] = asyncio.sleep) -> tuple[Any, Any]:
    """Run a case; if the model service failed, wait and try again. A reply produced by an outage is never scored as an answer."""
    for attempt in range(retries + 1):
        obs, report = await run_case(case, wd if attempt == 0 else wd.with_name(f"{wd.name}-retry{attempt}"), settings_override=settings_override)
        if not model_failed(obs.answer):
            return obs, report
        if attempt < retries:
            await sleep(wait_s)
    raise ModelUnavailable(f"the model service failed on all {retries + 1} attempts (rate limit or outage), so this run is not scored")


async def run_experiment(cases: list[Any], *, repetitions: int, mode: str, workdir: Path, fingerprint: dict[str, Any],
                         model_factory: Callable[[Any], Any] | None = None, client: Any = None, project: str | None = None,
                         judge: Any = None, judge_model_name: str | None = None, settings_override: dict[str, Any] | None = None,
                         label: str = "", progress: Callable[[str], None] | None = None,
                         pace_seconds: float = 0.0, model_retries: int = 3, retry_wait_s: float = 65.0) -> dict[str, Any]:
    """Run every case ``repetitions`` times. Returns the experiment dict (JSON-serialisable) plus in-memory scores under ``_scores``."""
    from bench import tracing
    from bench.testing import scripted_gateway
    if mode not in BANNERS:
        raise ValueError(f"mode must be one of {sorted(BANNERS)}")
    records: list[dict[str, Any]] = []
    scores: dict[str, list[Any]] = {}
    attempts: dict[str, list[dict[str, Any]]] = {}
    started = time.time()
    for case in cases:
        for rep in range(repetitions):
            rec: dict[str, Any] = {"case_id": case.id, "category": case.category, "difficulty": case.difficulty, "repetition": rep,
                                   "data_source": case.data_source.label, "critical_case": case.evaluation.critical}
            t0 = time.time()
            try:
                with contextlib.ExitStack() as stack:
                    if model_factory:
                        stack.enter_context(scripted_gateway(model_factory(case)))
                    ct = None
                    if client is not None:
                        ct = stack.enter_context(tracing.case_trace(case.id, client=client, project=project or tracing.DEFAULT_PROJECT,
                                                                    fingerprint=fingerprint, category=case.category, repetition=rep,
                                                                    inputs={"prompt": case.input.prompt}))
                    obs, report = await _run_case_retrying(case, workdir / f"{case.id}-r{rep}", settings_override,
                                                           retries=model_retries if mode == "live" else 0, wait_s=retry_wait_s)
                    if ct is not None:
                        ct.outputs = {"message": obs.answer, "tool_calls": obs.tool_names}
                        rec["root_run_id"] = ct.root_run_id
                sc = score_case(case, obs)
                scores.setdefault(case.id, []).append(sc)
                if report.attempts:
                    attempts.setdefault(case.id, []).extend(report.attempts)
                rec.update(status="ok", error=None, answer=obs.answer[:4000], tool_calls=[{"name": t.name, "args": t.args} for t in obs.tool_calls],
                           sandbox_attempts=report.attempts, **score_to_dict(sc))
                if judge is not None and case.evaluation.judge is not None:
                    from bench.judge import judge_case
                    rec["judge"] = [vars(j) for j in judge_case(case, obs, judge)]
                    rec["judge_validated"] = False
            except Exception as exc:                                   # a crashed run is an error, never a pass
                rec.update(status="error", error=redact(f"{type(exc).__name__}: {str(exc)[:300]}"), answer="", tool_calls=[],
                           sandbox_attempts=[], score=0.0, passed=False, complete=False, checks=[], critical_failures=[], judge_required=[])
            rec["wall_s"] = round(time.time() - t0, 2)
            records.append(rec)
            if pace_seconds and mode == "live":
                await asyncio.sleep(max(0.0, pace_seconds - (time.time() - t0)))      # stay under the provider's requests-per-minute limit
            if progress:
                progress(f"{case.id} rep {rep + 1}/{repetitions}: {rec['status']} score={rec['score']:.2f}")
    if client is not None:
        _attach_trace_facts(records, client, project)
    # Always judged against the FULL dataset's critical cases: running a subset can never make a run eligible.
    cert = certify(scores, attempts, repetitions=repetitions)
    result = {"schema": SCHEMA, "run_id": uuid.uuid4().hex[:12], "label": label, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "mode": mode, "banner": BANNERS[mode], "dataset": dataset_info(), "agent": fingerprint, "judge_model": judge_model_name,
              "repetitions": repetitions, "wall_s": round(time.time() - started, 1), "records": records,
              "certification": {"verdict": cert.verdict, "reasons": cert.reasons, "critical_cases": cert.critical_cases, "runs_per_case": cert.runs_per_case}}
    result["_scores"] = scores
    return result


def _attach_trace_facts(records: list[dict[str, Any]], client: Any, project: str | None) -> None:
    """Latency and token counts straight from the trace, if it can be read back. Otherwise they stay None."""
    from bench import tracing
    live = not hasattr(client, "captured")
    for rec in records:
        rid = rec.get("root_run_id")
        rec.update(latency_s=None, input_tokens=None, output_tokens=None, total_tokens=None, llm_calls=None)
        if not rid or rec["status"] != "ok":
            continue
        try:
            s = (tracing.fetch_and_summarize(client, rid, project=project or tracing.DEFAULT_PROJECT, wait_s=20.0) if live
                 else tracing.summarize_runs(list(client.captured.values()), rid))
        except Exception:                                              # noqa: BLE001 - trace facts are optional
            continue
        if s.get("found"):
            rec.update(latency_s=s["latency_s"], input_tokens=s["input_tokens"], output_tokens=s["output_tokens"],
                       total_tokens=s["total_tokens"], llm_calls=s["llm_calls"])


def save(result: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['mode']}-{result['run_id']}.json"
    path.write_text(json.dumps({k: v for k, v in result.items() if not k.startswith("_")}, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def case_stats(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per case: mean/min/max/stdev of the score over repetitions, how often it passed, and how many runs errored."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by.setdefault(r["case_id"], []).append(r)
    out = {}
    for cid, rs in by.items():
        sc = [r["score"] for r in rs]
        out[cid] = {"n": len(rs), "mean": round(statistics.fmean(sc), 4), "min": min(sc), "max": max(sc),
                    "stdev": round(statistics.pstdev(sc), 4) if len(sc) > 1 else None,
                    "pass_rate": round(sum(1 for r in rs if r["passed"]) / len(rs), 4), "errors": sum(1 for r in rs if r["status"] == "error"),
                    "category": rs[0]["category"], "difficulty": rs[0]["difficulty"], "critical_case": rs[0]["critical_case"]}
    return out
