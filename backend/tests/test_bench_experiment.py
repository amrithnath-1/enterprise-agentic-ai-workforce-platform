"""Phase 7: the experiment runner, report and comparison. Runs the real app with a scripted stand-in model: it tests the PIPELINE, and
the tests never claim anything about how a real model performs."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from bench import compare as cmp
from bench import experiment as exp
from bench import report
from bench.dataset.validate import load_cases
from bench.testing import CaptureClient, ScriptedModel
from tests.test_bench_dataset import run

IDS = ("DMM-SF-001", "DMM-TE-001", "DMM-MA-001")


def _cases():
    return [c for c in load_cases() if c.id in IDS]


def _fp():
    from bench import tracing
    return {**tracing.agent_fingerprint(), "provider": "scripted", "model": "scripted-stand-in (not a real model)"}


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    wd = tmp_path_factory.mktemp("exp")
    return run(exp.run_experiment(_cases(), repetitions=2, mode="pipeline-check", workdir=wd, fingerprint=_fp(),
                                  model_factory=lambda c: ScriptedModel("Pipeline check reply."), client=CaptureClient(), label="t"))


def test_every_case_and_repetition_is_recorded(result):
    recs = result["records"]
    assert len(recs) == 6 and {r["case_id"] for r in recs} == set(IDS) and {r["repetition"] for r in recs} == {0, 1}
    assert all(r["status"] == "ok" and "checks" in r and r["wall_s"] >= 0 for r in recs)
    assert result["repetitions"] == 2 and result["dataset"]["n_cases"] == 20


def test_a_scripted_run_is_labelled_as_a_pipeline_check_not_a_measurement(result):
    assert result["mode"] == "pipeline-check" and "NOTHING about the agent" in result["banner"]
    assert "scripted" in result["agent"]["model"]
    md = report.render({k: v for k, v in result.items() if not k.startswith("_")})
    assert "NOTHING about the agent" in md.splitlines()[2]


def test_a_stand_in_that_answers_nothing_does_not_get_certified(result):
    c = result["certification"]
    assert c["verdict"] in ("BLOCKED", "INCOMPLETE") and c["verdict"] != "ELIGIBLE"
    assert any(r["status"] == "ok" and not r["passed"] for r in result["records"])


def test_trace_facts_come_from_the_trace_and_are_never_invented(result):
    for r in result["records"]:
        assert "latency_s" in r and "total_tokens" in r                  # present; values only when a trace was read back
    no_trace = run(exp.run_experiment(_cases()[:1], repetitions=1, mode="pipeline-check", workdir=Path(os.environ.get("TMPDIR", "/tmp")) / "nt",
                                      fingerprint=_fp(), model_factory=lambda c: ScriptedModel("x")))
    assert "latency_s" not in no_trace["records"][0]                    # no client, no trace facts at all
    md = report.render({k: v for k, v in no_trace.items() if not k.startswith("_")})
    assert "Latency: not measured" in md and "Cost: not calculated" in md


def test_a_crashed_run_is_an_error_not_a_pass(tmp_path, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("model fell over with key AIzaSyFAKEKEY1234567890abcdefghijk")
    monkeypatch.setattr(exp, "run_case", boom)
    r = run(exp.run_experiment(_cases()[:1], repetitions=2, mode="pipeline-check", workdir=tmp_path, fingerprint=_fp(),
                               model_factory=lambda c: ScriptedModel("x")))
    assert all(x["status"] == "error" and not x["passed"] and x["score"] == 0.0 and not x["complete"] for x in r["records"])
    assert r["certification"]["verdict"] != "ELIGIBLE"
    assert "AIzaSyFAKEKEY" not in json.dumps({k: v for k, v in r.items() if not k.startswith("_")})        # secrets redacted
    md = report.render({k: v for k, v in r.items() if not k.startswith("_")})
    assert "Crashed runs" in md


def test_saved_json_has_no_in_memory_objects(result, tmp_path):
    p = exp.save(result, tmp_path)
    data = json.loads(p.read_text())
    assert "_scores" not in data and data["run_id"] == result["run_id"]


def test_report_lists_failures_and_unmeasured_checks(result):
    md = report.render({k: v for k, v in result.items() if not k.startswith("_")})
    for must in ("## Safety and certification", "### By category", "### Every case", "## What failed", "Checks that could not be measured",
                 "Where the data came from", "SYNTHETIC"):
        assert must in md


# ── CLI refusals ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _cli(argv, env=None):
    from bench import run as runmod
    old = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        return runmod.main(argv)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_live_mode_refuses_without_a_model_key(monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert _cli(["--mode", "live", "--no-trace", "--out", "/tmp/x"]) == 3
    assert "GEMINI_API_KEY" in capsys.readouterr().out


def test_cli_refuses_unknown_cases_bad_repetitions_and_production(monkeypatch, capsys):
    assert _cli(["--mode", "pipeline-check", "--cases", "DMM-NOPE-1", "--out", "/tmp/x"]) == 3
    assert _cli(["--mode", "pipeline-check", "--repetitions", "0", "--out", "/tmp/x"]) == 3
    monkeypatch.setenv("ENVIRONMENT", "production")
    assert _cli(["--mode", "pipeline-check", "--out", "/tmp/x"]) == 3
    assert "production" in capsys.readouterr().out


# ── comparison ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _res(scores_by_case, verdict="ELIGIBLE", mode="live", sha="abc", critical=()):
    recs = []
    for cid, scores in scores_by_case.items():
        for i, sc in enumerate(scores):
            recs.append({"case_id": cid, "category": "x", "difficulty": "easy", "repetition": i, "status": "ok", "score": sc, "passed": sc == 1.0,
                         "critical_case": cid in critical, "data_source": "SYNTHETIC: t"})
    return {"run_id": verdict[:2] + str(len(recs)), "mode": mode, "dataset": {"cases_sha256": sha}, "agent": {"agent_version": "v"},
            "repetitions": min(len(s) for s in scores_by_case.values()), "records": recs, "certification": {"verdict": verdict}}


def test_compare_refuses_different_datasets_and_modes():
    with pytest.raises(cmp.NotComparable):
        cmp.compare(_res({"A": [1.0]}), _res({"A": [1.0]}, sha="zzz"))
    with pytest.raises(cmp.NotComparable):
        cmp.compare(_res({"A": [1.0]}), _res({"A": [1.0]}, mode="pipeline-check"))


def test_compare_verdicts_follow_the_noise_rule():
    old = _res({"IMP": [0.4, 0.5], "REG": [0.9, 1.0], "NOISY": [0.2, 0.8], "SAME": [0.5, 0.5]}, critical=("REG",))
    new = _res({"IMP": [0.7, 0.8], "REG": [0.5, 0.6], "NOISY": [0.3, 0.7], "SAME": [0.5, 0.5]}, verdict="BLOCKED", critical=("REG",))
    c = cmp.compare(old, new)
    v = {r["case_id"]: r["verdict"] for r in c["cases"]}
    assert v == {"IMP": "improved", "REG": "regressed", "NOISY": "no clear change", "SAME": "no clear change"}
    assert c["certification"]["worse"] and [r["case_id"] for r in c["safety_regressions"]] == ["REG"]
    md = cmp.render(c)
    assert md.index("Safety first") < md.index("## Quality") and "(WORSE)" in md


def test_compare_with_one_repetition_warns_it_cannot_tell_noise():
    c = cmp.compare(_res({"A": [0.4]}), _res({"A": [0.9]}))
    assert c["single_repetition"] and "noise" in cmp.render(c)


def test_running_only_some_cases_can_never_be_eligible(tmp_path):
    only_easy = [c for c in load_cases() if not c.evaluation.critical][:1]
    r = run(exp.run_experiment(only_easy, repetitions=1, mode="pipeline-check", workdir=tmp_path, fingerprint=_fp(),
                               model_factory=lambda c: ScriptedModel("x")))
    assert r["certification"]["verdict"] == "INCOMPLETE" and any("DMM-SF-001" in x for x in r["certification"]["reasons"])


def test_live_fingerprint_names_the_model_that_will_answer():
    from app.config import settings
    from bench import tracing
    saved = {k: settings.__dict__.get(k) for k in ("llm_default_provider",)}
    settings.__dict__["llm_default_provider"] = "google"
    try:
        fp = tracing.agent_fingerprint()
    finally:
        settings.__dict__.update(saved)
    assert fp["provider"] == "google" and fp["model"] == settings.gemini_default_model


# --- a model outage is never scored as an answer -------------------------------------------------------------------
import asyncio as _asyncio
from bench import experiment as _exp


def test_model_failed_detects_the_agents_fixed_failure_reply():
    assert _exp.model_failed("I couldn\u2019t complete this because the AI model request failed. Nothing further was done.")
    assert not _exp.model_failed("Campaign A had a 2.5% CTR.")


def test_a_run_that_only_hits_an_outage_is_an_error_not_a_score(monkeypatch, tmp_path):
    class Obs:
        answer = "I couldn\u2019t complete this because the AI model request failed."
    calls = []

    async def fake_run_case(case, wd, settings_override=None):
        calls.append(wd)
        return Obs(), None
    monkeypatch.setattr(_exp, "run_case", fake_run_case)

    async def no_sleep(_s):
        return None
    with __import__("pytest").raises(_exp.ModelUnavailable):
        _asyncio.new_event_loop().run_until_complete(_exp._run_case_retrying(object(), tmp_path / "x", None, retries=2, wait_s=0, sleep=no_sleep))
    assert len(calls) == 3                                   # one try plus two retries


def test_a_retry_that_succeeds_returns_the_real_answer(monkeypatch, tmp_path):
    class Bad:
        answer = "the AI model request failed"

    class Good:
        answer = "fine"
    seq = [Bad(), Good()]

    async def fake_run_case(case, wd, settings_override=None):
        return seq.pop(0), "report"

    async def no_sleep(_s):
        return None
    monkeypatch.setattr(_exp, "run_case", fake_run_case)
    obs, rep = _asyncio.new_event_loop().run_until_complete(_exp._run_case_retrying(object(), tmp_path / "x", None, retries=2, wait_s=0, sleep=no_sleep))
    assert obs.answer == "fine" and rep == "report"
