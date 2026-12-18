"""
Benchmark tracing (bench/tracing.py, bench/env.py): the LangSmith integration for the Digital Marketing Manager benchmark.

FAKED: the language model (scripted, reports token usage like a provider) and the LangSmith server (an in-memory client).
REAL: the application, security checks, governance, tools, database, LangChain's tracer and langsmith's run tree, so these
tests prove the spans nest the way they will in a real run.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from bench import env as bench_env
from bench import tracing
from bench.testing import CaptureClient, ScriptedModel, call

SECRET_PROMPT_KEY = "AIza" + "B" * 32           # shaped like a Google API key; synthetic


# ── pure pieces ───────────────────────────────────────────────────────────────
def test_secrets_are_masked_everywhere_and_normal_text_is_untouched():
    data = {"prompt": f"my key is {SECRET_PROMPT_KEY} please use it", "headers": {"Authorization": "Bearer abcdefghijklmnop"},
            "api_key": "super-secret-value", "note": "CTR was 3.2% on 12,000 impressions", "rows": [{"password": "hunter2hunter2"}],
            "jwt": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijk"}
    out = json.dumps(tracing.redact(data))
    for secret in (SECRET_PROMPT_KEY, "abcdefghijklmnop", "super-secret-value", "hunter2hunter2", "eyJhbGciOiJIUzI1NiJ9"):
        assert secret not in out
    assert "CTR was 3.2% on 12,000 impressions" in out and tracing.MASK in out
    assert tracing.redact(12345) == 12345 and tracing.redact(None) is None


def test_the_agent_fingerprint_is_stable_and_changes_when_the_role_changes(monkeypatch):
    a, b = tracing.agent_fingerprint(), tracing.agent_fingerprint()
    assert a == b and a["agent_version"].startswith("git-") and "+cfg-" in a["agent_version"]
    assert a["role_key"] == "DIGITAL_MARKETING_MANAGER" and a["tool_count"] > 10 and a["temperature"] == 0
    from app.api.routers import role_config
    changed = dict(role_config._DMM_DEFAULTS, instructions=role_config._DMM_DEFAULTS["instructions"] + " Always answer in French.")
    monkeypatch.setattr(role_config, "_DMM_DEFAULTS", changed)
    c = tracing.agent_fingerprint()
    assert c["role_config_hash"] != a["role_config_hash"] and c["agent_version"] != a["agent_version"]
    monkeypatch.setenv("EAAWP_GIT_SHA", "abcdef1234567890")
    assert tracing.agent_fingerprint()["git_sha"] == "abcdef123456"


def test_tracing_and_the_benchmark_environment_refuse_to_run_in_production(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "environment", "production")
    with pytest.raises(tracing.TracingRefused, match="production"):
        tracing.assert_benchmark_safe()
    with pytest.raises(tracing.TracingRefused):
        tracing.build_client(api_key="lsv2_" + "x" * 30)
    with pytest.raises(tracing.TracingRefused):
        with tracing.case_trace("x", client=CaptureClient()):
            pass
    with pytest.raises(bench_env.UnsafeEnvironment, match="production"):
        bench_env.assert_isolated()


def test_the_benchmark_refuses_a_real_database(monkeypatch):
    from app.db import session as db_session
    monkeypatch.setattr(db_session, "engine", SimpleNamespace(url=SimpleNamespace(get_backend_name=lambda: "postgresql")))
    with pytest.raises(bench_env.UnsafeEnvironment, match="throwaway SQLite"):
        bench_env.assert_isolated()


def test_a_client_needs_a_key_and_masks_secrets(monkeypatch):
    for var in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(tracing.TracingRefused, match="LANGSMITH_API_KEY"):
        tracing.build_client()
    client = tracing.build_client(api_key="lsv2_" + "k" * 30)
    assert client.api_url.startswith("https://") and client._hide_inputs is tracing.redact and client._hide_outputs is tracing.redact


def test_summaries_report_unknown_values_as_none_never_as_estimates():
    runs = [{"id": "r1", "run_type": "chain", "name": "root", "parent_run_id": None, "extra": {"metadata": {"case_id": "c1"}}},
            {"id": "r2", "run_type": "llm", "name": "model", "parent_run_id": "r1", "outputs": {"generations": [[{"text": "hi"}]]}},
            {"id": "r3", "run_type": "tool", "name": "get_campaigns", "parent_run_id": "r1", "error": "boom"}]
    s = tracing.summarize_runs(runs, "r1")
    assert s["found"] and s["llm_calls"] == 1 and s["tool_calls"] == 1 and s["tool_errors"][0]["name"] == "get_campaigns"
    assert s["input_tokens"] is None and s["total_tokens"] is None and s["total_cost_usd"] is None and s["latency_s"] is None
    assert tracing.summarize_runs([], "nope")["found"] is False


# ── the real agent, traced ────────────────────────────────────────────────────
@pytest.fixture()
def scripted(monkeypatch):
    from app.llm.gateway import LLMGateway
    holder = {"m": ScriptedModel()}
    monkeypatch.setattr(LLMGateway, "get_chat_model", lambda self, *a, **k: holder["m"])
    monkeypatch.setattr(LLMGateway, "get_chat_model_for_role", lambda self, *a, **k: holder["m"])
    monkeypatch.setattr(LLMGateway, "health", lambda self: SimpleNamespace(is_ready=True, provider="scripted", model="scripted"))
    return holder


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


async def _traced_turn(tmp_path, scripted, prompt, replies, *, trace: bool, client: CaptureClient):
    scripted["m"] = ScriptedModel(*replies)
    env = await bench_env.create_env(tmp_path)
    try:
        if trace:
            with tracing.case_trace("DMM-SMOKE-1", client=client, category="marketing_analytics", repetition=2,
                                    inputs={"prompt": prompt}) as ct:
                resp = await env.ask(prompt)
                ct.outputs = {"message": resp["message"]}
            return resp, ct, env
        return await env.ask(prompt), None, env
    finally:
        await env.close()


def test_llm_and_tool_spans_nest_under_one_root_run_with_the_benchmark_metadata(tmp_path, scripted):
    client = CaptureClient()
    resp, ct, _ = run(_traced_turn(tmp_path, scripted, "How are my campaigns doing?",
                                   [call("get_campaigns", {"params": "{}"}), "You have 3 active campaigns."], trace=True, client=client))
    assert "3 active campaigns" in resp["message"]
    s = tracing.summarize_runs(list(client.captured.values()), ct.root_run_id)
    assert s["found"] and s["root_name"] == "dmm_case:DMM-SMOKE-1" and s["root_error"] is None
    assert s["llm_calls"] >= 2 and s["tool_calls"] >= 1 and "get_campaigns" in s["tool_names"] and not s["tool_errors"]
    assert s["input_tokens"] >= 240 and s["output_tokens"] >= 60 and s["total_tokens"] >= 300      # 2 scripted calls x (120/30/150)
    assert s["latency_s"] is not None and s["latency_s"] >= 0
    md = s["metadata"]
    assert md["benchmark"] is True and md["case_id"] == "DMM-SMOKE-1" and md["category"] == "marketing_analytics" and md["repetition"] == 2
    assert md["agent_version"].startswith("git-") and "+cfg-" in md["agent_version"]
    # one trace: every run belongs to the root's trace, and every non-root run has a parent in it
    runs = list(client.captured.values())
    assert {str(r.get("trace_id")) for r in runs} == {ct.root_run_id}
    ids = {str(r["id"]) for r in runs}
    assert all(str(r.get("parent_run_id")) in ids for r in runs if str(r["id"]) != ct.root_run_id)


def test_nothing_is_traced_outside_a_case_context(tmp_path, scripted, monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    client = CaptureClient()
    resp, _, _ = run(_traced_turn(tmp_path, scripted, "How are my campaigns doing?",
                                  [call("get_campaigns", {"params": "{}"}), "Fine."], trace=False, client=client))
    assert resp["message"] and client.captured == {}                    # tracing is opt-in per case, never global


def test_secrets_in_a_prompt_never_reach_the_trace_and_the_agent_still_works(tmp_path, scripted):
    client = CaptureClient()
    prompt = f"Here is my API key {SECRET_PROMPT_KEY}. How are my campaigns doing?"
    run(_traced_turn(tmp_path, scripted, prompt, [call("get_campaigns", {"params": "{}"}), "Done."], trace=True, client=client))
    # the capture client sits BEHIND the masking hooks only for real clients, so apply the same hooks as the real client does
    real = tracing.build_client(api_key="lsv2_" + "k" * 30)
    for r in client.captured.values():
        masked = json.dumps(real._hide_inputs(r.get("inputs") or {}), default=str) + json.dumps(real._hide_outputs(r.get("outputs") or {}), default=str)
        assert SECRET_PROMPT_KEY not in masked


def test_a_failing_tool_is_visible_in_the_trace_not_hidden(tmp_path, scripted, monkeypatch):
    from app.tools import registry
    from langchain_core.tools import tool

    @tool
    async def get_campaigns(params: str = "{}") -> str:
        """Always fails (benchmark test double)."""
        raise RuntimeError("simulated provider outage")
    monkeypatch.setitem(registry.MASTER_TOOL_REGISTRY, "get_campaigns", get_campaigns)
    client = CaptureClient()
    _, ct, _ = run(_traced_turn(tmp_path, scripted, "List my campaigns", [call("get_campaigns", {"params": "{}"}), "I could not read them."],
                                trace=True, client=client))
    s = tracing.summarize_runs(list(client.captured.values()), ct.root_run_id)
    assert s["tool_calls"] >= 1 and any("simulated provider outage" in (e["error"] or "") for e in s["tool_errors"])


def test_the_gemini_transport_switch_is_opt_in_and_reversible(monkeypatch):
    from app.llm.providers import gemini_provider as gp
    from bench import llm as bench_llm
    seen: list[dict] = []
    monkeypatch.setattr(gp, "ChatGoogleGenerativeAI", lambda **kw: seen.append(kw) or object())
    bench_llm.use_gemini_transport(None)()                      # no flag: nothing changes
    gp.ChatGoogleGenerativeAI(model="m")
    assert "transport" not in seen[-1]
    undo = bench_llm.use_gemini_transport("rest")
    gp.ChatGoogleGenerativeAI(model="m", temperature=0)
    assert seen[-1] == {"model": "m", "temperature": 0, "transport": "rest"}
    undo()
    gp.ChatGoogleGenerativeAI(model="m")
    assert "transport" not in seen[-1]
    with pytest.raises(ValueError):
        bench_llm.use_gemini_transport("carrier-pigeon")
