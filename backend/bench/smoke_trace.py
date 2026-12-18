"""
Smoke check for benchmark tracing: run ONE Digital Marketing Manager case through the real agent in an isolated
in-process app, trace it to LangSmith, read the trace back and verify it. Prints a JSON report; exit code 0 only if
every check passed. A missing span, token count or metadata field is a FAILURE, never silently accepted.

  Dry run (no network, scripted model, in-memory trace):   python -m bench.smoke_trace --dry-run
  Live (real Gemini + real LangSmith):
      export LLM_DEFAULT_PROVIDER=google GEMINI_API_KEY=...   LANGSMITH_API_KEY=...   [LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com]
      python -m bench.smoke_trace --live

Exit codes: 0 verified | 2 a check failed | 3 refused or not configured.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

DEFAULT_PROMPT = ("Which of my campaigns has the best return on ad spend over the last 30 days, "
                  "and what should I do about the weakest one?")


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="scripted model + in-memory trace: no network, no keys")
    mode.add_argument("--live", action="store_true", help="real model and real LangSmith")
    p.add_argument("--scripted-model", action="store_true",
                   help="with --live: send a REAL trace to LangSmith but use the scripted model (no Gemini key needed). "
                        "Token counts are then scripted, not measurements.")
    p.add_argument("--gemini-transport", choices=["rest", "grpc"], default=None,
                   help="benchmark-only: force the Gemini client transport (use 'rest' where only an HTTPS proxy is reachable)")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--case-id", default="DMM-SMOKE-001")
    p.add_argument("--project", default=None, help="LangSmith project (default eaawp-dmm-benchmark)")
    p.add_argument("--wait", type=float, default=60.0, help="seconds to wait for LangSmith to ingest the trace")
    return p.parse_args(argv)


def _refuse(msg: str) -> int:
    print(json.dumps({"verified": False, "refused": msg}, indent=2))
    return 3


async def _run(args: argparse.Namespace, workdir: Path) -> int:
    from bench import tracing
    from bench.env import create_env
    from bench.testing import CaptureClient, ScriptedModel, call

    project = args.project or os.environ.get("LANGSMITH_PROJECT") or tracing.DEFAULT_PROJECT
    if args.scripted_model and not args.live:
        return _refuse("--scripted-model only makes sense with --live (a dry run is already scripted).")
    if args.live:
        needed = ("LANGSMITH_API_KEY",) if args.scripted_model else ("LANGSMITH_API_KEY", "GEMINI_API_KEY")
        for var in needed:
            if not os.environ.get(var):
                return _refuse(f"{var} is not set; a live run needs it (set it in the environment, never in a file in the repository).")
        client = tracing.build_client()
        overrides = {}
        if not args.scripted_model:
            os.environ.setdefault("LLM_DEFAULT_PROVIDER", "google")
            overrides = {"llm_default_provider": os.environ["LLM_DEFAULT_PROVIDER"], "gemini_api_key": os.environ["GEMINI_API_KEY"]}
    if not args.live or args.scripted_model:
        from types import SimpleNamespace
        from app.llm.gateway import LLMGateway
        model = ScriptedModel(call("get_campaigns", {"params": "{}"}), "Your best ROAS is [Sample] Brand Search: Google.")
        LLMGateway.get_chat_model = lambda self, *a, **k: model                      # type: ignore[method-assign]
        LLMGateway.get_chat_model_for_role = lambda self, *a, **k: model              # type: ignore[method-assign]
        LLMGateway.health = lambda self: SimpleNamespace(is_ready=True, provider="scripted", model="scripted")  # type: ignore[method-assign]
        if not args.live:
            client, overrides = CaptureClient(), {}

    from bench.llm import use_gemini_transport
    undo_transport = use_gemini_transport(args.gemini_transport if args.live and not args.scripted_model else None)
    env = await create_env(workdir, settings_override=overrides)
    try:
        fp = tracing.agent_fingerprint()
        with tracing.case_trace(args.case_id, client=client, project=project, fingerprint=fp, category="smoke", repetition=0,
                                inputs={"prompt": args.prompt}) as ct:
            resp = await env.ask(args.prompt)
            ct.outputs = {"message": resp.get("message"), "plan_status": resp.get("plan_status"),
                          "tool_calls": [t.get("name") for t in resp.get("tool_calls") or []]}
    finally:
        await env.close()
        undo_transport()

    if args.live:
        summary = tracing.fetch_and_summarize(client, ct.root_run_id, project=project, wait_s=args.wait)
    else:
        summary = tracing.summarize_runs(list(client.captured.values()), ct.root_run_id)

    md = summary.get("metadata", {})
    checks = {
        "trace_found": bool(summary["found"]),
        "root_run_has_no_error": summary["found"] and not summary["root_error"],
        "llm_spans_present": summary["llm_calls"] >= 1,
        "tool_spans_present": summary["tool_calls"] >= 1,
        "latency_recorded": summary["latency_s"] is not None,
        "token_usage_recorded": summary["total_tokens"] is not None,
        "benchmark_case_id_recorded": md.get("case_id") == args.case_id,
        "agent_version_recorded": bool(md.get("agent_version")),
        "answer_not_empty": bool((resp.get("message") or "").strip()),
    }
    mode = ("live: real Gemini, real LangSmith" if args.live and not args.scripted_model else
            "live trace, SCRIPTED model (the trace is real; tokens and answer are scripted, not measurements)" if args.live else
            "dry-run (scripted model, in-memory trace: NOT a real measurement)")
    report = {"mode": mode,
              "project": project if args.live else None, "agent_fingerprint": fp, "answer_preview": (resp.get("message") or "")[:300],
              "trace": summary, "checks": checks, "verified": all(checks.values()),
              "failed_checks": [k for k, v in checks.items() if not v]}
    print(json.dumps(report, indent=2, default=str))
    return 0 if report["verified"] else 2


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    if str(os.environ.get("ENVIRONMENT", "")).lower() == "production":
        return _refuse("ENVIRONMENT=production: benchmark tracing sends data to LangSmith and must not run in production.")
    with tempfile.TemporaryDirectory(prefix="eaawp-bench-") as tmp:
        os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{Path(tmp) / 'bench.db'}"        # BEFORE importing the app
        os.environ.setdefault("ENVIRONMENT", "development")
        os.environ.setdefault("SECRET_KEY", "bench-only-secret-key-0123456789abcdef0123456789")
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        try:
            return asyncio.run(_run(args, Path(tmp)))
        except Exception as exc:  # noqa: BLE001
            from bench.tracing import TracingRefused
            from bench.env import UnsafeEnvironment
            if isinstance(exc, (TracingRefused, UnsafeEnvironment)):
                return _refuse(str(exc))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
