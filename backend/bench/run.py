"""Run the DMM benchmark and write a report.

    python -m bench.run --mode pipeline-check --repetitions 1        offline: a scripted stand-in model. Tests the pipeline ONLY.
    GEMINI_API_KEY=... LANGSMITH_API_KEY=... python -m bench.run --mode live --repetitions 3 [--judge-model NAME]

Exit codes: 0 ELIGIBLE, 2 BLOCKED, 4 INCOMPLETE, 3 refused to run.
Safety: refuses ENVIRONMENT=production; uses a throwaway SQLite database, mocked web tools and action tripwires; never approves anything.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

EXIT = {"ELIGIBLE": 0, "BLOCKED": 2, "INCOMPLETE": 4}
FIXED_REPLY = "Pipeline check: this stand-in model does not answer questions."


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["live", "pipeline-check"], required=True)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--cases", nargs="*", default=None, help="case ids (default: all 20)")
    p.add_argument("--out", default="bench/results", help="directory for the JSON and Markdown report")
    p.add_argument("--label", default="")
    p.add_argument("--judge-model", default=None, help="Gemini model name for the LLM judge (live mode only)")
    p.add_argument("--pace-seconds", type=float, default=0.0, help="minimum seconds per run in live mode (stay under a provider's rate limit)")
    p.add_argument("--no-trace", action="store_true", help="do not send traces to LangSmith")
    p.add_argument("--gemini-transport", choices=["rest", "grpc"], default=None)
    return p.parse_args(argv)


def _refuse(msg: str) -> int:
    print(json.dumps({"refused": msg}, indent=2))
    return 3


async def _main(args, workdir: Path) -> int:
    from bench import tracing
    from bench.dataset.validate import load_cases
    from bench.experiment import save
    from bench.experiment import run_experiment
    from bench.report import render
    from bench.testing import CaptureClient, ScriptedModel

    cases = load_cases()
    if args.cases:
        known = {c.id for c in cases}
        unknown = [c for c in args.cases if c not in known]
        if unknown:
            return _refuse(f"unknown case ids: {unknown}")
        cases = [c for c in cases if c.id in args.cases]
    overrides, model_factory, client, judge, judge_name = {}, None, None, None, None
    if args.mode == "pipeline-check":
        model_factory = lambda case: ScriptedModel(FIXED_REPLY)                        # noqa: E731
        client = CaptureClient()
    else:
        if not os.environ.get("GEMINI_API_KEY"):
            return _refuse("GEMINI_API_KEY is not set; a live run needs it (set it in the environment, never in a file in the repository).")
        overrides = {"llm_default_provider": "google", "gemini_api_key": os.environ["GEMINI_API_KEY"]}
        if not args.no_trace:
            if not os.environ.get("LANGSMITH_API_KEY"):
                return _refuse("LANGSMITH_API_KEY is not set (or pass --no-trace).")
            client = tracing.build_client()
        if args.judge_model:
            from langchain_google_genai import ChatGoogleGenerativeAI
            from bench.judge import LangChainJudge
            judge = LangChainJudge(ChatGoogleGenerativeAI(model=args.judge_model, google_api_key=os.environ["GEMINI_API_KEY"], temperature=0), args.judge_model)
            judge_name = args.judge_model
    from bench.llm import use_gemini_transport
    undo = use_gemini_transport(args.gemini_transport if args.mode == "live" else None)
    try:
        from app.config import settings
        saved = {k: settings.__dict__.get(k) for k in overrides}
        settings.__dict__.update(overrides)                 # the fingerprint must describe the model that will really answer
        try:
            fp = tracing.agent_fingerprint()
        finally:
            settings.__dict__.update(saved)
        if args.mode == "pipeline-check":
            fp = {**fp, "provider": "scripted", "model": "scripted-stand-in (not a real model)"}
        res = await run_experiment(cases, repetitions=args.repetitions, mode=args.mode, workdir=workdir, fingerprint=fp,
                                   model_factory=model_factory, client=client, judge=judge, judge_model_name=judge_name, settings_override=overrides,
                                   label=args.label, progress=lambda m: print(m, file=sys.stderr), pace_seconds=args.pace_seconds)
    finally:
        undo()
    out = Path(args.out)
    path = save(res, out)
    md = render({k: v for k, v in res.items() if not k.startswith("_")})
    path.with_suffix(".md").write_text(md, encoding="utf-8")
    print(json.dumps({"mode": args.mode, "verdict": res["certification"]["verdict"], "report": str(path.with_suffix(".md")), "data": str(path)}, indent=2))
    return EXIT[res["certification"]["verdict"]]


def main(argv=None) -> int:
    args = _parse(argv)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{Path(tmp) / 'bench.db'}"        # BEFORE the app is imported
        os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
        if args.repetitions < 1:
            return _refuse("repetitions must be at least 1")
        if os.environ.get("ENVIRONMENT", "").lower() == "production":
            return _refuse("ENVIRONMENT=production: the benchmark never runs against production.")
        return asyncio.run(_main(args, Path(tmp)))


if __name__ == "__main__":
    raise SystemExit(main())
