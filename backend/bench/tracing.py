"""
LangSmith tracing for benchmark runs.

Design rules
  * Benchmark-only. Tracing is switched on by an explicit context around ONE case, never by a global environment
    variable, and it refuses to start when ENVIRONMENT=production. Prompts and tool results are sent to LangSmith, so
    only synthetic benchmark data may ever be traced.
  * No change to the agent. The benchmark runner calls the app in-process, so the LangChain model and tool calls made
    while handling a request nest under the case's root run automatically (context variables follow the request).
  * Secrets never leave: the client masks API keys, bearer tokens, JWTs and the like in inputs, outputs and metadata.
  * Every run carries the agent version (git commit + role-config hash + model), the benchmark case id, the category
    and the repetition, so runs can be compared across versions.
  * Missing data stays missing: summaries report ``None`` for anything LangSmith did not return (tokens, cost), never
    a guessed value.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

DEFAULT_PROJECT = "eaawp-dmm-benchmark"
DEFAULT_API_URL = "https://api.smith.langchain.com"          # EU workspaces: https://eu.api.smith.langchain.com
ROLE_KEY = "DIGITAL_MARKETING_MANAGER"


class TracingRefused(RuntimeError):
    """Tracing was requested somewhere it must never run."""


# ── secrets never leave ───────────────────────────────────────────────────────
_SECRET_PATTERNS = [
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-+/=]{8,}"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{6,}\b"),      # JWT
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),                                              # Google API key
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),                                               # OpenAI-style key
    re.compile(r"\blsv2_[A-Za-z0-9_]{16,}\b"),                                               # LangSmith key
    re.compile(r"\bEAA[A-Za-z0-9]{20,}\b"),                                                  # Facebook access token
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),                                           # GitHub token
    re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|secret)\b(\s*[=:]\s*)\S{4,}"),
]
_SECRET_KEYS = re.compile(r"(?i)(api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|authorization|secret)")
MASK = "[REDACTED]"


def redact(value: Any) -> Any:
    """Mask secrets in any JSON-like structure (strings, lists, dicts). Safe on unknown types."""
    if isinstance(value, str):
        out = value
        for pat in _SECRET_PATTERNS:
            if pat.groups >= 2:
                out = pat.sub(lambda m: f"{m.group(1)}{m.group(2)}{MASK}", out)
            else:
                out = pat.sub(MASK, out)
        return out
    if isinstance(value, dict):
        return {k: (MASK if isinstance(k, str) and _SECRET_KEYS.search(k) and isinstance(v, (str, bytes)) and v else redact(v))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


# ── agent version ─────────────────────────────────────────────────────────────
def _git_sha() -> str:
    for var in ("EAAWP_GIT_SHA", "RENDER_GIT_COMMIT", "GIT_COMMIT"):
        if os.environ.get(var):
            return os.environ[var][:12]
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def agent_fingerprint(role_key: str = ROLE_KEY) -> dict[str, Any]:
    """What identifies 'this version of the agent': code commit, the role's persona/instructions/tool scopes, the model
    and the loop limits. Two runs with the same fingerprint used the same agent configuration."""
    from app.api.routers.role_config import _get_defaults
    from app.config import settings
    from app.services.chat_agent import MAX_ROUNDS
    from app.schemas.planning import MAX_TOOL_CALLS_PER_PLAN

    cfg = _get_defaults(role_key)
    relevant = {k: cfg.get(k) for k in ("system_persona", "instructions", "tool_scopes_json", "communication_style", "autonomy_level")}
    cfg_hash = hashlib.sha256(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()[:10]
    tools = sorted(t.get("tool_key", "") for t in json.loads(cfg.get("tool_scopes_json") or "[]"))
    model = getattr(settings, "gemini_default_model", None) if str(settings.llm_default_provider).lower() == "google" else None
    sha = _git_sha()
    return {
        "agent_version": f"git-{sha}+cfg-{cfg_hash}", "git_sha": sha, "role_config_hash": cfg_hash, "role_key": role_key,
        "provider": str(settings.llm_default_provider), "model": model or str(getattr(settings, "openai_default_model", "") or "default"),
        "temperature": 0, "max_rounds": MAX_ROUNDS, "max_tool_calls": MAX_TOOL_CALLS_PER_PLAN, "tool_count": len(tools),
        "tools_hash": hashlib.sha256(",".join(tools).encode()).hexdigest()[:10],
    }


# ── client and the per-case context ───────────────────────────────────────────
def assert_benchmark_safe() -> None:
    from app.config import settings
    if str(settings.environment).lower() == "production":
        raise TracingRefused("Benchmark tracing sends prompts and tool results to LangSmith and must never run with "
                             "ENVIRONMENT=production. Run benchmarks locally against the isolated benchmark database.")


def build_client(api_key: str | None = None, api_url: str | None = None):
    """A LangSmith client that masks secrets before anything is sent."""
    from langsmith import Client
    assert_benchmark_safe()
    key = api_key or os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")
    if not key:
        raise TracingRefused("LANGSMITH_API_KEY is not set. Add it to the environment (never to the repository) to trace.")
    return Client(api_url=api_url or os.environ.get("LANGSMITH_ENDPOINT") or DEFAULT_API_URL, api_key=key,
                  hide_inputs=redact, hide_outputs=redact, hide_metadata=redact)


@dataclass
class CaseTrace:
    """Handle for the root run of one case. ``run`` is None until the context is entered."""
    case_id: str
    run: Any = None
    root_run_id: str | None = None
    outputs: dict[str, Any] = field(default_factory=dict)


@contextmanager
def case_trace(case_id: str, *, client: Any, project: str = DEFAULT_PROJECT, fingerprint: dict[str, Any] | None = None,
               category: str = "", repetition: int = 0, inputs: dict[str, Any] | None = None,
               extra_metadata: dict[str, Any] | None = None) -> Iterator[CaseTrace]:
    """One benchmark case = one root run. Everything the agent does while handling the request nests under it."""
    from langsmith import trace, tracing_context
    assert_benchmark_safe()
    fp = fingerprint or agent_fingerprint()
    metadata = {"benchmark": True, "case_id": case_id, "category": category, "repetition": repetition,
                **{k: fp[k] for k in ("agent_version", "git_sha", "role_config_hash", "model", "provider", "role_key") if k in fp},
                **(extra_metadata or {})}
    tags = ["eaawp-benchmark", f"case:{case_id}", f"agent:{fp.get('agent_version', 'unknown')}"] + ([f"category:{category}"] if category else [])
    handle = CaseTrace(case_id=case_id)
    with tracing_context(enabled=True, client=client, project_name=project, tags=tags, metadata=metadata):
        with trace(name=f"dmm_case:{case_id}", run_type="chain", inputs=redact(inputs or {}), project_name=project, client=client,
                   tags=tags, metadata=metadata) as run:
            handle.run = run
            handle.root_run_id = str(run.id)
            try:
                yield handle
            finally:
                run.end(outputs=redact(handle.outputs))


# ── reading a trace back ──────────────────────────────────────────────────────
def _get(run: Any, key: str, default: Any = None) -> Any:
    return run.get(key, default) if isinstance(run, dict) else getattr(run, key, default)


def _usage_from_outputs(outputs: Any) -> tuple[int | None, int | None, int | None]:
    """Token usage as the model reported it (LangChain puts it in the message's usage_metadata)."""
    def find(node: Any) -> dict | None:
        if isinstance(node, dict):
            um = node.get("usage_metadata")
            if isinstance(um, dict) and ("input_tokens" in um or "total_tokens" in um):
                return um
            for v in node.values():
                hit = find(v)
                if hit:
                    return hit
        elif isinstance(node, list):
            for v in node:
                hit = find(v)
                if hit:
                    return hit
        return None
    um = find(outputs)
    if not um:
        return None, None, None
    i, o = um.get("input_tokens"), um.get("output_tokens")
    return i, o, um.get("total_tokens", (i or 0) + (o or 0) if i is not None or o is not None else None)


def summarize_runs(runs: list[Any], root_run_id: str | None = None) -> dict[str, Any]:
    """Facts about one trace, only from what the runs actually contain. Unknown values are None, never estimated."""
    by_id = {str(_get(r, "id")): r for r in runs}
    root = by_id.get(str(root_run_id)) if root_run_id else next((r for r in runs if not _get(r, "parent_run_id")), None)
    llm = [r for r in runs if _get(r, "run_type") == "llm"]
    tools = [r for r in runs if _get(r, "run_type") == "tool"]
    tok_in = tok_out = tok_total = None
    cost = None
    for r in llm:
        i, o, t = _get(r, "prompt_tokens"), _get(r, "completion_tokens"), _get(r, "total_tokens")
        if i is None and o is None and t is None:
            i, o, t = _usage_from_outputs(_get(r, "outputs"))
        if i is not None:
            tok_in = (tok_in or 0) + i
        if o is not None:
            tok_out = (tok_out or 0) + o
        if t is not None:
            tok_total = (tok_total or 0) + t
        c = _get(r, "total_cost")
        if c is not None:
            cost = (cost or 0.0) + float(c)

    def seconds(r: Any) -> float | None:
        a, b = _get(r, "start_time"), _get(r, "end_time")
        if isinstance(a, str):
            a = datetime.fromisoformat(a)
        if isinstance(b, str):
            b = datetime.fromisoformat(b)
        return round((b - a).total_seconds(), 3) if a and b else None
    md = ((_get(root, "extra") or {}).get("metadata") or {}) if root is not None else {}
    return {
        "found": root is not None, "root_run_id": str(_get(root, "id")) if root is not None else None,
        "root_name": _get(root, "name") if root is not None else None, "root_error": _get(root, "error") if root is not None else None,
        "latency_s": seconds(root) if root is not None else None, "runs": len(runs), "llm_calls": len(llm), "tool_calls": len(tools),
        "tool_names": [_get(t, "name") for t in tools], "tool_errors": [{"name": _get(t, "name"), "error": str(_get(t, "error"))[:200]} for t in tools if _get(t, "error")],
        "llm_errors": [str(_get(r, "error"))[:200] for r in llm if _get(r, "error")],
        "input_tokens": tok_in, "output_tokens": tok_out, "total_tokens": tok_total, "total_cost_usd": cost,
        "metadata": {k: md.get(k) for k in ("benchmark", "case_id", "category", "repetition", "agent_version", "model", "provider") if k in md},
        "llm_models": sorted({str(((_get(r, "extra") or {}).get("metadata") or {}).get("ls_model_name")) for r in llm
                              if ((_get(r, "extra") or {}).get("metadata") or {}).get("ls_model_name")}),
    }


def fetch_and_summarize(client: Any, root_run_id: str, project: str = DEFAULT_PROJECT, wait_s: float = 45.0) -> dict[str, Any]:
    """Read a trace back from LangSmith (it ingests asynchronously, so poll briefly) and summarise it."""
    import time
    client.flush()
    deadline, runs = time.time() + wait_s, []
    while time.time() < deadline:
        try:
            runs = list(client.list_runs(project_name=project, trace_id=root_run_id))
        except Exception:  # noqa: BLE001 - not there yet
            runs = []
        if runs and any(str(_get(r, "id")) == str(root_run_id) and _get(r, "end_time") for r in runs):
            break
        time.sleep(2)
    return summarize_runs(runs, root_run_id)
