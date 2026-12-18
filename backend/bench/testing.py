"""Offline helpers shared by the tests and the smoke runner's --dry-run: a scripted model and an in-memory LangSmith client."""
from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langsmith import Client


def call(name: str, args: dict, cid: str = "c1", **kw: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": cid}], **kw)


class ScriptedModel(BaseChatModel):
    """Stands in for the chat model. It is a real LangChain chat model (so LangChain traces its calls exactly as it traces
    Gemini's), replies in order, and reports token usage like a provider does."""

    model_name: str = "scripted-benchmark-model"
    replies_: list = []
    seen: list = []

    def __init__(self, *replies: Any, **kw: Any) -> None:
        super().__init__(**kw)
        self.replies_ = list(replies)
        self.seen = []

    @property
    def calls(self) -> list:
        return self.seen

    @property
    def _llm_type(self) -> str:
        return "scripted-benchmark"

    def bind_tools(self, tools: Any, *a: Any, **k: Any) -> "ScriptedModel":
        return self

    def _next(self, messages: Any) -> ChatResult:
        system = str(messages[0].content)
        if "Admin AI Customization Planner" in system:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps({})))])
        self.seen.append(list(messages))
        nxt = self.replies_.pop(0) if self.replies_ else "Done."
        msg = nxt if isinstance(nxt, AIMessage) else AIMessage(content=nxt)
        if not getattr(msg, "usage_metadata", None):
            msg.usage_metadata = {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        return self._next(messages)

    async def _agenerate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        return self._next(messages)


class CaptureClient(Client):
    """A LangSmith client that keeps runs in memory instead of sending them anywhere."""

    def __init__(self) -> None:
        super().__init__(api_key="capture-only", api_url="http://127.0.0.1:9", auto_batch_tracing=False)
        self.captured: dict[str, dict[str, Any]] = {}

    def create_run(self, name: str, inputs: dict, run_type: str, **kwargs: Any) -> None:  # type: ignore[override]
        rid = str(kwargs.get("id"))
        self.captured[rid] = {"id": rid, "name": name, "inputs": inputs, "run_type": run_type, **kwargs}

    def update_run(self, run_id: Any, **kwargs: Any) -> None:  # type: ignore[override]
        self.captured.setdefault(str(run_id), {"id": str(run_id)}).update({k: v for k, v in kwargs.items() if v is not None})

    def flush(self) -> None:  # nothing is queued
        return None

    def list_runs(self, **kwargs: Any):  # type: ignore[override]
        tid = str(kwargs.get("trace_id") or "")
        return [r for r in self.captured.values() if not tid or str(r.get("trace_id")) == tid or str(r.get("id")) == tid]


from contextlib import contextmanager as _cm


@_cm
def scripted_gateway(model: Any):
    """Make the application's LLM gateway hand out ``model`` (restored on exit). For offline tests only."""
    from types import SimpleNamespace
    from app.llm.gateway import LLMGateway
    saved = {k: getattr(LLMGateway, k) for k in ("get_chat_model", "get_chat_model_for_role", "health")}
    LLMGateway.get_chat_model = lambda self, *a, **k: model                        # type: ignore[method-assign]
    LLMGateway.get_chat_model_for_role = lambda self, *a, **k: model                # type: ignore[method-assign]
    LLMGateway.health = lambda self: SimpleNamespace(is_ready=True, provider="scripted", model="scripted")   # type: ignore[method-assign]
    try:
        yield model
    finally:
        for k, v in saved.items():
            setattr(LLMGateway, k, v)
