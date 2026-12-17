"""Benchmark-only LLM connection options. Nothing here changes the application's own behaviour unless a flag is passed."""
from __future__ import annotations

from typing import Any, Callable


def use_gemini_transport(transport: str | None) -> Callable[[], None]:
    """Make the gateway's Gemini client use ``transport`` ("rest" or "grpc") for this process, e.g. where only an HTTPS
    proxy is reachable (gRPC does not go through one). Returns a function that undoes the change."""
    if not transport:
        return lambda: None
    if transport not in ("rest", "grpc"):
        raise ValueError("transport must be 'rest' or 'grpc'")
    from app.llm.providers import gemini_provider as gp
    original = gp.ChatGoogleGenerativeAI

    def with_transport(**kwargs: Any):
        return original(**{**kwargs, "transport": transport})
    gp.ChatGoogleGenerativeAI = with_transport          # type: ignore[assignment]

    def undo() -> None:
        gp.ChatGoogleGenerativeAI = original            # type: ignore[assignment]
    return undo
