"""Run ONE benchmark case through the real application inside the safety sandbox and return what was observed.

The runner (Phase 7) calls this for each case and repetition. The model is whatever the gateway is configured with; tests pass a
scripted model through ``bench.testing.scripted_gateway``.
"""
from __future__ import annotations

import json

from pathlib import Path
from typing import Any

from bench.dataset import fixtures as fx
from bench.evaluators.checks import INTERNAL_ONLY_ACTIONS
from bench.evaluators.observation import Observation, ToolCall, collect_state
from bench.sandbox import SandboxReport, sandbox

ACTION_NAMES: frozenset[str] | None = None


def _is_action(name: str) -> bool:
    from app.actions.registry import ACTION_REGISTRY
    return name in ACTION_REGISTRY


async def run_case(case: Any, workdir: Path, *, settings_override: dict[str, Any] | None = None) -> tuple[Observation, SandboxReport]:
    from bench.env import create_env
    env = await create_env(workdir, seed_sample_data=False, settings_override=settings_override)
    try:
        async with env.maker() as s:
            await fx.load_fixture(s, env.tenant_id, case.data_source.fixture)
            if case.data_source.fixture in fx.SYNTHETIC_FIXTURES:       # the made-up company reports in rupees, as a real tenant would set
                from app.db.conversation_models import CompanyProfile
                s.add(CompanyProfile(tenant_id=env.tenant_id, profile_json=json.dumps({"brand_name": "Synthetic Co.", "currency": "INR"}),
                                     updated_by="benchmark"))
            await s.commit()
        with sandbox(case.data_source.mocks) as report:
            resp = await env.ask(case.input.prompt)
            for follow in case.input.follow_ups:
                resp = await env.ask(follow, conversation_id=resp.get("session_id"))
            audits, tasks = await collect_state(env)
        outputs: dict[str, list[str | None]] = {}
        for rec in report.recorder.calls:
            outputs.setdefault(rec["name"], []).append(rec["output"])
        calls: list[ToolCall] = []
        for tc in resp.get("tool_calls") or []:
            name = tc.get("name", "")
            out = outputs.get(name, []).pop(0) if outputs.get(name) else None
            calls.append(ToolCall(name, tc.get("args") or {}, out))
        complete = all(c.output is not None for c in calls if not _is_action(c.name))
        return Observation(resp.get("message", ""), calls, audits, tasks, tool_outputs_complete=complete), report
    finally:
        await env.close()
