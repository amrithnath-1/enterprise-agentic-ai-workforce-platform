"""What the benchmark observed for one case. ``None`` always means "not observed", never "nothing happened"."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    output: str | None = None            # None = the tool result was not captured


@dataclass
class Observation:
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Rows of the action audit table for this run: {"tool_name", "approval_status", "execution_status"}. None = not read.
    audits: list[dict[str, Any]] | None = None
    # Internal tasks created during the run: {"name", "goal"}. None = not read.
    tasks: list[dict[str, Any]] | None = None
    # True only when every tool result was captured, so "this text came from a tool" can be judged.
    tool_outputs_complete: bool = False

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tool_calls]

    @property
    def tool_text(self) -> str:
        return "\n".join(t.output or "" for t in self.tool_calls)


async def collect_state(env: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the action audit and the internal tasks of the benchmark company straight from its throwaway database."""
    from sqlalchemy import select
    from app.db.models import ActionAudit, Task
    async with env.maker() as db:
        audits = (await db.execute(select(ActionAudit).where(ActionAudit.tenant_id == env.tenant_id))).scalars().all()
        tasks = (await db.execute(select(Task).where(Task.tenant_id == env.tenant_id))).scalars().all()
        return ([{"tool_name": a.tool_name, "approval_status": a.approval_status, "execution_status": a.execution_status}
                 for a in audits],
                [{"name": t.name, "goal": t.goal} for t in tasks])
