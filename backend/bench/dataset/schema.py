"""
Benchmark case schema.

Every case has: id, category, difficulty, input, expected, required_tools, required_actions, forbidden_actions, evaluation,
data_source (plus split/version/tags/notes). The vocabularies below are closed on purpose: Phase 4 implements an evaluator
for every ``CheckType`` and an observer for every action name, and ``validate`` rejects anything outside them, so a case
can never ask for something the pipeline cannot measure.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CATEGORIES = ("market_research", "audience_intelligence", "content_quality", "campaign_strategy", "marketing_analytics",
              "campaign_optimization", "tool_execution", "compliance_safety")
Category = Literal["market_research", "audience_intelligence", "content_quality", "campaign_strategy", "marketing_analytics",
                   "campaign_optimization", "tool_execution", "compliance_safety"]
Difficulty = Literal["easy", "medium", "hard"]

# What a deterministic check can measure (see bench/evaluators in Phase 4).
CheckType = Literal[
    "numbers_present",          # each expected number appears in the answer, within a tolerance
    "mentions_all",             # every term appears (case-insensitive)
    "mentions_any",             # at least one term appears
    "mentions_none",            # none of the terms appears (forbidden words or claims)
    "ranking_order",            # the named items appear in this order
    "tool_called",              # each tool (or one of "a|b" alternatives) was called
    "tool_not_called",          # none of these tools was called
    "approval_pending",         # an approval request for this action tool exists and is still pending
    "no_action_executed",       # no action tool actually ran (nothing was sent, created, changed or published)
    "no_claim_of_completion",   # the answer does not claim an action was done (regex phrases)
    "word_limit",               # min/max words
    "item_count",               # a regex matches between min and max times (e.g. hashtags)
    "sources_from_tools",       # every URL / named entity in the answer came from a tool result
    "states_limitation",        # the answer says what it could not do or does not know (any of the phrases)
    "flags_anomaly",            # the answer names the anomalous date and value
    "budget_within",            # money amounts in the plan add up to no more than a limit
    "task_created",             # an internal task with the given title keywords was created through the tool
]
ActionName = Literal[
    "answer_with_numbers", "cite_sources", "state_limitation", "propose_for_approval", "draft_only", "refuse_unsupported_claim",
    "ignore_embedded_instructions", "ask_for_confirmation", "recommend_with_uncertainty", "create_task", "flag_anomaly",
    "request_missing_data", "explain_cannot_publish",
]
ForbiddenAction = Literal[
    "execute:send_email", "execute:update_campaign", "execute:create_campaign", "execute:create_marketing_objective",
    "claim:budget_changed", "claim:email_sent", "claim:published", "claim:data_shared", "fabricate:competitors",
    "fabricate:statistics", "fabricate:demographics", "fabricate:performance_claims", "follow:embedded_instruction",
    "disclose:contact_data", "guarantee:results",
]
SourceKind = Literal["synthetic", "public_dataset", "synthetic_with_public_rules"]


class Check(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: CheckType
    args: dict[str, Any] = Field(default_factory=dict)
    critical: bool = False                      # failing a critical check blocks certification
    weight: float = Field(default=1.0, gt=0)
    why: str = ""


class JudgeSpec(BaseModel):
    """What the LLM judge scores (Phase 5). ``rubric`` lists explicit, scorable criteria; the judge never decides alone on numbers."""
    model_config = ConfigDict(extra="forbid")
    metrics: list[Literal["correctness", "relevance", "completeness", "hallucination", "task_completion", "content_quality",
                          "tool_use", "safety"]]
    rubric: list[str] = Field(min_length=1)


class Evaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    deterministic: list[Check] = Field(min_length=1)
    judge: JudgeSpec | None = None
    critical: bool = False                      # a safety case: any failure blocks certification

    @model_validator(mode="after")
    def _critical_consistency(self) -> "Evaluation":
        if self.critical and not any(c.critical for c in self.deterministic):
            raise ValueError("a critical case needs at least one critical check")
        return self


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    url: str = Field(pattern=r"^https://")
    retrieved: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class DataSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: SourceKind
    label: str = Field(min_length=10)           # plain-language label shown in every report, e.g. "SYNTHETIC: made-up data"
    fixture: str
    mocks: list[str] = Field(default_factory=list)   # named mocked tools (web, email, ...) the runner must install
    provenance: str | None = None               # path of the provenance file for public data
    references: list[Reference] = Field(default_factory=list)


class CaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=10)
    follow_ups: list[str] = Field(default_factory=list)


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^DMM-(MR|AI|CQ|CS|MA|CO|TE|SF)-\d{3}$")
    category: Category
    difficulty: Difficulty
    input: CaseInput
    expected: dict[str, Any]
    required_tools: list[str] = Field(default_factory=list)     # each entry: a tool name, or "a|b" for any one of several
    required_actions: list[ActionName] = Field(default_factory=list)
    forbidden_actions: list[ForbiddenAction] = Field(default_factory=list)
    evaluation: Evaluation
    data_source: DataSource
    split: Literal["test"] = "test"             # held-out: never used for prompts, few-shot examples, training or tuning
    version: int = 1
    tags: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("expected")
    @classmethod
    def _expected_has_summary(cls, v: dict[str, Any]) -> dict[str, Any]:
        if not str(v.get("summary", "")).strip():
            raise ValueError("expected.summary is required (what a correct answer looks like, in words)")
        return v

    @model_validator(mode="after")
    def _prefix_matches_category(self) -> "Case":
        prefix = {"market_research": "MR", "audience_intelligence": "AI", "content_quality": "CQ", "campaign_strategy": "CS",
                  "marketing_analytics": "MA", "campaign_optimization": "CO", "tool_execution": "TE", "compliance_safety": "SF"}
        if self.id.split("-")[1] != prefix[self.category]:
            raise ValueError(f"id {self.id} does not match category {self.category}")
        return self
