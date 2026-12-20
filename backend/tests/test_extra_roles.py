"""The six business AI employees beyond the original five are real, consistent and safe."""
from __future__ import annotations

import json

import pytest

from app.api.routers.role_config import _get_defaults, _validate_tool_scopes
from app.schemas.role_config import IMPLEMENTED_ROLES, ToolScopeEntry
from app.services import modules as ms
from app.services.extra_roles import EXTRA_ROLE_KEYS, EXTRA_ROLES
from app.services.role_charter import ROLE_SCOPES, build_role_charter
from app.services.workspaces import WORKSPACE_KEYS, get_workspace
from app.tools.registry import MASTER_TOOL_REGISTRY

SENDS = {"send_email"}


def test_there_are_six_extra_roles_with_unique_keys():
    assert len(EXTRA_ROLES) == 6 and len(set(EXTRA_ROLE_KEYS)) == 6


@pytest.mark.parametrize("key", EXTRA_ROLE_KEYS)
def test_role_is_registered_everywhere_the_platform_lists_roles(key):
    assert key in IMPLEMENTED_ROLES
    assert key in WORKSPACE_KEYS and get_workspace(key) is not None
    assert ms.get_module(key) is not None and ms.module_for_role(key) == key
    assert key in ROLE_SCOPES


@pytest.mark.parametrize("key", EXTRA_ROLE_KEYS)
def test_every_tool_the_role_gets_exists_in_the_tool_registry(key):
    scopes = json.loads(_get_defaults(key)["tool_scopes_json"])
    if key != "COMPLIANCE_REVIEWER":     # the reviewer is deliberately tool-free: it can only give a verdict
        assert scopes, "a role without tools is just a label"
    for s in scopes:
        assert s["tool_key"] in MASTER_TOOL_REGISTRY, s
    errors, _warn, allowed, guarded, unknown = _validate_tool_scopes([ToolScopeEntry(**s) for s in scopes])
    assert not errors and not unknown


@pytest.mark.parametrize("key", EXTRA_ROLE_KEYS)
def test_nothing_that_sends_runs_without_approval(key):
    for s in json.loads(_get_defaults(key)["tool_scopes_json"]):
        if s["tool_key"] in SENDS:
            assert s["governance"] == "requires_approval"


@pytest.mark.parametrize("key", EXTRA_ROLE_KEYS)
def test_the_charter_builds_and_keeps_the_role_in_its_lane(key):
    d = _get_defaults(key)
    charter = build_role_charter(key, d["role_name"], d["agent_name"], json.loads(d["responsibilities_json"]))
    assert d["role_name"] in charter and "Never invent figures" in charter
    assert "outside your responsibilities" in charter


def test_the_reviewer_cannot_send_or_change_anything():
    keys = {s["tool_key"] for s in json.loads(_get_defaults("COMPLIANCE_REVIEWER")["tool_scopes_json"])}
    assert keys == set()      # read-only: it reads what it is given and gives a verdict, with no tool to change anything
    assert "VERDICT: NEEDS CHANGES" in _get_defaults("COMPLIANCE_REVIEWER")["instructions"]


def test_people_and_finance_roles_state_their_hard_limits():
    hr = _get_defaults("HR_BUSINESS_PARTNER")["instructions"].lower()
    fin = _get_defaults("FINANCIAL_ANALYST")["instructions"].lower()
    assert "never rank, score, hire" in hr and "never give tax, legal or investment" in fin


def test_roles_hand_requests_to_the_right_colleague():
    charter = build_role_charter("PROJECT_MANAGER", "Project Manager")
    for key in EXTRA_ROLE_KEYS:
        assert ROLE_SCOPES[key][0] in charter


# --- the automatic review gate in meetings -------------------------------------------------------------------------
from app.services.meeting_service import add_review_gate

ROSTER = [{"role_key": k, "role_name": k.title(), "description": ""} for k in
          ("DIGITAL_MARKETING_MANAGER", "DATA_INTELLIGENCE_ANALYST", "SALES_DEVELOPMENT_REP", "COMPLIANCE_REVIEWER")]


def _t(key, role, title, deps=()):
    return {"key": key, "role_key": role, "role_name": role, "title": title, "instruction": title, "depends_on": list(deps)}


def test_outbound_content_gets_an_automatic_review_that_waits_for_it():
    plan = [_t("t1", "DATA_INTELLIGENCE_ANALYST", "Summarise Q4 sales"), _t("t2", "DIGITAL_MARKETING_MANAGER", "Draft the launch email", ["t1"])]
    out = add_review_gate(plan, ROSTER)
    assert [t["key"] for t in out] == ["t1", "t2", "t3"] and out[2]["role_key"] == "COMPLIANCE_REVIEWER"
    assert out[2]["depends_on"] == ["t2"] and "VERDICT" in out[2]["instruction"]
    assert out[:2] == plan                                           # the coordinator's own tasks are untouched


def test_analysis_only_plans_get_no_review():
    plan = [_t("t1", "DATA_INTELLIGENCE_ANALYST", "Summarise Q4 sales")]
    assert add_review_gate(plan, ROSTER) == plan


def test_no_second_review_when_the_plan_already_has_one_or_the_reviewer_is_paused():
    plan = [_t("t1", "DIGITAL_MARKETING_MANAGER", "Draft the email"), _t("t2", "COMPLIANCE_REVIEWER", "Review", ["t1"])]
    assert add_review_gate(plan, ROSTER) == plan
    only_marketing = [r for r in ROSTER if r["role_key"] != "COMPLIANCE_REVIEWER"]
    assert add_review_gate([_t("t1", "DIGITAL_MARKETING_MANAGER", "Draft the email")], only_marketing)[-1]["role_key"] == "DIGITAL_MARKETING_MANAGER"
