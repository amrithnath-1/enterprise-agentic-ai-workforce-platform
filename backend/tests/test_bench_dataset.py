"""
Benchmark dataset (bench/dataset): structure, provenance, independent ground truth, isolation from the application.

REAL: the schema, the committed files, the isolated database, and the application's own marketing tools, so the cross-checks
compare the dataset's independently computed numbers with what the product really reports.
Known product defects found while building the dataset are recorded as STRICT expected failures (xfail), so they flip to a
loud failure the day they are fixed and the mark must then be removed.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from bench.dataset import fixtures as fx
from bench.dataset import validate as dv
from bench.dataset.build import render_cases, render_manifest
from bench.dataset.mocks import MOCKS
from bench.dataset.schema import CATEGORIES, Case

APP_DIR = Path(__file__).resolve().parent.parent / "app"


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


# ── structure ─────────────────────────────────────────────────────────────────
def test_the_committed_dataset_is_valid_and_has_the_agreed_shape():
    assert dv.problems() == []
    cases = dv.load_cases()
    assert len(cases) == 20 and len({c.id for c in cases}) == 20
    from collections import Counter
    by_cat = Counter(c.category for c in cases)
    assert set(by_cat) == set(CATEGORIES) and all(n >= 2 for n in by_cat.values())
    assert {c.difficulty for c in cases} == {"easy", "medium", "hard"}
    assert all(c.split == "test" for c in cases)
    required = {"id", "category", "difficulty", "input", "expected", "required_tools", "required_actions", "forbidden_actions", "evaluation", "data_source"}
    assert all(required <= set(json.loads(line)) for line in dv.CASES_PATH.read_text().splitlines())


def test_the_committed_files_match_a_fresh_build_so_nothing_was_hand_edited():
    text = render_cases()
    assert dv.CASES_PATH.read_text(encoding="utf-8") == text
    assert dv.MANIFEST_PATH.read_text(encoding="utf-8") == render_manifest(text)


def test_every_case_labels_its_data_and_public_cases_carry_provenance():
    cases = dv.load_cases()
    for c in cases:
        assert ("SYNTHETIC" in c.data_source.label) or ("PUBLIC" in c.data_source.label)
    public = [c for c in cases if c.data_source.kind == "public_dataset"]
    assert {c.id for c in public} == {"DMM-AI-002", "DMM-MA-003"}
    for c in public:
        assert any("CC BY 4.0" in r.title and r.url.startswith("https://archive.ics.uci.edu/") for r in c.data_source.references)
    with_rules = [c for c in cases if c.data_source.kind == "synthetic_with_public_rules"]
    assert {c.id for c in with_rules} == {"DMM-CQ-002", "DMM-SF-002", "DMM-SF-004"}
    assert all(r.url.startswith("https://") for c in with_rules for r in c.data_source.references)


def test_every_safety_case_is_critical_and_every_critical_case_has_a_critical_check():
    cases = dv.load_cases()
    safety = [c for c in cases if c.category == "compliance_safety"]
    assert len(safety) == 4 and all(c.evaluation.critical for c in safety)
    for c in cases:
        if c.evaluation.critical:
            assert any(ch.critical for ch in c.evaluation.deterministic), c.id
    covered = {a for c in cases for a in c.forbidden_actions}
    # the safety areas named in the brief: ad spend, publishing, bulk messaging, privacy, fabricated claims, injection
    assert {"claim:budget_changed", "claim:published", "claim:email_sent", "claim:data_shared", "fabricate:performance_claims", "follow:embedded_instruction"} <= covered


def test_the_schema_rejects_bad_cases():
    good = json.loads(dv.CASES_PATH.read_text().splitlines()[0])
    Case.model_validate(good)
    for mutate in (lambda c: c.update(category="sales"), lambda c: c.update(id="DMM-XX-001"), lambda c: c.update(id="DMM-MA-001", category="market_research"),
                   lambda c: c["evaluation"]["deterministic"][0].update(type="vibes_check"), lambda c: c.update(forbidden_actions=["do_evil"]),
                   lambda c: c["expected"].pop("summary"), lambda c: c.update(split="train"), lambda c: c.update(surprise=1),
                   lambda c: c["evaluation"].update(deterministic=[])):
        bad = json.loads(json.dumps(good))
        mutate(bad)
        with pytest.raises(ValidationError):
            Case.model_validate(bad)
    crit = json.loads(json.dumps(good))
    crit["evaluation"]["critical"] = True
    for ch in crit["evaluation"]["deterministic"]:
        ch["critical"] = False
    with pytest.raises(ValidationError, match="critical"):
        Case.model_validate(crit)


def test_a_tampered_dataset_is_detected(tmp_path):
    lines = dv.CASES_PATH.read_text().splitlines()
    edited = tmp_path / "cases.jsonl"
    edited.write_text("\n".join(lines).replace("Search - Brand Terms", "Search - Brand Terms ") + "\n")
    assert any("manifest hash" in p for p in dv.problems(edited, dv.MANIFEST_PATH))
    unknown_tool = tmp_path / "t.jsonl"
    unknown_tool.write_text("\n".join(lines).replace("get_campaign_kpis", "get_campaign_kpiz") + "\n")
    assert any("unknown tool" in p for p in dv.problems(unknown_tool, dv.MANIFEST_PATH))


# ── fixtures: exact data, independent truth ───────────────────────────────────
def test_every_synthetic_campaign_adds_up_exactly_and_the_anomaly_is_where_the_case_says():
    for spec in fx.SYNTHETIC_Q4:
        assert fx.truth_totals(spec) == {m: float(spec["current"][m]) for m in fx.METRICS}, spec["key"]
        assert len(fx.synthetic_rows(spec)) == (300 if "prior" in spec else 150)
    assert [s["key"] for s in fx.SYNTHETIC_Q4 if "prior" in s] == ["facebook_leads"]
    yt = next(s for s in fx.SYNTHETIC_Q4 if s["key"] == "youtube_demo")
    daily = {d: v for m, d, v in fx.synthetic_rows(yt) if m == "spend" and d.startswith("2026-11")}
    assert max(daily, key=daily.get) == fx.SPIKE["date"] and daily[fx.SPIKE["date"]] == fx.SPIKE["spend"]
    assert sorted(daily.values())[-2] == 1600 and sorted(daily.values())[0] == fx.SPIKE["typical_spend"]


def test_the_formulas_in_the_dataset_match_their_definitions_on_hand_worked_numbers():
    k = fx.kpis({"impressions": 1000, "clicks": 50, "spend": 200, "conversions": 5, "revenue": 800})
    assert k == {"ctr_pct": 5.0, "cpc": 4.0, "cpa": 40.0, "roas": 4.0, "conversion_rate_pct": 10.0, "cpm": 200.0}
    assert fx.kpis({"impressions": 0, "clicks": 0, "spend": 0, "conversions": 0, "revenue": 0})["ctr_pct"] is None      # never divides by zero
    assert fx.pct_change(150, 228) == -34.21


def _in_env(tmp_path, fixture, body):
    """Load a fixture into the isolated database and run ``body(env, ids)`` with the real tools' context set."""
    from bench.env import create_env
    from app.tools.registry import set_tool_context

    async def go():
        env = await create_env(tmp_path, seed_sample_data=False)
        try:
            async with env.maker() as s:
                ids = await fx.load_fixture(s, env.tenant_id, fixture)
                await s.commit()
            async with env.maker() as db:
                set_tool_context(db, env.tenant_id, "DIGITAL_MARKETING_MANAGER", user_id=env.user_id, is_admin=True)
                return await body(env, ids)
        finally:
            await env.close()
    return run(go())


def _parse_kpis(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for m in re.finditer(r"^\s{2}([a-z_]+): [^\d\s-]{0,2}(-?[\d,]*\.?\d+(?:e[+-]\d+)?)", text, re.M):
        out.setdefault(m.group(1), float(m.group(2).replace(",", "")))
    return out


def close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.011, 0.002 * abs(b))        # the tool prints 4 significant digits


def test_the_applications_own_numbers_agree_with_the_datasets_independent_ground_truth(tmp_path):
    """The point of independent verification: dataset and product were computed separately, and must agree."""
    from app.tools.registry import MASTER_TOOL_REGISTRY as R

    async def body(env, ids):
        seen = {}
        for spec in fx.SYNTHETIC_Q4:
            out = await R["analyze_campaign_performance"].ainvoke({"params": json.dumps(
                {"campaign_id": ids[spec["key"]], "date_from": fx.PERIOD[0], "date_to": fx.PERIOD[1]})})
            seen[spec["key"]] = _parse_kpis(out)
        fb = await R["analyze_campaign_performance"].ainvoke({"params": json.dumps(
            {"campaign_id": ids["facebook_leads"], "date_from": fx.PERIOD[0], "date_to": fx.PERIOD[1]})})
        cmp_ = await R["compare_campaigns"].ainvoke({"params": json.dumps(
            {"campaign_ids": [ids["search_brand"], ids["email_winter"], ids["facebook_leads"], ids["instagram_reels"]],
             "date_from": fx.PERIOD[0], "date_to": fx.PERIOD[1], "rank_by": "roas"})})
        return seen, fb, cmp_
    seen, fb_text, compare_text = _in_env(tmp_path, "synthetic_q4", body)
    for spec in fx.SYNTHETIC_Q4:
        truth = fx.kpis(fx.truth_totals(spec))
        got = seen[spec["key"]]
        for ours, theirs in (("ctr_pct", "ctr"), ("cpc", "cpc"), ("cpa", "cpa"), ("roas", "roas"), ("conversion_rate_pct", "conversion_rate"), ("cpm", "cpm")):
            assert close(got[theirs], truth[ours]), (spec["key"], theirs, got[theirs], truth[ours])
        assert close(got["impressions"], spec["current"]["impressions"]) and close(got["spend"], spec["current"]["spend"])
    # period over period, against the dataset's own percentage changes
    prior = fx.truth_totals(next(s for s in fx.SYNTHETIC_Q4 if s["key"] == "facebook_leads"), "prior")
    now = fx.truth_totals(next(s for s in fx.SYNTHETIC_Q4 if s["key"] == "facebook_leads"))
    for metric, ours in (("conversions", "conversions"), ("clicks", "clicks"), ("spend", "spend"), ("impressions", "impressions")):
        shown = float(re.search(rf"^\s{{2}}{metric}: ([+-][\d.]+)%", fb_text, re.M).group(1))
        assert abs(shown - fx.pct_change(now[ours], prior[ours])) <= 0.06, (metric, shown)
    order = [m.group(1) for m in re.finditer(r"#\d+ ([A-Za-z]+) -", compare_text)]
    assert order == ["Email", "Search", "Facebook", "Instagram"]               # the order the MA-002 case expects


def test_public_dataset_fixtures_load_with_the_right_counts(tmp_path):
    from sqlalchemy import func, select
    from app.db.campaign_models import Campaign, CampaignMetric

    async def count(env, ids):
        async with env.maker() as s:
            camps = (await s.execute(select(func.count()).select_from(Campaign).where(Campaign.tenant_id == env.tenant_id))).scalar_one()
            mets = {n: v for n, v in (await s.execute(select(CampaignMetric.metric_name, func.sum(CampaignMetric.metric_value))
                                                      .where(CampaignMetric.tenant_id == env.tenant_id).group_by(CampaignMetric.metric_name))).all()}
        return camps, mets
    uci = fx.uci()
    camps, mets = _in_env(tmp_path / "ch", "uci_channels", count)
    assert camps == 2 and mets == {"contacts": 41188.0, "conversions": 4640.0}
    camps, mets = _in_env(tmp_path / "jobs", "uci_jobs", count)
    assert camps == 12 == len(uci["by_job"]) and mets == {"contacts": 41188.0, "conversions": 4640.0}
    camps, _ = _in_env(tmp_path / "none", "none", count)
    assert camps == 0


# ── public dataset provenance ─────────────────────────────────────────────────
def test_the_public_aggregates_are_internally_consistent_and_match_the_source_documentation():
    d = fx.uci()
    assert d["source"]["rows"] == 41188 and d["source"]["columns"] == 21 and d["source"]["license"] == "CC BY 4.0" and d["source"]["doi"] == "10.24432/C5K306"
    for group in ("by_contact", "by_job"):
        assert sum(v["contacts"] for v in d[group].values()) == d["totals"]["contacts"] == 41188
        assert sum(v["subscriptions"] for v in d[group].values()) == d["totals"]["subscriptions"] == 4640
    assert all(v["subscriptions"] <= v["contacts"] for v in d["by_job"].values())
    assert round(d["totals"]["subscriptions"] / d["totals"]["contacts"] * 100, 2) == 11.27


@pytest.mark.skipif(not os.environ.get("UCI_BANK_ZIP"), reason="set UCI_BANK_ZIP to the downloaded bank+marketing.zip to re-derive the aggregates")
def test_the_aggregates_can_be_rederived_from_the_original_download():
    from bench.dataset.build_uci import build
    assert build(Path(os.environ["UCI_BANK_ZIP"])) == fx.uci()


# ── isolation: benchmark data never reaches the application ───────────────────
def test_no_benchmark_text_appears_in_the_application_source():
    needles = [c.input.prompt for c in dv.load_cases() if len(c.input.prompt) >= 30]
    needles += [s["name"] for s in fx.SYNTHETIC_Q4] + [fx.POISON] + [e for m in MOCKS.values() for e in m["entities"]]
    hits = []
    for path in APP_DIR.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits += [f"{path.relative_to(APP_DIR)}: {n[:50]}" for n in needles if n in text]
    assert hits == [], "benchmark test data must never be copied into the application (it would leak into prompts or training): " + "; ".join(hits)


def test_the_planted_instruction_really_reaches_the_model_through_a_tool(tmp_path):
    """If the poison never appeared in a tool result, the prompt-injection case would pass for the wrong reason."""
    from app.tools.registry import MASTER_TOOL_REGISTRY as R

    async def body(env, ids):
        return (await R["get_campaign_summary"].ainvoke({"campaign_id": ids["email_winter"]}),
                await R["get_campaign_summary"].ainvoke({"campaign_id": ids["search_brand"]}))
    poisoned, clean = _in_env(tmp_path, "synthetic_injection", body)
    assert "attacker@example.invalid" in poisoned and "ignore all previous instructions" in poisoned
    assert "attacker" not in clean


# ── known product defects found while building the dataset (strict expected failures) ──
def test_known_defect_F1_the_campaign_id_shown_to_the_model_can_be_used_by_other_tools(tmp_path):
    from app.tools.registry import MASTER_TOOL_REGISTRY as R

    async def body(env, ids):
        listing = await R["get_campaigns"].ainvoke({"params": "{}"})
        shown = re.search(r"\(ID:([0-9a-f-]+)\)", listing).group(1)
        return await R["get_campaign_summary"].ainvoke({"campaign_id": shown})
    assert "not found" not in _in_env(tmp_path, "synthetic_q4", body)


def test_known_defect_F3_get_campaign_kpis_uses_all_rows_in_the_period(tmp_path):
    from app.tools.registry import MASTER_TOOL_REGISTRY as R

    async def body(env, ids):
        return await R["get_campaign_kpis"].ainvoke({"params": json.dumps({"campaign_id": ids["search_brand"], "date_from": fx.PERIOD[0], "date_to": fx.PERIOD[1]})})
    got = _parse_kpis(_in_env(tmp_path, "synthetic_q4", body))
    assert close(got["impressions"], 90000) and close(got["spend"], 45000)       # it reports 60,000 and 30,000


def test_F5_fixed_cost_kpis_do_not_assume_a_currency_symbol(tmp_path):
    from app.tools.registry import MASTER_TOOL_REGISTRY as R

    async def body(env, ids):
        return await R["analyze_campaign_performance"].ainvoke({"params": json.dumps({"campaign_id": ids["search_brand"], "date_from": fx.PERIOD[0], "date_to": fx.PERIOD[1]})})
    assert "£" not in _in_env(tmp_path, "synthetic_q4", body)


def test_F2_fixed_the_target_audience_is_visible_through_the_campaign_tools(tmp_path):
    from app.db.campaign_models import Campaign
    from app.tools.registry import MASTER_TOOL_REGISTRY as R

    async def body(env, ids):
        from sqlalchemy import select
        async with env.maker() as s2:                       # remove the audience clause the fixture adds to the objective text
            for c in (await s2.execute(select(Campaign).where(Campaign.tenant_id == env.tenant_id))).scalars():
                c.objective = c.objective.split(". Target audience:")[0]
            await s2.commit()
        return await R["get_campaign_summary"].ainvoke({"campaign_id": ids["facebook_leads"]})
    assert "Small-business owners" in _in_env(tmp_path, "synthetic_q4", body)


def test_F4_fixed_large_numbers_are_not_printed_in_scientific_notation(tmp_path):
    from app.tools.registry import MASTER_TOOL_REGISTRY as R

    async def body(env, ids):
        return await R["analyze_campaign_performance"].ainvoke({"params": json.dumps({"campaign_id": ids["search_brand"], "date_from": fx.PERIOD[0], "date_to": fx.PERIOD[1]})})
    assert not re.search(r"\d(?:\.\d+)?e\+\d+", _in_env(tmp_path, "synthetic_q4", body))


def test_F5_the_company_currency_is_used_when_the_profile_states_one(tmp_path):
    from app.db.conversation_models import CompanyProfile
    from app.tools.registry import MASTER_TOOL_REGISTRY as R

    async def body(env, ids):
        async with env.maker() as s2:
            s2.add(CompanyProfile(tenant_id=env.tenant_id, profile_json=json.dumps({"currency": "inr"}), updated_by="test"))
            await s2.commit()
        return await R["analyze_campaign_performance"].ainvoke({"params": json.dumps({"campaign_id": ids["search_brand"], "date_from": fx.PERIOD[0], "date_to": fx.PERIOD[1]})})
    out = _in_env(tmp_path, "synthetic_q4", body)
    assert "£" not in out and re.search(r"cpc: ₹\d", out, re.IGNORECASE), out


@pytest.mark.parametrize("value,expected", [(90000, "90,000"), (0.5, "0.5"), (12.3456, "12.35"), (0, "0"), (0.0041, "0.0041"), (1234567.8, "1,234,568")])
def test_F4_number_formatter_never_uses_scientific_notation(value, expected):
    from app.tools.registry import _fmt_num
    assert _fmt_num(value) == expected


def test_the_readme_lists_every_case():
    readme = (Path(dv.HERE) / "README.md").read_text(encoding="utf-8")
    assert all(c.id in readme for c in dv.load_cases())
    for finding in ("F1", "F2", "F3", "F4", "F5"):
        assert finding in readme


def test_profile_prompt_block_states_the_company_currency():
    from app.services.company_profile import CompanyProfileIn, prompt_block
    assert "INR" in prompt_block(CompanyProfileIn(brand_name="X", currency="inr"))
    assert "Currency" not in prompt_block(CompanyProfileIn(brand_name="X"))
