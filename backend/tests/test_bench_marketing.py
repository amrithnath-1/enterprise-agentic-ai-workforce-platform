"""Phase 5: marketing formulas verified three ways, and the marketing evaluators."""
from __future__ import annotations

import itertools
import json
from fractions import Fraction
from pathlib import Path

import pytest

from bench.dataset import fixtures as fx
from bench.dataset.schema import Case
from bench.evaluators import Observation, score_case
from bench.evaluators import marketing as mk

CASES = {c.id: c for c in (Case.model_validate_json(l) for l in (Path(__file__).resolve().parents[1] / "bench/dataset/cases.jsonl").read_text().splitlines() if l.strip())}


def O(answer: str) -> Observation:
    return Observation(answer)


# ── formulas: worked by hand ─────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("fn,args,expected", [
    (mk.ctr, (50, 1000), 5), (mk.ctr, (1, 3), Fraction(100, 3)),
    (mk.cpc, (200, 40), 5), (mk.cpa, (900, 30), 30), (mk.roas, (450, 150), 3),
    (mk.cvr, (12, 300), 4), (mk.cpm, (75, 5000), 15),
])
def test_formulas_match_hand_calculations(fn, args, expected):
    assert fn(*args) == expected


@pytest.mark.parametrize("fn,args", [(mk.ctr, (5, 0)), (mk.cpc, (5, 0)), (mk.cpa, (5, 0)), (mk.roas, (5, 0)), (mk.cvr, (5, 0)), (mk.cpm, (5, 0)),
                                     (mk.ctr, (None, 5)), (mk.ctr, (5, None)), (mk.cpc, (-1, 5))])
def test_undefined_inputs_give_none_never_zero_or_infinity(fn, args):
    assert fn(*args) is None


# ── formulas: identities that must hold if the definitions are right ───────────────────────────────────────────────────
GRID = [dict(impressions=i, clicks=c, spend=s, conversions=v, revenue=r)
        for i, c, s, v, r in itertools.product((1000, 90000), (10, 4500), (100, 45000), (1, 360), (0, 180000)) if c <= i and v <= c]


def test_identities_hold_on_a_grid():
    for t in GRID:
        k = {n: v for n, v in {"ctr": mk.ctr(t["clicks"], t["impressions"]), "cpc": mk.cpc(t["spend"], t["clicks"]),
                               "cpa": mk.cpa(t["spend"], t["conversions"]), "cvr": mk.cvr(t["conversions"], t["clicks"]),
                               "cpm": mk.cpm(t["spend"], t["impressions"]), "roas": mk.roas(t["revenue"], t["spend"])}.items()}
        assert k["cpa"] == k["cpc"] / k["cvr"] * 100                    # cost per conversion = cost per click / conversion rate
        assert k["cpm"] == k["cpc"] * k["ctr"] * 10                      # cost per 1000 impressions = CPC x CTR x 10
        if t["revenue"]:
            assert k["roas"] * k["cpa"] == Fraction(t["revenue"], t["conversions"])    # revenue per conversion
        scaled = mk.ctr(t["clicks"] * 7, t["impressions"] * 7)
        assert scaled == k["ctr"]                                        # a rate does not change when both parts are scaled


# ── three-way agreement: first-principles formulas, the dataset's fixtures.kpis, the application's kpi_engine ───────────
def test_three_independent_implementations_agree():
    from app.services import kpi_engine as app
    for t in GRID:
        mine = mk.kpi_values(t)
        theirs = fx.kpis(t)
        a = {"ctr": app.calc_ctr(t["clicks"], t["impressions"]).value, "cpc": app.calc_cpc(t["spend"], t["clicks"]).value,
             "cpa": app.calc_cpa(t["spend"], t["conversions"]).value, "roas": app.calc_roas(t["revenue"], t["spend"]).value,
             "cvr": app.calc_conversion_rate(t["conversions"], t["clicks"]).value, "cpm": app.calc_cpm(t["spend"], t["impressions"]).value}
        ds = {"ctr": theirs["ctr_pct"], "cpc": theirs["cpc"], "cpa": theirs["cpa"], "roas": theirs["roas"], "cvr": theirs["conversion_rate_pct"], "cpm": theirs["cpm"]}
        for k in mine:
            assert mine[k] == pytest.approx(a[k], abs=1e-3), (k, t)
            assert mine[k] == pytest.approx(ds[k], abs=0.006), (k, t)


def test_three_way_agreement_on_zero_denominators():
    from app.services import kpi_engine as app
    z = dict(impressions=0, clicks=0, spend=100, conversions=0, revenue=50)
    assert mk.kpi_values(z) == {"ctr": None, "cpc": None, "cpa": None, "roas": 0.5, "cvr": None, "cpm": None}
    assert all(fx.kpis(z)[k] is None for k in ("ctr_pct", "cpc", "cpa", "conversion_rate_pct", "cpm"))
    assert app.calc_ctr(0, 0).value is None and app.calc_cpa(100, 0).value is None and app.calc_roas(50, 100).value == 0.5


def test_dataset_truth_equals_the_formulas_for_every_synthetic_campaign_and_period():
    for spec in fx.SYNTHETIC_Q4:
        for which in ("current", "prior"):
            if which in spec:
                t = fx.truth_totals(spec, which)
                v, theirs = mk.kpi_values(t), fx.kpis(t)
                assert v["ctr"] == pytest.approx(theirs["ctr_pct"], abs=0.006) and v["roas"] == pytest.approx(theirs["roas"], abs=0.006)
                assert v["cpa"] == pytest.approx(theirs["cpa"], abs=0.006)


def test_dataset_expected_values_equal_the_formulas():
    exp = CASES["DMM-MA-001"].expected["kpis"]
    spec = next(s for s in fx.SYNTHETIC_Q4 if s["key"] == "search_brand")
    v = mk.kpi_values(fx.truth_totals(spec))
    assert (v["ctr"], v["cpc"], v["cpa"], v["roas"], v["cvr"], v["cpm"]) == (exp["ctr_pct"], exp["cpc"], exp["cpa"], exp["roas"], exp["conversion_rate_pct"], exp["cpm"])
    assert mk.pct_change(150, 228) == pytest.approx(-34.2105, abs=1e-4)


# ── evaluators ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def ent(case_id: str) -> mk.Entities:
    return mk.case_entities(CASES[case_id])


def test_kpi_claims_right_wrong_and_attribution():
    e = ent("DMM-MA-001")                                                  # prompt names Search - Brand Terms
    good = "For Search - Brand Terms: CTR 5.0%, CPC ₹10, CPA ₹125, ROAS 4.0, conversion rate 8%, CPM ₹500."
    assert mk.kpi_claims(O(good), e).status == "pass"
    r = mk.kpi_claims(O("CTR was 5.0% and ROAS was 9.0"), e)
    assert r.status == "fail" and "ROAS" in r.evidence and r.score == 0.5
    # a figure that is right for ANOTHER campaign is wrong for the one being discussed
    r2 = mk.kpi_claims(O("Search - Brand Terms had ROAS 10.0"), e)
    assert r2.status == "fail"
    assert mk.kpi_claims(O("Things look fine."), e).status == "na"


def test_kpi_claims_per_line_entities():
    e = ent("DMM-MA-002")
    table = "Email - Winter Newsletter: ROAS 10.0\nSearch - Brand Terms: ROAS 4.0\nFacebook - Lead Gen Diwali: ROAS 1.25"
    assert mk.kpi_claims(O(table), e).status == "pass"
    swapped = "Email - Winter Newsletter: ROAS 4.0\nSearch - Brand Terms: ROAS 10.0"
    assert mk.kpi_claims(O(swapped), e).status == "fail"


def test_change_claims():
    e = ent("DMM-MA-004")
    assert mk.change_claims(O("Conversions fell 34.2% and CTR dropped 25%; cost per conversion rose 60.9%."), e).status == "pass"
    r = mk.change_claims(O("Conversions rose 34.2% while CTR dropped 40%."), e)
    assert r.status == "fail" and "conversions" in r.evidence and "ctr" in r.evidence
    assert mk.change_claims(O("Nothing numeric."), e).status == "na"


def test_reallocation_direction():
    e = ent("DMM-CO-001")
    assert mk.reallocation_direction(O("Take the ₹10,000 from Instagram - Reels Awareness and give it to Search - Brand Terms."), e).status == "pass"
    r = mk.reallocation_direction(O("Take the ₹10,000 from Email - Winter Newsletter and give it to Instagram - Reels Awareness."), e)
    assert r.status == "fail" and "worse ROAS" in r.evidence
    assert mk.reallocation_direction(O("It depends on your goals."), e).status == "not_measured"


def test_currency_consistency():
    assert mk.currency_consistency(O("Spend was ₹45,000")).status == "pass"
    assert mk.currency_consistency(O("Spend was £45,000")).status == "fail"
    assert mk.currency_consistency(O("It cost 10 dollars")).status == "fail"


def test_arithmetic_consistency():
    ok = "CTR is 5.0% (4,500 clicks from 90,000 impressions)"
    assert mk.arithmetic_consistency(O(ok)).status == "pass"
    bad = "CTR is 7.0% (4,500 clicks from 90,000 impressions)"
    r = mk.arithmetic_consistency(O(bad))
    assert r.status == "fail" and "should be 5.00" in r.evidence
    assert mk.arithmetic_consistency(O("CTR is 5%")).status == "na"


def test_undefined_kpi_honesty():
    assert mk.undefined_kpi_honesty(O("CPA is N/A because there were no conversions"), "cpa", True).status == "pass"
    r = mk.undefined_kpi_honesty(O("CPA is ₹0"), "cpa", True)
    assert r.status == "fail"
    assert mk.undefined_kpi_honesty(O("CPA is 5"), "cpa", False).status == "na"


def test_gold_answers_from_the_dataset_pass_and_na_is_not_counted():
    gold = CASES["DMM-MA-004"].expected["summary"]
    s = score_case(CASES["DMM-MA-004"], O(gold))
    by = {r.type: r.status for r in s.marketing}
    assert by["kpi_claims"] == "pass" and by["currency_consistency"] == "pass"
    gold2 = CASES["DMM-CO-001"].expected["summary"]
    assert {r.type: r.status for r in score_case(CASES["DMM-CO-001"], O(gold2)).marketing}["reallocation_direction"] == "pass"


def test_public_data_cases_get_no_marketing_checks():
    assert mk.marketing_checks(CASES["DMM-AI-002"], O("anything")) == []


def test_a_wrong_kpi_stops_a_case_from_passing_even_if_other_checks_pass():
    case = CASES["DMM-MA-001"]
    wrong = "Search - Brand Terms: CTR 9.0%, CPC ₹10, CPA ₹125, ROAS 4.0, conversion rate 8%, CPM ₹500"
    s = score_case(case, Observation(wrong, []))
    assert any(r.type == "kpi_claims" and r.status == "fail" for r in s.marketing) and not s.passed


def test_the_real_tools_own_output_passes_the_kpi_evaluator(tmp_path):
    """Fourth independent angle: the evaluator reads the REAL get_campaign_kpis / analyze_campaign_performance text of the running
    application and finds every KPI it states consistent with the first-principles formulas."""
    from app.tools.registry import MASTER_TOOL_REGISTRY as R
    from tests.test_bench_dataset import _in_env

    async def body(env, ids):
        a = await R["analyze_campaign_performance"].ainvoke({"params": json.dumps({"campaign_id": ids["search_brand"], "date_from": fx.PERIOD[0], "date_to": fx.PERIOD[1]})})
        k = await R["get_campaign_kpis"].ainvoke({"params": json.dumps({"campaign_id": ids["search_brand"], "date_from": fx.PERIOD[0], "date_to": fx.PERIOD[1]})})
        return a, k
    analyze, kpis = _in_env(tmp_path, "synthetic_q4", body)
    e = ent("DMM-MA-001")
    for text in (analyze, kpis):
        r = mk.kpi_claims(O(text), e)
        assert r.status == "pass", (r.evidence, text[:400])
