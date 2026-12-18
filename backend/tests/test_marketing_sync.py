"""
Marketing guided setup and automatic data sync (Digital Marketing Manager).

FAKED: Meta's Graph API (the provider's HTTP call) and Google Analytics' report (the provider's execute), because
there are no real accounts here. REAL: the API, auth, tenant isolation, integration manager, encryption, the sync
service, the database, the scheduler entry point and the campaign / KPI records.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from sqlalchemy import func, select

from app.db.campaign_models import Campaign, CampaignMetric
from app.db.integration_models import CapabilityGrant, Integration
from app.db.marketing_sync_models import MarketingExternalCampaign, MarketingSyncRun
from app.integrations import manager as mgr
from app.integrations.provider import CapabilityResult
from app.integrations.providers.facebook_provider import FacebookApiError, FacebookProvider, _ad_account_id
from app.integrations.providers.google_analytics_provider import GoogleAnalyticsProvider
from tests.conftest import _run as run

M = "/api/v1/marketing"
TOKEN = "FB-SECRET-TOKEN-123"


def make_integration(world, ptype, creds, tenant=None, status="connected", enabled=True, name=None):
    tenant = tenant or world.tenant_a

    async def go():
        async with world.maker() as s:
            row = Integration(tenant_id=tenant, provider_type=ptype, display_name=name or ptype, status=status,
                              is_enabled=enabled, encrypted_credentials=mgr._encrypt_credentials(creds), created_by="test")
            s.add(row)
            await s.commit()
            return row.id
    return run(go())


def query(world, stmt):
    async def go():
        async with world.maker() as s:
            return (await s.execute(stmt)).scalars().all()
    return run(go())


def count(world, model, **where):
    async def go():
        async with world.maker() as s:
            q = select(func.count()).select_from(model)
            for k, v in where.items():
                q = q.where(getattr(model, k) == v)
            return (await s.execute(q)).scalar_one()
    return run(go())


@pytest.fixture()
def fb(monkeypatch):
    """A fake Meta Graph API: one ad account, two campaigns, three days of insights."""
    st = type("S", (), {})()
    st.calls = []
    st.insights = [
        {"campaign_id": "111", "campaign_name": "Spring Sale", "date_start": "2026-12-01", "impressions": "1000", "clicks": "40", "spend": "12.50"},
        {"campaign_id": "111", "campaign_name": "Spring Sale", "date_start": "2026-12-02", "impressions": "1200", "clicks": "55", "spend": "15.00"},
        {"campaign_id": "222", "campaign_name": "Brand Awareness", "date_start": "2026-12-01", "impressions": "5000", "clicks": "20", "spend": "30.00"},
    ]
    st.campaigns = [{"id": "111", "name": "Spring Sale", "status": "ACTIVE", "objective": "OUTCOME_SALES"},
                    {"id": "222", "name": "Brand Awareness", "status": "PAUSED", "objective": "OUTCOME_AWARENESS"}]
    st.fail_insights = False

    async def fake_get(self, token, path, params):
        st.calls.append((token, path, dict(params)))
        if path == "/me/adaccounts":
            return {"data": [{"id": "act_1", "name": "Main account", "account_status": 1, "currency": "INR"}]}
        if path.endswith("/insights"):
            if st.fail_insights:
                raise FacebookApiError("Meta refused the request (permissions)")
            return {"data": list(st.insights)}
        if path.endswith("/campaigns"):
            return {"data": list(st.campaigns)}
        raise AssertionError(f"unexpected Graph path {path}")
    monkeypatch.setattr(FacebookProvider, "_get", fake_get)
    return st


@pytest.fixture()
def ga(monkeypatch):
    """GA4's report as the provider returns it (strings, YYYYMMDD dates)."""
    st = type("S", (), {})()
    st.calls = []
    st.rows = [
        {"date": "20261201", "sessionCampaignName": "diwali-offer", "sessions": "100", "conversions": "4", "totalRevenue": "250.5"},
        {"date": "20261202", "sessionCampaignName": "diwali-offer", "sessions": "120", "conversions": "6", "totalRevenue": "300"},
        {"date": "20261201", "sessionCampaignName": "(not set)", "sessions": "999", "conversions": "9", "totalRevenue": "1"},
        {"date": "20261201", "sessionCampaignName": "(direct)", "sessions": "888", "conversions": "8", "totalRevenue": "1"},
    ]

    async def fake_execute(self, capability_key, credentials, parameters):
        st.calls.append((capability_key, dict(parameters)))
        assert capability_key == "run_report"
        return CapabilityResult(data=list(st.rows), row_count=len(st.rows), source_label="Google Analytics 4 property 1")
    monkeypatch.setattr(GoogleAnalyticsProvider, "execute", fake_execute)
    return st


def post(world, who, path="/sync", **kw):
    return world.client.post(M + path, headers=world.auth(who), **kw)


def setup(world, who="a_admin"):
    r = world.client.get(M + "/setup", headers=world.auth(who))
    assert r.status_code == 200, r.text
    return r.json()


def step(body, key):
    return next(s for s in body["steps"] if s["key"] == key)


# ── Facebook: the real endpoint, and what lands in the campaign records ─────────
def test_facebook_sync_reads_the_insights_edge_and_creates_campaigns_with_daily_figures(world, fb):
    make_integration(world, "facebook", {"access_token": TOKEN}, name="Facebook")
    r = post(world, "a_admin")
    assert r.status_code == 200, r.text
    res = r.json()["results"]
    assert len(res) == 1 and res[0]["status"] == "ok" and res[0]["campaigns"] == 2 and res[0]["metrics"] == 9
    # Meta serves performance from /insights?level=campaign (campaign nodes do not have impressions/clicks/spend)
    ins = next(c for c in fb.calls if c[1] == "/act_1/insights")
    assert ins[2]["level"] == "campaign" and ins[2]["time_increment"] == "1" and ins[2]["date_preset"] == "last_30d"
    assert "status" not in ins[2]["fields"].split(",") and "impressions" in ins[2]["fields"]
    assert ins[0] == TOKEN and TOKEN not in r.text
    camps = {c.name: c for c in query(world, select(Campaign).where(Campaign.tenant_id == world.tenant_a))}
    assert set(camps) == {"Spring Sale", "Brand Awareness"}
    assert camps["Spring Sale"].status == "active" and camps["Brand Awareness"].status == "paused"
    assert camps["Spring Sale"].channel == "facebook" and camps["Spring Sale"].created_by == "sync:facebook"
    ms = {(m.metric_name, m.metric_date): m.metric_value for m in query(world, select(CampaignMetric).where(CampaignMetric.campaign_id == camps["Spring Sale"].id))}
    assert ms[("impressions", "2026-12-01")] == 1000 and ms[("clicks", "2026-12-02")] == 55 and ms[("spend", "2026-12-01")] == 12.5
    assert not any(k[0] in ("ctr", "cpc", "cpm") for k in ms)          # rates are calculated later, never stored


def test_a_second_sync_changes_nothing_and_a_revised_figure_is_updated_not_duplicated(world, fb):
    make_integration(world, "facebook", {"access_token": TOKEN})
    post(world, "a_admin")
    before = count(world, CampaignMetric, tenant_id=world.tenant_a)
    again = post(world, "a_admin").json()["results"][0]
    assert again["status"] == "ok" and again["metrics"] == 0 and again["campaigns"] == 2
    assert count(world, CampaignMetric, tenant_id=world.tenant_a) == before and count(world, Campaign, tenant_id=world.tenant_a) == 2
    fb.insights[0]["clicks"] = "41"                                             # Meta revised a day's figure
    revised = post(world, "a_admin").json()["results"][0]
    assert revised["metrics"] == 1 and count(world, CampaignMetric, tenant_id=world.tenant_a) == before
    assert any(c[2].get("date_preset") == "last_7d" for c in fb.calls[-4:])      # later syncs only re-read the recent window


def test_platform_status_follows_the_ad_account_but_the_name_is_not_overwritten(world, fb):
    make_integration(world, "facebook", {"access_token": TOKEN})
    post(world, "a_admin")

    async def rename():
        async with world.maker() as s:
            c = (await s.execute(select(Campaign).where(Campaign.name == "Spring Sale"))).scalar_one()
            c.name = "Spring Sale (our name)"
            await s.commit()
    run(rename())
    fb.campaigns[0]["status"] = "PAUSED"
    post(world, "a_admin")
    c = query(world, select(Campaign).where(Campaign.tenant_id == world.tenant_a, Campaign.name == "Spring Sale (our name)"))
    assert len(c) == 1 and c[0].status == "paused" and count(world, Campaign, tenant_id=world.tenant_a) == 2


def test_the_synced_numbers_feed_the_kpi_tools(world, fb):
    make_integration(world, "facebook", {"access_token": TOKEN})
    post(world, "a_admin")
    cid = query(world, select(Campaign.id).where(Campaign.name == "Spring Sale"))[0]
    metrics = world.client.get(f"/api/v1/campaigns/{cid}/metrics", headers=world.auth("a_admin")).json()
    assert {m["metric_name"] for m in metrics} == {"impressions", "clicks", "spend"}
    assert all(m["source"] == "facebook_sync" for m in metrics)


# ── GA4 ───────────────────────────────────────────────────────────────────────
def test_ga4_sync_maps_utm_campaigns_skips_non_campaigns_and_converts_dates(world, ga):
    make_integration(world, "google_analytics", {"access_token": "x"})
    res = post(world, "a_admin").json()["results"][0]
    assert res["status"] == "ok" and res["campaigns"] == 1 and res["metrics"] == 6
    call = ga.calls[0][1]
    assert call["dimensions"] == ["date", "sessionCampaignName"] and call["start_date"] == "30daysAgo" and call["end_date"] == "yesterday"
    c = query(world, select(Campaign).where(Campaign.tenant_id == world.tenant_a))
    assert [x.name for x in c] == ["diwali-offer"] and c[0].channel == "web analytics"
    ms = {(m.metric_name, m.metric_date): m.metric_value for m in query(world, select(CampaignMetric).where(CampaignMetric.campaign_id == c[0].id))}
    assert ms[("sessions", "2026-12-01")] == 100 and ms[("revenue", "2026-12-02")] == 300 and ms[("conversions", "2026-12-02")] == 6


# ── failures are isolated and visible ─────────────────────────────────────────
def test_one_failing_connection_does_not_stop_the_other_and_is_logged(world, fb, ga):
    make_integration(world, "facebook", {"access_token": TOKEN}, name="Facebook")
    make_integration(world, "google_analytics", {"access_token": "x"}, name="GA4")
    fb.fail_insights = True
    res = {r["provider_type"]: r for r in post(world, "a_admin").json()["results"]}
    assert res["facebook"]["status"] == "failed" and "permissions" in res["facebook"]["error"]
    assert res["google_analytics"]["status"] == "ok" and res["google_analytics"]["metrics"] == 6
    assert count(world, Campaign, tenant_id=world.tenant_a, created_by="sync:facebook") == 0     # nothing half-written
    runs = {r.provider_type: r for r in query(world, select(MarketingSyncRun))}
    assert runs["facebook"].status == "failed" and runs["google_analytics"].status == "ok"
    body = setup(world)
    assert step(body, "sync")["status"] in ("done", "attention")
    assert TOKEN not in json.dumps(body)


def test_disabled_or_unconnected_connections_are_not_synced_and_system_mode_still_checks(world, fb):
    broken = make_integration(world, "facebook", {"access_token": TOKEN}, status="failed")
    off = make_integration(world, "facebook", {"access_token": TOKEN}, enabled=False)
    assert post(world, "a_admin").json()["results"] == []
    assert not fb.calls

    async def direct():
        async with world.maker() as s:
            for iid in (broken, off):                          # system mode skips the role grant, not "connected and enabled"
                with pytest.raises((ValueError, PermissionError)):
                    await mgr.execute_capability(iid, "list_ad_accounts", {}, "platform-sync", world.tenant_a, s, system=True)
    run(direct())

    ok = make_integration(world, "facebook", {"access_token": TOKEN})

    async def normal():
        async with world.maker() as s:
            with pytest.raises(PermissionError):               # and the normal path, for a healthy connection, still needs a grant
                await mgr.execute_capability(ok, "list_ad_accounts", {}, "DIGITAL_MARKETING_MANAGER", world.tenant_a, s)
    run(normal())


# ── tenants and roles ─────────────────────────────────────────────────────────
def test_companies_are_isolated_and_only_admins_can_run_a_sync(world, fb):
    make_integration(world, "facebook", {"access_token": TOKEN}, tenant=world.tenant_a)
    assert post(world, "a_employee").status_code == 403
    assert post(world, "b_admin").json()["results"] == []                 # B has nothing connected; A's account is never used
    assert not fb.calls
    post(world, "a_admin")
    assert count(world, Campaign, tenant_id=world.tenant_b) == 0 and count(world, MarketingSyncRun, tenant_id=world.tenant_b) == 0
    assert world.client.get(M + "/sync/runs", headers=world.auth("a_employee")).status_code == 403
    assert world.client.get(M + "/sync/runs", headers=world.auth("b_admin")).json() == []
    assert len(world.client.get(M + "/sync/runs", headers=world.auth("a_admin")).json()) == 1


# ── the guided checklist ──────────────────────────────────────────────────────
def test_the_checklist_walks_from_nothing_connected_to_done(world, fb):
    b = setup(world)
    assert b["has_data_source"] is False and b["tip"] and b["can_manage"] is True
    assert [s["status"] for s in b["steps"]] == ["todo"] * 6 and step(b, "ads")["action"]["to"] == "/integrations"
    make_integration(world, "facebook", {"access_token": TOKEN}, name="Our Facebook")
    b = setup(world)
    assert step(b, "ads")["status"] == "done" and "Our Facebook" in step(b, "ads")["detail"]
    assert (b["done"], b["total"]) == (1, 4) and step(b, "analytics")["status"] == "optional"
    assert step(b, "access")["status"] == "todo" and step(b, "access")["action"]["kind"] == "grant"
    assert step(b, "sync")["status"] == "todo" and step(b, "sync")["action"]["kind"] == "sync"
    assert post(world, "a_admin", "/setup/grant-read").json()["granted"] >= 3
    post(world, "a_admin")
    b = setup(world)
    assert step(b, "access")["status"] == "done" and step(b, "sync")["status"] == "done" and "2 campaign" in step(b, "sync")["detail"]
    assert b["campaigns"] == 2 and b["tip"] is None and step(b, "brand")["status"] == "todo"
    # one data source is enough: the other two are optional and do not count against completion
    assert step(b, "analytics")["status"] == "optional" and step(b, "search")["status"] == "optional"
    assert (b["done"], b["total"]) == (3, 4)


def test_a_team_member_sees_the_status_but_gets_no_buttons(world, fb):
    make_integration(world, "facebook", {"access_token": TOKEN})
    b = setup(world, "a_employee")
    assert b["can_manage"] is False and all(s["action"] is None for s in b["steps"])
    assert setup(world, "b_admin")["has_data_source"] is False             # another company sees none of A's connections


def test_a_broken_connection_is_shown_as_needing_attention(world):
    make_integration(world, "facebook", {"access_token": TOKEN}, status="failed", name="Old Facebook")
    s = step(setup(world), "ads")
    assert s["status"] == "attention" and "reconnected" in s["detail"] and s["action"]["label"] == "Fix the connection"


def test_grant_read_allows_reading_only_and_is_idempotent(world, fb):
    iid = make_integration(world, "facebook", {"access_token": TOKEN})
    first = post(world, "a_admin", "/setup/grant-read").json()["granted"]
    grants = query(world, select(CapabilityGrant).where(CapabilityGrant.integration_id == iid))
    assert first == len(grants) and {g.role_key for g in grants} == {"DIGITAL_MARKETING_MANAGER"}
    assert {g.capability_key for g in grants} == {"list_pages", "get_page_insights", "list_ad_accounts", "get_campaign_metrics", "get_ad_metrics"}
    assert post(world, "a_admin", "/setup/grant-read").json()["granted"] == 0
    assert post(world, "a_employee", "/setup/grant-read").status_code == 403


# ── sample data ───────────────────────────────────────────────────────────────
def test_sample_data_is_labelled_loaded_once_and_removes_only_itself(world, fb):
    make_integration(world, "facebook", {"access_token": TOKEN})
    post(world, "a_admin")                                                  # two real (synced) campaigns
    r = post(world, "a_admin", "/sample-data").json()
    assert r["campaigns"] == 3 and r["metrics"] == 3 * 30 * 5
    assert post(world, "a_admin", "/sample-data").json() == {"campaigns": 0, "metrics": 0}
    names = [c.name for c in query(world, select(Campaign).where(Campaign.tenant_id == world.tenant_a, Campaign.created_by == "sample"))]
    assert len(names) == 3 and all(n.startswith("[Sample]") for n in names)
    assert setup(world)["sample_data"] is True
    assert count(world, CampaignMetric, tenant_id=world.tenant_a, source="sample") == 450
    assert world.client.delete(M + "/sample-data", headers=world.auth("a_employee")).status_code == 403
    assert world.client.delete(M + "/sample-data", headers=world.auth("a_admin")).json() == {"removed": 3}
    assert count(world, Campaign, tenant_id=world.tenant_a) == 2 and count(world, CampaignMetric, tenant_id=world.tenant_a, source="sample") == 0
    assert setup(world)["sample_data"] is False and count(world, CampaignMetric, source="facebook_sync") == 9


def test_sample_data_never_leaks_across_companies(world):
    post(world, "a_admin", "/sample-data")
    assert count(world, Campaign, tenant_id=world.tenant_b) == 0
    assert world.client.delete(M + "/sample-data", headers=world.auth("b_admin")).json() == {"removed": 0}
    assert count(world, Campaign, tenant_id=world.tenant_a) == 3


# ── the scheduler entry point ────────────────────────────────────────────────
def test_scheduled_sync_runs_when_due_and_skips_a_recent_one(world, fb):
    from app.services.marketing_sync import sync_all_due
    make_integration(world, "facebook", {"access_token": TOKEN}, tenant=world.tenant_a)
    make_integration(world, "facebook", {"access_token": TOKEN}, tenant=world.tenant_b)
    assert run(sync_all_due(world.maker, 6)) == 2                            # never synced: both companies are due
    assert {r.trigger for r in query(world, select(MarketingSyncRun))} == {"schedule"}
    assert run(sync_all_due(world.maker, 6)) == 0                            # synced moments ago
    assert count(world, Campaign, tenant_id=world.tenant_a) == 2 and count(world, Campaign, tenant_id=world.tenant_b) == 2
    ids_a = {r.campaign_id for r in query(world, select(MarketingExternalCampaign).where(MarketingExternalCampaign.tenant_id == world.tenant_a))}
    ids_b = {r.campaign_id for r in query(world, select(MarketingExternalCampaign).where(MarketingExternalCampaign.tenant_id == world.tenant_b))}
    assert ids_a and ids_b and not (ids_a & ids_b)
    assert run(sync_all_due(world.maker, 0)) == 2                            # interval elapsed: due again


def test_the_scheduler_can_be_switched_off(monkeypatch):
    from app.config import settings
    from app.services import monitoring_scheduler as sch
    monkeypatch.setattr(settings, "marketing_sync_enabled", False)
    monkeypatch.setattr(sch, "_marketing_task", None)
    sch._tick_marketing_sync()
    assert sch._marketing_task is None


# ── the Facebook provider itself ─────────────────────────────────────────────
@pytest.mark.parametrize("bad", ["me/../x", "act_12/../../13", "act_", "123abc", "", "act_1;DROP", "../me"])
def test_the_ad_account_id_must_be_exactly_an_account_id(bad):
    with pytest.raises(FacebookApiError):
        _ad_account_id(bad)
    assert _ad_account_id("123") == "act_123" and _ad_account_id("act_456") == "act_456"


def test_facebook_campaign_metrics_capability_merges_status_and_rejects_bad_options(fb):
    p = FacebookProvider()
    res = run(p.execute("get_campaign_metrics", {"access_token": TOKEN},
                        {"ad_account_id": "1", "fields": ["campaign_name", "impressions", "status"], "date_preset": "last_7d"}))
    assert res.success and res.row_count == 3 and res.data[0]["impressions"] == 1000.0 and res.data[0]["status"] == "ACTIVE"
    assert any(c[1] == "/act_1/insights" and c[2]["level"] == "campaign" for c in fb.calls)
    for params in ({"ad_account_id": "1", "date_preset": "forever"}, {"ad_account_id": "1", "time_increment": "7"},
                   {"ad_account_id": "1", "fields": ["password"]}, {"ad_account_id": "../me"}):
        out = run(p.execute("get_campaign_metrics", {"access_token": TOKEN}, params))
        assert not out.success and out.error
    ads = run(p.execute("get_ad_metrics", {"access_token": TOKEN}, {"ad_account_id": "act_1"}))
    assert ads.success and any(c[2].get("level") == "ad" for c in fb.calls)


def test_the_marketing_module_can_be_switched_off(world):
    r = world.client.post("/api/v1/modules/DIGITAL_MARKETING_MANAGER/deactivate", headers=world.auth("a_admin"))
    assert r.status_code == 200, r.text
    assert world.client.get(M + "/setup", headers=world.auth("a_admin")).status_code == 403
