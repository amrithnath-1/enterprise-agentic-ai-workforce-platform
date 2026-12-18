"""
Marketing data sync: keeps the Digital Marketing Manager's campaign records up to date from the company's connected
ad and analytics accounts, so the role has real numbers without anyone typing them in.

What it syncs (read only; nothing is ever written back to the external system):
  Facebook Ads      each campaign, with daily impressions, clicks and spend              (source "facebook_sync")
  Google Analytics  each campaign name in GA4 (UTM), with daily sessions, conversions, revenue (source "ga4_sync")

How:
  * Runs per company, under that company's own connections. The platform runs it (admin button, or every few hours
    from the scheduler), so it does not need an AI employee's capability grant: ``execute_capability(system=True)``
    still requires the connection to be connected and enabled.
  * Idempotent: a campaign is matched by (connection, external id), and a daily figure by (campaign, name, date,
    source). Running it twice changes nothing; a revised figure is updated, not duplicated.
  * Isolated: one failing connection never stops the others, and its partial writes are rolled back.
  * Only additive figures are stored. Rates (CTR, CPC, CPM) are calculated later by the KPI engine from clicks,
    impressions and spend, so units can never disagree.
  * Records and the run log carry no credentials and no raw provider payloads.
"""
from __future__ import annotations

import json
import logging
import math
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.campaign_models import Campaign, CampaignMetric
from app.db.integration_models import Integration
from app.db.marketing_sync_models import MarketingExternalCampaign, MarketingSyncRun
from app.integrations import manager as integration_manager

logger = logging.getLogger(__name__)

SYNC_PROVIDERS = ("facebook", "google_analytics")
SOURCE_BY_PROVIDER = {"facebook": "facebook_sync", "google_analytics": "ga4_sync"}
LABEL_BY_PROVIDER = {"facebook": "Facebook Ads", "google_analytics": "Google Analytics"}
FIRST_SYNC_WINDOW = {"facebook": "last_30d", "google_analytics": "30daysAgo"}
LATER_SYNC_WINDOW = {"facebook": "last_7d", "google_analytics": "7daysAgo"}
MAX_AD_ACCOUNTS = 5
FACEBOOK_STATUS = {"ACTIVE": "active", "PAUSED": "paused", "ARCHIVED": "completed", "DELETED": "cancelled"}
GA_NON_CAMPAIGNS = {"(not set)", "(direct)", "(organic)", "(referral)", "(cross-network)", "(data not available)", ""}
SAMPLE_MARK = "sample"


def _iso_date(value: Any) -> str:
    s = str(value or "").strip()
    if len(s) == 8 and s.isdigit():          # GA4 sends YYYYMMDD
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s[:10]


def _num(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class _Writer:
    """Idempotent upserts of campaigns and daily figures for ONE connection."""

    def __init__(self, tenant_id: str, integration: Integration, db: AsyncSession) -> None:
        self.tenant_id, self.integration, self.db = tenant_id, integration, db
        self.source = SOURCE_BY_PROVIDER[integration.provider_type]
        self.mapping: dict[str, str] = {}
        self._metrics: dict[str, dict[tuple[str, str], CampaignMetric]] = {}
        self.campaigns: set[str] = set()
        self.metrics_written = 0

    async def load(self) -> None:
        rows = (await self.db.execute(select(MarketingExternalCampaign).where(
            MarketingExternalCampaign.tenant_id == self.tenant_id,
            MarketingExternalCampaign.integration_id == self.integration.id))).scalars().all()
        self.mapping = {r.external_id: r.campaign_id for r in rows}

    async def campaign_for(self, external_id: str, name: str, status: str | None, channel: str, objective: str) -> str:
        cid = self.mapping.get(external_id)
        if cid:
            if status:                       # the platform is the source of truth for run state, not for the name
                camp = await self.db.get(Campaign, cid)
                if camp is not None and camp.tenant_id == self.tenant_id and camp.created_by.startswith("sync:") and camp.status != status:
                    camp.status = status
        else:
            cid = str(uuid.uuid4())
            self.db.add(Campaign(
                id=cid, tenant_id=self.tenant_id, name=(name or external_id)[:255], objective=objective,
                status=status or "active", channel=channel,
                created_by=f"sync:{self.integration.provider_type}",
                metadata_json=json.dumps({"source": self.source, "external_id": external_id[:120]})))
            await self.db.flush()
            self.db.add(MarketingExternalCampaign(
                id=str(uuid.uuid4()), tenant_id=self.tenant_id, integration_id=self.integration.id,
                provider_type=self.integration.provider_type, external_id=external_id[:255], campaign_id=cid))
            await self.db.flush()
            self.mapping[external_id] = cid
        self.campaigns.add(cid)
        return cid

    async def put(self, campaign_id: str, name: str, date: str, value: float | None) -> None:
        if value is None or not date:
            return
        if campaign_id not in self._metrics:
            rows = (await self.db.execute(select(CampaignMetric).where(
                CampaignMetric.tenant_id == self.tenant_id, CampaignMetric.campaign_id == campaign_id,
                CampaignMetric.source == self.source))).scalars().all()
            self._metrics[campaign_id] = {(r.metric_name, r.metric_date): r for r in rows}
        cache = self._metrics[campaign_id]
        existing = cache.get((name, date))
        if existing is not None:
            if abs(existing.metric_value - value) > 1e-9:
                existing.metric_value = value
                self.metrics_written += 1
            return
        row = CampaignMetric(id=str(uuid.uuid4()), campaign_id=campaign_id, tenant_id=self.tenant_id, metric_name=name,
                             metric_value=value, metric_date=date, source=self.source, metadata_json="{}",
                             recorded_by=f"sync:{self.integration.provider_type}")
        self.db.add(row)
        cache[(name, date)] = row
        self.metrics_written += 1


async def _exec(integration: Integration, capability: str, params: dict[str, Any], tenant_id: str, db: AsyncSession):
    return await integration_manager.execute_capability(
        integration_id=integration.id, capability_key=capability, parameters=params,
        role_key="platform-sync", tenant_id=tenant_id, db=db, system=True)


async def _sync_facebook(integration: Integration, tenant_id: str, db: AsyncSession, first: bool) -> tuple[_Writer, list[str]]:
    w = _Writer(tenant_id, integration, db)
    await w.load()
    accounts = await _exec(integration, "list_ad_accounts", {}, tenant_id, db)
    if not accounts.success:
        raise RuntimeError(accounts.error or "Could not list the ad accounts")
    problems: list[str] = []
    ok = 0
    for acct in (accounts.data if isinstance(accounts.data, list) else [])[:MAX_AD_ACCOUNTS]:
        res = await _exec(integration, "get_campaign_metrics", {
            "ad_account_id": acct.get("id"), "date_preset": (FIRST_SYNC_WINDOW if first else LATER_SYNC_WINDOW)["facebook"],
            "time_increment": "1", "limit": 500,
            "fields": ["campaign_name", "impressions", "clicks", "spend"]}, tenant_id, db)
        if not res.success:
            problems.append(f"{acct.get('name') or acct.get('id')}: {res.error}")
            continue
        ok += 1
        for row in res.data if isinstance(res.data, list) else []:
            ext = str(row.get("campaign_id") or "").strip()
            if not ext:
                continue
            status = FACEBOOK_STATUS.get(str(row.get("status") or "").upper())
            cid = await w.campaign_for(ext, str(row.get("campaign_name") or ext), status, "facebook",
                                       f"Imported from Facebook Ads ({acct.get('name') or acct.get('id')})")
            date = _iso_date(row.get("date_start"))
            for metric in ("impressions", "clicks", "spend"):
                await w.put(cid, metric, date, _num(row.get(metric)))
    if ok == 0 and problems:
        raise RuntimeError(problems[0])
    return w, problems


async def _sync_ga4(integration: Integration, tenant_id: str, db: AsyncSession, first: bool) -> tuple[_Writer, list[str]]:
    w = _Writer(tenant_id, integration, db)
    await w.load()
    res = await _exec(integration, "run_report", {
        "start_date": (FIRST_SYNC_WINDOW if first else LATER_SYNC_WINDOW)["google_analytics"], "end_date": "yesterday",
        "dimensions": ["date", "sessionCampaignName"], "metrics": ["sessions", "conversions", "totalRevenue"],
        "row_limit": 1000}, tenant_id, db)
    if not res.success:
        raise RuntimeError(res.error or "Google Analytics returned no report")
    for row in res.data if isinstance(res.data, list) else []:
        name = str(row.get("sessionCampaignName") or "").strip()
        if name.lower() in GA_NON_CAMPAIGNS:
            continue
        cid = await w.campaign_for(name, name, "active", "web analytics", "Campaign seen in Google Analytics (UTM campaign name)")
        date = _iso_date(row.get("date"))
        await w.put(cid, "sessions", date, _num(row.get("sessions")))
        await w.put(cid, "conversions", date, _num(row.get("conversions")))
        await w.put(cid, "revenue", date, _num(row.get("totalRevenue")))
    return w, []


_SYNCERS = {"facebook": _sync_facebook, "google_analytics": _sync_ga4}


def _safe_error(exc: Exception) -> str:
    text = str(exc).strip() or type(exc).__name__
    return text[:300]


async def sync_integration(integration: Integration, tenant_id: str, db: AsyncSession, trigger: str = "manual") -> dict[str, Any]:
    """One connection. Never raises: a failure is recorded in the run log and returned."""
    started = datetime.now(timezone.utc)
    first = (await db.execute(select(func.count()).select_from(MarketingSyncRun).where(
        MarketingSyncRun.tenant_id == tenant_id, MarketingSyncRun.integration_id == integration.id,
        MarketingSyncRun.status == "ok"))).scalar_one() == 0
    result: dict[str, Any] = {"integration_id": integration.id, "provider_type": integration.provider_type,
                              "name": integration.display_name, "label": LABEL_BY_PROVIDER.get(integration.provider_type, integration.provider_type)}
    try:
        async with db.begin_nested():
            writer, problems = await _SYNCERS[integration.provider_type](integration, tenant_id, db, first)
            await db.flush()
        result.update(status="ok", campaigns=len(writer.campaigns), metrics=writer.metrics_written,
                      error="; ".join(problems)[:300] if problems else None)
    except Exception as exc:  # noqa: BLE001 - one connection's failure must not stop the others
        logger.warning("Marketing sync failed for integration %s: %s", integration.id, type(exc).__name__)
        result.update(status="failed", campaigns=0, metrics=0, error=_safe_error(exc))
    db.add(MarketingSyncRun(
        id=str(uuid.uuid4()), tenant_id=tenant_id, integration_id=integration.id, provider_type=integration.provider_type,
        trigger=trigger, status=result["status"], campaigns_seen=result["campaigns"], metrics_written=result["metrics"],
        error=result.get("error"), started_at=started, finished_at=datetime.now(timezone.utc)))
    await db.flush()
    return result


async def sync_tenant(tenant_id: str, db: AsyncSession, trigger: str = "manual") -> list[dict[str, Any]]:
    """Every connected, enabled marketing connection of one company."""
    integrations = (await db.execute(select(Integration).where(
        Integration.tenant_id == tenant_id, Integration.provider_type.in_(SYNC_PROVIDERS),
        Integration.status == "connected", Integration.is_enabled == True))).scalars().all()  # noqa: E712
    return [await sync_integration(i, tenant_id, db, trigger) for i in integrations]


async def sync_all_due(session_factory, interval_hours: int) -> int:
    """Scheduler entry: syncs each company whose last run is older than ``interval_hours``. Returns companies synced.

    The first query is cross-tenant by design (it only lists which companies have a connection); each company is then
    synced in its own session under its own tenant id.
    """
    async with session_factory() as s:
        tenants = [t for (t,) in (await s.execute(select(Integration.tenant_id).where(
            Integration.provider_type.in_(SYNC_PROVIDERS), Integration.status == "connected",
            Integration.is_enabled == True).distinct())).all()]  # noqa: E712
    cutoff = datetime.now(timezone.utc) - timedelta(hours=interval_hours)
    done = 0
    for tenant_id in tenants:
        try:
            async with session_factory() as s:
                last = (await s.execute(select(func.max(MarketingSyncRun.started_at)).where(
                    MarketingSyncRun.tenant_id == tenant_id))).scalar_one()
                if last is not None and (last if last.tzinfo else last.replace(tzinfo=timezone.utc)) > cutoff:
                    continue
                await sync_tenant(tenant_id, s, trigger="schedule")
                await s.commit()
                done += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("Scheduled marketing sync failed for a company: %s", type(exc).__name__)
    return done


async def last_runs(tenant_id: str, db: AsyncSession, limit: int = 10) -> list[dict[str, Any]]:
    rows = (await db.execute(select(MarketingSyncRun).where(MarketingSyncRun.tenant_id == tenant_id)
                             .order_by(MarketingSyncRun.started_at.desc()).limit(limit))).scalars().all()
    return [{"id": r.id, "provider_type": r.provider_type, "label": LABEL_BY_PROVIDER.get(r.provider_type, r.provider_type),
             "trigger": r.trigger, "status": r.status, "campaigns": r.campaigns_seen, "metrics": r.metrics_written,
             "error": r.error, "started_at": r.started_at.isoformat() if r.started_at else None,
             "finished_at": r.finished_at.isoformat() if r.finished_at else None} for r in rows]


# ── clearly labelled sample data ──────────────────────────────────────────────

_SAMPLE_CAMPAIGNS = (
    ("[Sample] Spring Offer: Facebook", "facebook", 12000, 52000, 3.1, 0.021),
    ("[Sample] Brand Search: Google", "google", 6500, 21000, 4.4, 0.047),
    ("[Sample] Newsletter Relaunch", "email", 1500, 9000, 1.0, 0.034),
)


async def sample_data_present(tenant_id: str, db: AsyncSession) -> bool:
    return (await db.execute(select(func.count()).select_from(Campaign).where(
        Campaign.tenant_id == tenant_id, Campaign.created_by == SAMPLE_MARK))).scalar_one() > 0


async def load_sample_data(tenant_id: str, db: AsyncSession) -> dict[str, int]:
    """Three made-up campaigns with 30 days of figures, so the AI employee has something to show before anything is
    connected. Every record says it is a sample, and ``remove_sample_data`` deletes exactly these."""
    if await sample_data_present(tenant_id, db):
        return {"campaigns": 0, "metrics": 0}
    today = datetime.now(timezone.utc).date()
    metrics = 0
    for name, channel, budget, impressions, cpc, conv_rate in _SAMPLE_CAMPAIGNS:
        cid = str(uuid.uuid4())
        db.add(Campaign(id=cid, tenant_id=tenant_id, name=name, objective="Sample data: not a real campaign", status="active",
                        channel=channel, budget=float(budget), created_by=SAMPLE_MARK,
                        description="Made-up figures so you can try the marketing assistant. Remove them from the setup checklist.",
                        metadata_json=json.dumps({"sample": True})))
        await db.flush()
        for back in range(30, 0, -1):
            day = (today - timedelta(days=back)).isoformat()
            wave = 1 + 0.25 * math.sin(back / 3.0 + len(name))       # a gentle, repeatable weekly-ish wobble
            imp = round(impressions / 30 * wave)
            clicks = round(imp * 0.028 * (1.0 + 0.1 * math.cos(back / 2.0)))
            spend = round(clicks * cpc, 2)
            conversions = round(clicks * conv_rate * 10)
            for metric, value in (("impressions", imp), ("clicks", clicks), ("spend", spend), ("conversions", conversions),
                                  ("revenue", round(conversions * 38.0, 2))):
                db.add(CampaignMetric(id=str(uuid.uuid4()), campaign_id=cid, tenant_id=tenant_id, metric_name=metric,
                                      metric_value=float(value), metric_date=day, source=SAMPLE_MARK, metadata_json="{}",
                                      recorded_by=SAMPLE_MARK))
                metrics += 1
    await db.flush()
    return {"campaigns": len(_SAMPLE_CAMPAIGNS), "metrics": metrics}


async def remove_sample_data(tenant_id: str, db: AsyncSession) -> int:
    ids = [c for (c,) in (await db.execute(select(Campaign.id).where(
        Campaign.tenant_id == tenant_id, Campaign.created_by == SAMPLE_MARK))).all()]
    if not ids:
        return 0
    await db.execute(delete(CampaignMetric).where(CampaignMetric.tenant_id == tenant_id, CampaignMetric.campaign_id.in_(ids)))
    await db.execute(delete(Campaign).where(Campaign.tenant_id == tenant_id, Campaign.id.in_(ids)))
    await db.flush()
    return len(ids)
