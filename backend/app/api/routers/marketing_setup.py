"""
Marketing guided setup (Digital Marketing Manager): a checklist that shows a non-technical person what is connected,
what is missing and what to do next, plus one-click actions: allow the assistant to read the connected data, pull the
numbers in now, and load / remove clearly labelled sample data.

  GET    /api/v1/marketing/setup              checklist (any member of the company can see where things stand)
  POST   /api/v1/marketing/setup/grant-read   admin: let the Digital Marketing Manager READ the connected data
  POST   /api/v1/marketing/sync               admin: sync Facebook Ads / Google Analytics now
  GET    /api/v1/marketing/sync/runs          admin: recent sync runs
  POST   /api/v1/marketing/sample-data        admin: load labelled sample campaigns
  DELETE /api/v1/marketing/sample-data        admin: remove exactly the sample campaigns

Nothing here writes to an external system, and granting only ever covers read / analytics capabilities.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import get_current_user, is_admin_user, require_admin
from app.db.campaign_models import Campaign
from app.db.integration_models import CapabilityGrant, Integration
from app.db.models import KnowledgeDocument, User
from app.db.session import get_db
from app.integrations import manager as integration_manager
from app.integrations.integration_registry import integration_registry
from app.integrations.provider import CapabilityCategory
from app.schemas.integration_framework import CapabilityGrantCreate
from app.services import marketing_sync as ms
from app.services.modules import require_module

ROLE = "DIGITAL_MARKETING_MANAGER"
SOURCES = (
    ("analytics", "google_analytics", "Google Analytics", "Website visits, where they come from and what they do.",
     "Connect Google Analytics"),
    ("search", "google_search_console", "Google Search Console", "How your website appears in Google Search (SEO).",
     "Connect Search Console"),
    ("ads", "facebook", "Facebook Ads", "Your Facebook and Instagram ad campaigns, spend and results.",
     "Connect Facebook"),
)
READ_CATEGORIES = (CapabilityCategory.READ, CapabilityCategory.ANALYTICS)

router = APIRouter(prefix="/api/v1/marketing", tags=["marketing-setup"], dependencies=[Depends(require_module(ROLE))])


async def _connected(tenant_id: str, db: AsyncSession) -> dict[str, list[Integration]]:
    rows = (await db.execute(select(Integration).where(
        Integration.tenant_id == tenant_id, Integration.provider_type.in_([s[1] for s in SOURCES]),
        Integration.is_enabled == True))).scalars().all()  # noqa: E712
    out: dict[str, list[Integration]] = {}
    for r in rows:
        out.setdefault(r.provider_type, []).append(r)
    return out


def _read_capabilities(provider_type: str) -> list[str]:
    provider = integration_registry.get(provider_type)
    if provider is None:
        return []
    return [c.key for c in provider.get_capabilities() if c.category in READ_CATEGORIES]


async def _missing_grants(tenant_id: str, integrations: list[Integration], db: AsyncSession) -> int:
    missing = 0
    for i in integrations:
        granted = {g.capability_key for g in (await db.execute(select(CapabilityGrant).where(
            CapabilityGrant.tenant_id == tenant_id, CapabilityGrant.integration_id == i.id,
            CapabilityGrant.role_key == ROLE, CapabilityGrant.is_granted == True))).scalars().all()}  # noqa: E712
        missing += len([c for c in _read_capabilities(i.provider_type) if c not in granted])
    return missing


@router.get("/setup")
async def setup_status(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    tenant = user.tenant_id
    admin = is_admin_user(user)
    by_type = await _connected(tenant, db)
    steps: list[dict[str, Any]] = []
    for key, ptype, title, why, button in SOURCES:
        items = by_type.get(ptype, [])
        good = [i for i in items if i.status == "connected"]
        if good:
            steps.append({"key": key, "title": title, "why": why, "status": "done",
                          "detail": f"Connected: {good[0].display_name}", "action": None})
        elif items:
            steps.append({"key": key, "title": title, "why": why, "status": "attention",
                          "detail": f"{items[0].display_name} needs to be reconnected (status: {items[0].status}).",
                          "action": {"kind": "link", "label": "Fix the connection", "to": "/integrations"} if admin else None})
        else:
            steps.append({"key": key, "title": title, "why": why, "status": "todo", "detail": "Not connected yet.",
                          "action": {"kind": "link", "label": button, "to": "/integrations"} if admin else None})
    connected = [i for ptype in by_type.values() for i in ptype if i.status == "connected"]
    if connected:                              # one source is enough: the others are offered, but never count against completion
        for st in steps:
            if st["status"] == "todo":
                st.update(status="optional", detail="Not connected. Optional: add it for a fuller picture.")

    missing = await _missing_grants(tenant, connected, db) if connected else 0
    if not connected:
        steps.append({"key": "access", "title": "Let the assistant read your data", "status": "todo", "detail": "Connect a data source first.",
                      "why": "Without this permission the assistant cannot see your numbers.", "action": None})
    elif missing:
        steps.append({"key": "access", "title": "Let the assistant read your data", "status": "todo",
                      "detail": "Your connections exist, but the marketing assistant has not been allowed to read them.",
                      "why": "Read access only: it can look at numbers, never change anything in those accounts.",
                      "action": {"kind": "grant", "label": "Allow read access"} if admin else None})
    else:
        steps.append({"key": "access", "title": "Let the assistant read your data", "status": "done",
                      "detail": "The marketing assistant can read your connected data (read only).",
                      "why": "Read access only: it can look at numbers, never change anything in those accounts.", "action": None})

    runs = await ms.last_runs(tenant, db, 5)
    ok_run = next((r for r in runs if r["status"] == "ok"), None)
    sync_targets = [i for i in connected if i.provider_type in ms.SYNC_PROVIDERS]
    if not sync_targets:
        steps.append({"key": "sync", "title": "Bring your numbers in", "status": "todo",
                      "detail": "Connect Google Analytics or Facebook Ads, and your campaigns and numbers will appear here automatically.",
                      "why": "The numbers update by themselves every few hours; nobody types them in.", "action": None})
    elif runs and runs[0]["status"] == "failed":
        steps.append({"key": "sync", "title": "Bring your numbers in", "status": "attention",
                      "detail": f"The last update failed: {runs[0]['error'] or 'unknown error'}",
                      "why": "The numbers update by themselves every few hours; nobody types them in.",
                      "action": {"kind": "sync", "label": "Try again"} if admin else None})
    elif ok_run:
        steps.append({"key": "sync", "title": "Bring your numbers in", "status": "done",
                      "detail": f"Last updated {ok_run['started_at'][:16].replace('T', ' ')} UTC: {ok_run['campaigns']} campaign(s), {ok_run['metrics']} figure(s) changed.",
                      "why": "The numbers update by themselves every few hours; nobody types them in.",
                      "action": {"kind": "sync", "label": "Update now"} if admin else None})
    else:
        steps.append({"key": "sync", "title": "Bring your numbers in", "status": "todo", "detail": "Nothing has been pulled in yet.",
                      "why": "The numbers update by themselves every few hours; nobody types them in.",
                      "action": {"kind": "sync", "label": "Update now"} if admin else None})

    docs = (await db.execute(select(func.count()).select_from(KnowledgeDocument).where(KnowledgeDocument.tenant_id == tenant))).scalar_one()
    steps.append({"key": "brand", "title": "Add your brand guidelines", "status": "done" if docs else "todo",
                  "detail": f"{docs} document(s) in the knowledge library." if docs else "No documents yet.",
                  "why": "The assistant writes in your tone only if it can read your brand and tone-of-voice documents.",
                  "action": None if docs or not admin else {"kind": "link", "label": "Open the library", "to": "/library"}})

    campaigns = (await db.execute(select(func.count()).select_from(Campaign).where(Campaign.tenant_id == tenant))).scalar_one()
    sample = await ms.sample_data_present(tenant, db)
    counted = [s for s in steps if s["status"] != "optional"]
    done = sum(1 for s in counted if s["status"] == "done")
    return {
        "steps": steps, "done": done, "total": len(counted), "campaigns": campaigns,
        "has_data_source": bool(connected), "sample_data": sample, "last_runs": runs, "can_manage": admin,
        "tip": None if connected or campaigns else "Want to look around first? Load sample data to try the assistant before connecting anything.",
    }


@router.post("/setup/grant-read")
async def grant_read_access(admin: User = Depends(require_admin), db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    """Allow the Digital Marketing Manager to READ every connected marketing data source. Read / analytics capabilities only."""
    by_type = await _connected(admin.tenant_id, db)
    granted = 0
    for ptype in by_type.values():
        for i in ptype:
            if i.status != "connected":
                continue
            have = {g.capability_key for g in (await db.execute(select(CapabilityGrant).where(
                CapabilityGrant.tenant_id == admin.tenant_id, CapabilityGrant.integration_id == i.id,
                CapabilityGrant.role_key == ROLE, CapabilityGrant.is_granted == True))).scalars().all()}  # noqa: E712
            for cap in _read_capabilities(i.provider_type):
                if cap not in have:
                    await integration_manager.create_capability_grant(
                        i.id, CapabilityGrantCreate(role_key=ROLE, capability_key=cap, granted_by=admin.email or "admin"),
                        admin.tenant_id, db)
                    granted += 1
    return {"granted": granted}


@router.post("/sync")
async def sync_now(admin: User = Depends(require_admin), db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    results = await ms.sync_tenant(admin.tenant_id, db, trigger="manual")
    return {"results": results, "message": "Nothing is connected yet." if not results else None}


@router.get("/sync/runs")
async def sync_runs(admin: User = Depends(require_admin), db: AsyncSession = Depends(get_db)) -> list[dict[str, Any]]:
    return await ms.last_runs(admin.tenant_id, db, 20)


@router.post("/sample-data")
async def add_sample_data(admin: User = Depends(require_admin), db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    return await ms.load_sample_data(admin.tenant_id, db)


@router.delete("/sample-data")
async def delete_sample_data(admin: User = Depends(require_admin), db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    return {"removed": await ms.remove_sample_data(admin.tenant_id, db)}
