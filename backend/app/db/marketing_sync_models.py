"""
Marketing data sync: which external campaign became which internal campaign, and a log of each sync.

  marketing_external_campaigns   one row per (connection, external campaign id) -> the internal Campaign it feeds, so a
                                 re-sync updates the same campaign instead of creating a duplicate.
  marketing_sync_runs            what each sync did and whether it worked (shown in the guided setup, never secrets).
Tenant-scoped; deleting a company or a connection removes its rows.
"""
from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models import Base


def _uuid() -> str:
    return str(uuid.uuid4())


class MarketingExternalCampaign(Base):
    __tablename__ = "marketing_external_campaigns"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("companies.id", ondelete="CASCADE"), nullable=False)
    integration_id: Mapped[str] = mapped_column(String(36), ForeignKey("integration_catalog.id", ondelete="CASCADE"), nullable=False)
    provider_type: Mapped[str] = mapped_column(String(64), nullable=False)
    external_id: Mapped[str] = mapped_column(String(255), nullable=False)
    campaign_id: Mapped[str] = mapped_column(String(36), ForeignKey("campaigns.id", ondelete="CASCADE"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        UniqueConstraint("tenant_id", "integration_id", "external_id", name="uq_marketing_external_campaign"),
        Index("ix_marketing_external_campaigns_campaign", "campaign_id"),
    )


class MarketingSyncRun(Base):
    __tablename__ = "marketing_sync_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("companies.id", ondelete="CASCADE"), nullable=False)
    integration_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    provider_type: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    trigger: Mapped[str] = mapped_column(String(16), nullable=False, default="manual")      # manual | schedule
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="ok")           # ok | failed
    campaigns_seen: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metrics_written: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (Index("ix_marketing_sync_runs_tenant_started", "tenant_id", "started_at"),)
