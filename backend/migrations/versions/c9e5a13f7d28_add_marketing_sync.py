"""add_marketing_sync

Revision ID: c9e5a13f7d28
Revises: b8d4f02e6c17
Create Date: 2026-12-17 12:00:00.000000

Marketing data sync: the mapping from external campaigns to internal campaigns, and a log of sync runs.
Additive: two new tables; no existing table or row changes. Downgrade drops only these tables.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "c9e5a13f7d28"
down_revision: Union[str, None] = "b8d4f02e6c17"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "marketing_external_campaigns",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("tenant_id", sa.String(36), sa.ForeignKey("companies.id", ondelete="CASCADE"), nullable=False),
        sa.Column("integration_id", sa.String(36), sa.ForeignKey("integration_catalog.id", ondelete="CASCADE"), nullable=False),
        sa.Column("provider_type", sa.String(64), nullable=False),
        sa.Column("external_id", sa.String(255), nullable=False),
        sa.Column("campaign_id", sa.String(36), sa.ForeignKey("campaigns.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("tenant_id", "integration_id", "external_id", name="uq_marketing_external_campaign"),
    )
    op.create_index("ix_marketing_external_campaigns_campaign", "marketing_external_campaigns", ["campaign_id"])
    op.create_table(
        "marketing_sync_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("tenant_id", sa.String(36), sa.ForeignKey("companies.id", ondelete="CASCADE"), nullable=False),
        sa.Column("integration_id", sa.String(36), nullable=True),
        sa.Column("provider_type", sa.String(64), nullable=False, server_default=""),
        sa.Column("trigger", sa.String(16), nullable=False, server_default="manual"),
        sa.Column("status", sa.String(16), nullable=False, server_default="ok"),
        sa.Column("campaigns_seen", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("metrics_written", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_marketing_sync_runs_tenant_started", "marketing_sync_runs", ["tenant_id", "started_at"])


def downgrade() -> None:
    op.drop_index("ix_marketing_sync_runs_tenant_started", table_name="marketing_sync_runs")
    op.drop_table("marketing_sync_runs")
    op.drop_index("ix_marketing_external_campaigns_campaign", table_name="marketing_external_campaigns")
    op.drop_table("marketing_external_campaigns")
