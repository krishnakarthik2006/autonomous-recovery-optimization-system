"""add created_at to analysis_runs

Revision ID: 3b3ef62e9fd4
Revises: 7998e690f8f8
Create Date: 2026-12-27 14:11:09.555203

"""
from typing import Sequence, Union
from datetime import datetime, timezone

from alembic import op
import sqlalchemy as sa

revision: str = '3b3ef62e9fd4'
down_revision: Union[str, None] = '7998e690f8f8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Add as nullable first so SQLite can backfill existing rows
    op.add_column(
        "analysis_runs",
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
    )
    # Backfill existing rows with current UTC time
    op.execute(
        "UPDATE analysis_runs SET created_at = '%s' WHERE created_at IS NULL"
        % datetime.now(timezone.utc).isoformat()
    )
    # For MySQL/PostgreSQL we could now make it NOT NULL, but SQLite does not
    # support ALTER COLUMN. Leave nullable=True in SQLite; the ORM default
    # ensures new rows always have a value.


def downgrade() -> None:
    op.drop_column("analysis_runs", "created_at")
