"""initial schema

Revision ID: 7998e690f8f8
Revises:
Create Date: 2026-12-20 18:17:10.571934

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

revision: str = '7998e690f8f8'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Use get_bind() to check if table already exists (created by create_all at startup)
    bind = op.get_bind()
    inspector = inspect(bind)
    if "analysis_runs" not in inspector.get_table_names():
        op.create_table(
            "analysis_runs",
            sa.Column("id", sa.Integer(), primary_key=True, index=True, nullable=False),
            sa.Column("name", sa.String(128), nullable=False),
            sa.Column("status", sa.String(32), nullable=False, server_default="completed"),
            sa.Column("score", sa.Float(), nullable=False),
            sa.Column("result", sa.JSON(), nullable=False),
        )


def downgrade() -> None:
    op.drop_table("analysis_runs")
