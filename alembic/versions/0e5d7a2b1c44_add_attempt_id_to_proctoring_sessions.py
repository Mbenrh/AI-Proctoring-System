"""add attempt id to proctoring sessions

Revision ID: 0e5d7a2b1c44
Revises: ddb9fa875990
Create Date: 2026-12-16

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0e5d7a2b1c44"
down_revision: Union[str, Sequence[str], None] = "ddb9fa875990"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "proctoring_sessions",
        sa.Column("attempt_id", sa.String(length=128), nullable=True),
    )
    op.create_index(
        op.f("ix_proctoring_sessions_attempt_id"),
        "proctoring_sessions",
        ["attempt_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_proctoring_sessions_attempt_id"),
        table_name="proctoring_sessions",
    )
    op.drop_column("proctoring_sessions", "attempt_id")
