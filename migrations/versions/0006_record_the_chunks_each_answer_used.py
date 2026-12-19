"""Record how many Chunks each Answer was written from, so that a reopened Conversation can show it.

The Answers saved before were saved without it, so they hold none.

Revision ID: 0006
Revises: 0005
"""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("answers", sa.Column("chunks_used", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("answers", "chunks_used")
