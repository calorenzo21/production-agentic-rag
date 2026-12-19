"""Record whether the agent wrote each Answer, and its steps, and let an Answer written without a Search have no Search mode.

The Answers saved before were not written by the agent, so they have no steps (ADR 0008).

Revision ID: 0005
Revises: 0004
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("answers", sa.Column("agentic", sa.Boolean(), server_default=sa.false(), nullable=False))
    op.add_column("answers", sa.Column("reasoning_steps", sa.JSON(), nullable=True))
    # The agent refuses an Out-of-scope question without a Search.
    op.alter_column("answers", "search_mode", existing_type=sa.String(), nullable=True)


def downgrade() -> None:
    # The agent's refusals of Out-of-scope questions cannot be held without a Search mode, so they go, and with them the
    # Conversations that held nothing else, which exist only with an Answer. The downgrade cannot bring them back.
    op.execute("DELETE FROM answers WHERE search_mode IS NULL")
    op.execute(
        "DELETE FROM conversations WHERE NOT EXISTS (SELECT 1 FROM answers WHERE answers.conversation_id = conversations.id)"
    )
    op.alter_column("answers", "search_mode", existing_type=sa.String(), nullable=False)
    op.drop_column("answers", "reasoning_steps")
    op.drop_column("answers", "agentic")
