"""
Migration 0005, which records whether the agent wrote each Answer, and its steps (ADR 0008), on Answers saved before it,
in a database of its own in the disposable PostgreSQL.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, create_engine, make_url, text
from src.config import get_settings
from src.db.interfaces.base import BaseDatabase

ALEMBIC = Config(Path(__file__).parents[3] / "alembic.ini")


@pytest.fixture
def database_at_0004(migrated_database: BaseDatabase) -> Iterator[Engine]:
    """A database of its own at revision 0004, which the migrations reach through the settings, as they do in the stack."""
    server = make_url(get_settings().postgres_database_url)
    admin = create_engine(server, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text("CREATE DATABASE migration_0005"))
    url = server.set(database="migration_0005")
    try:
        with pytest.MonkeyPatch.context() as environment:
            environment.setenv("POSTGRES_DATABASE_URL", url.render_as_string(hide_password=False))
            get_settings.cache_clear()
            command.upgrade(ALEMBIC, "0004")
            engine = create_engine(url)
            yield engine
            engine.dispose()
    finally:
        get_settings.cache_clear()
        with admin.connect() as connection:
            connection.execute(text("DROP DATABASE migration_0005 WITH (FORCE)"))
        admin.dispose()


def start(connection: Connection, conversation_id: str) -> None:
    """Start the Conversation, unless it was started already."""
    connection.execute(text("INSERT INTO conversations (id) VALUES (:id) ON CONFLICT DO NOTHING"), {"id": conversation_id})


def save(engine: Engine, conversation_id: str, question: str) -> None:
    """Save an Answer in the Conversation, starting it, as /ask saved one before 0005."""
    with engine.begin() as connection:
        start(connection, conversation_id)
        connection.execute(
            text(
                """
                INSERT INTO answers (conversation_id, question, search_query, text, sources, model, top_k, use_hybrid,
                                     search_mode)
                VALUES (:conversation_id, :question, :question, 'An Answer.', '[]', 'llama3.2:1b', 3, true, 'bm25')
                """
            ),
            {"conversation_id": conversation_id, "question": question},
        )


def save_a_refusal(engine: Engine, conversation_id: str, question: str) -> None:
    """Save the agent's refusal of an Out-of-scope question in the Conversation, starting it, as 0005 allows: without a Search."""
    with engine.begin() as connection:
        start(connection, conversation_id)
        connection.execute(
            text(
                """
                INSERT INTO answers (conversation_id, question, search_query, text, sources, model, top_k, use_hybrid,
                                     search_mode, agentic, reasoning_steps)
                VALUES (:conversation_id, :question, :question, 'A refusal.', '[]', 'llama3.2:1b', 3, true, NULL, true,
                        '[{"step": "scope", "score": 5, "in_scope": false}]')
                """
            ),
            {"conversation_id": conversation_id, "question": question},
        )


def held(engine: Engine) -> list[tuple[str, str]]:
    """Each Answer held, as its Conversation's id and its question, in the order they were saved."""
    with engine.connect() as connection:
        return [tuple(row) for row in connection.execute(text("SELECT conversation_id::text, question FROM answers ORDER BY id"))]


CONVERSATION = "0c7f3e2a-5b1d-4f8e-9a6c-2d4b8e1f7a90"
ANOTHER = "1d8a4f3b-6c2e-4a9f-8b7d-3e5c9f2a8b01"


def test_upgrading_marks_the_answers_saved_before_as_not_the_agents_without_steps(database_at_0004: Engine) -> None:
    save(database_at_0004, CONVERSATION, "What is attention?")

    command.upgrade(ALEMBIC, "0005")

    with database_at_0004.connect() as connection:
        answers = connection.execute(text("SELECT question, agentic, reasoning_steps FROM answers")).all()
    assert [tuple(answer) for answer in answers] == [("What is attention?", False, None)]


def test_downgrading_removes_the_refusals_saved_without_a_search_and_the_conversations_they_alone_started(
    database_at_0004: Engine,
) -> None:
    command.upgrade(ALEMBIC, "0005")
    save(database_at_0004, CONVERSATION, "What is attention?")
    save_a_refusal(database_at_0004, CONVERSATION, "How do I bake bread?")
    save_a_refusal(database_at_0004, ANOTHER, "How do I cook rice?")

    command.downgrade(ALEMBIC, "0004")

    with database_at_0004.connect() as connection:
        conversations = connection.execute(text("SELECT id::text FROM conversations")).scalars().all()
    assert (held(database_at_0004), conversations) == ([(CONVERSATION, "What is attention?")], [CONVERSATION])
