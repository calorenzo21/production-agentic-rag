"""
Migration 0006, which records how many Chunks each Answer was written from, on Answers saved before it, in a database of
its own in the disposable PostgreSQL.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, create_engine, inspect, make_url, text
from src.config import get_settings
from src.db.interfaces.base import BaseDatabase

ALEMBIC = Config(Path(__file__).parents[3] / "alembic.ini")


@pytest.fixture
def database_at_0005(migrated_database: BaseDatabase) -> Iterator[Engine]:
    """A database of its own at revision 0005, which the migrations reach through the settings, as they do in the stack."""
    server = make_url(get_settings().postgres_database_url)
    admin = create_engine(server, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text("CREATE DATABASE migration_0006"))
    url = server.set(database="migration_0006")
    try:
        with pytest.MonkeyPatch.context() as environment:
            environment.setenv("POSTGRES_DATABASE_URL", url.render_as_string(hide_password=False))
            get_settings.cache_clear()
            command.upgrade(ALEMBIC, "0005")
            engine = create_engine(url)
            yield engine
            engine.dispose()
    finally:
        get_settings.cache_clear()
        with admin.connect() as connection:
            connection.execute(text("DROP DATABASE migration_0006 WITH (FORCE)"))
        admin.dispose()


def start(connection: Connection, conversation_id: str) -> None:
    """Start the Conversation, unless it was started already."""
    connection.execute(text("INSERT INTO conversations (id) VALUES (:id) ON CONFLICT DO NOTHING"), {"id": conversation_id})


def save(engine: Engine, conversation_id: str, question: str) -> None:
    """Save an Answer in the Conversation, starting it, as /ask saved one before 0006: without how many Chunks it used."""
    with engine.begin() as connection:
        start(connection, conversation_id)
        connection.execute(
            text(
                """
                INSERT INTO answers (conversation_id, question, search_query, text, sources, model, top_k, use_hybrid,
                                     search_mode)
                VALUES (:conversation_id, :question, :question, 'An Answer.', '[]', 'llama3.2:1b', 3, true, 'hybrid')
                """
            ),
            {"conversation_id": conversation_id, "question": question},
        )


def save_with_chunks_used(engine: Engine, conversation_id: str, question: str, chunks_used: int) -> None:
    """Save an Answer in the Conversation, starting it, as 0006 allows: with how many Chunks it was written from."""
    with engine.begin() as connection:
        start(connection, conversation_id)
        connection.execute(
            text(
                """
                INSERT INTO answers (conversation_id, question, search_query, text, sources, model, top_k, use_hybrid,
                                     search_mode, chunks_used)
                VALUES (:conversation_id, :question, :question, 'An Answer.', '[]', 'llama3.2:1b', 3, true, 'hybrid',
                        :chunks_used)
                """
            ),
            {"conversation_id": conversation_id, "question": question, "chunks_used": chunks_used},
        )


def answer_columns(engine: Engine) -> set[str]:
    """The names of the columns of the answers table."""
    return {column["name"] for column in inspect(engine).get_columns("answers")}


CONVERSATION = "0c7f3e2a-5b1d-4f8e-9a6c-2d4b8e1f7a90"


def test_upgrading_keeps_the_answers_saved_before_each_without_how_many_chunks_it_used(database_at_0005: Engine) -> None:
    save(database_at_0005, CONVERSATION, "What is attention?")
    save(database_at_0005, CONVERSATION, "What does it cost?")

    command.upgrade(ALEMBIC, "0006")

    with database_at_0005.connect() as connection:
        answers = connection.execute(text("SELECT question, chunks_used FROM answers ORDER BY id")).all()
    # None rather than 0, as an Answer can be written from no Chunk, as a refusal is.
    assert [tuple(answer) for answer in answers] == [("What is attention?", None), ("What does it cost?", None)]


def test_downgrading_drops_how_many_chunks_each_answer_used_and_keeps_the_answers(database_at_0005: Engine) -> None:
    command.upgrade(ALEMBIC, "0006")
    save_with_chunks_used(database_at_0005, CONVERSATION, "What is attention?", 3)

    command.downgrade(ALEMBIC, "0005")

    with database_at_0005.connect() as connection:
        questions = connection.execute(text("SELECT question FROM answers")).scalars().all()
    assert ("chunks_used" in answer_columns(database_at_0005), questions) == (False, ["What is attention?"])
