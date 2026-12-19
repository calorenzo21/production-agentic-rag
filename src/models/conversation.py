import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String, Text, false, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from src.models.base import Base


# Not in the course, which answers each question on its own (README.md).
class Conversation(Base):
    """A researcher's successive questions and the Answers to them. It exists once its first Answer is saved."""

    __tablename__ = "conversations"

    # The same kind of UUID as a Paper's.
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # When its first Answer was saved, in the same transaction, so at the same time as the Answer.
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    # In the order they were saved. PostgreSQL deletes them with it, so SQLAlchemy need not load them to.
    answers: Mapped[list["Answer"]] = relationship(order_by="Answer.id", passive_deletes=True)


class Answer(Base):
    """An Answer saved in its Conversation, once complete, with the question it replies to and what it was written with."""

    __tablename__ = "answers"

    # In the order the Answers were saved, which is their order in their Conversation.
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # The question as the researcher wrote it, and the standalone question it was found with.
    question: Mapped[str] = mapped_column(Text, nullable=False)
    search_query: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    # The Sources as they were shown, each with its arXiv ID, title and PDF link, copied rather than referenced, so that a
    # Paper's later Version does not change an earlier Answer.
    sources: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    # The settings it was answered with.
    model: Mapped[str] = mapped_column(String, nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    use_hybrid: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # NULL without Categories, rather than JSON's null.
    categories: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    # NULL for the agent's refusal of an Out-of-scope question, written without a Search.
    search_mode: Mapped[str | None] = mapped_column(String, nullable=True)
    # How many Chunks it was written from, 0 when none was, as for a refusal. NULL for the Answers saved before it was
    # recorded, as none of them recorded it.
    chunks_used: Mapped[int | None] = mapped_column(Integer, nullable=True)
    saved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    # Whether the agent wrote it, through /ask-agentic, and if so the steps it took, as /ask-agentic returned them. False,
    # and NULL, for the Answers saved before the agent, as none of them was its.
    agentic: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=false())
    reasoning_steps: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
