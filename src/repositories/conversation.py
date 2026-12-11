from datetime import datetime
from uuid import UUID

from sqlalchemy import Row, func, select
from sqlalchemy.orm import Session, aliased
from src.exceptions import ConversationNotFound
from src.models.conversation import Answer, Conversation


# Not in the course, which answers each question on its own (README.md).
class ConversationRepository:
    def __init__(self, session: Session):
        self.session = session

    def get_all(self, limit: int, offset: int) -> list[Row[tuple[UUID, str, datetime, datetime]]]:
        """
        A page of the Conversations, the one whose last Answer is newest first, each as its id, its first question as its
        name, when it began and when its last Answer was saved.
        """
        # Each Conversation's first and last Answers, by their ids, which are in the order the Answers were saved, where
        # their times need not be: PostgreSQL's clock can step back between two saves, as a VM's does.
        ends = (
            select(
                Answer.conversation_id,
                func.min(Answer.id).label("first_answer_id"),
                func.max(Answer.id).label("last_answer_id"),
            )
            .group_by(Answer.conversation_id)
            .subquery()
        )
        first_answer, last_answer = aliased(Answer), aliased(Answer)
        stmt = (
            select(
                Conversation.id,
                first_answer.question.label("name"),
                Conversation.started_at,
                last_answer.saved_at.label("last_answer_saved_at"),
            )
            .join(ends, ends.c.conversation_id == Conversation.id)
            .join(first_answer, first_answer.id == ends.c.first_answer_id)
            .join(last_answer, last_answer.id == ends.c.last_answer_id)
            .order_by(ends.c.last_answer_id.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.execute(stmt).all())

    def get_count(self) -> int:
        """How many Conversations PostgreSQL holds."""
        return self.session.scalar(select(func.count()).select_from(Conversation)) or 0

    def get(self, conversation_id: UUID) -> Conversation:
        """
        The Conversation of that id, whose Answers load in the order they were saved.

        Raises:
            ConversationNotFound: PostgreSQL holds no Conversation of that id
        """
        conversation = self.session.get(Conversation, conversation_id)
        if conversation is None:
            raise ConversationNotFound(f"No Conversation {conversation_id}")
        return conversation

    def delete(self, conversation_id: UUID) -> None:
        """
        Delete the Conversation of that id, and its Answers, which PostgreSQL deletes with it.

        Raises:
            ConversationNotFound: PostgreSQL holds no Conversation of that id
        """
        self.session.delete(self.get(conversation_id))
        self.session.commit()

    def latest_answers(self, conversation_id: UUID, count: int) -> list[Answer]:
        """
        The Conversation's latest Answers, at most so many, in the order they were saved.

        Raises:
            ConversationNotFound: PostgreSQL holds no Conversation of that id
        """
        self.get(conversation_id)
        latest_first = select(Answer).where(Answer.conversation_id == conversation_id).order_by(Answer.id.desc()).limit(count)
        return list(reversed(self.session.scalars(latest_first).all()))

    def save_answer(self, answer: Answer, conversation_id: UUID, *, starts_conversation: bool) -> None:
        """
        Save the Answer in the Conversation of that id. An Answer that starts its Conversation is saved with it, in one
        transaction, so the Conversation exists from then on, under the id given.
        """
        if starts_conversation:
            self.session.add(Conversation(id=conversation_id))
            # Before the Answer, which refers to it.
            self.session.flush()
        answer.conversation_id = conversation_id
        self.session.add(answer)
        self.session.commit()
