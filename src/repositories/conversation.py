from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session
from src.exceptions import ConversationNotFound
from src.models.conversation import Answer, Conversation


# Not in the course, which answers each question on its own (README.md).
class ConversationRepository:
    def __init__(self, session: Session):
        self.session = session

    def latest_answers(self, conversation_id: UUID, count: int) -> list[Answer]:
        """
        The Conversation's latest Answers, at most so many, in the order they were saved.

        Raises:
            ConversationNotFound: PostgreSQL holds no Conversation of that id
        """
        if self.session.get(Conversation, conversation_id) is None:
            raise ConversationNotFound(f"No Conversation {conversation_id}")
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
