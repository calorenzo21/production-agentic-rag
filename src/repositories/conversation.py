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

    def save_answer(self, answer: Answer, conversation_id: UUID | None) -> UUID:
        """
        Save the Answer in the Conversation, or with no Conversation, in a new one, which exists from then on, as it is
        saved with its first Answer, in one transaction.

        :returns: The id of the Conversation the Answer was saved in
        """
        if conversation_id is None:
            conversation = Conversation()
            self.session.add(conversation)
            # Which gives the new Conversation its id.
            self.session.flush()
            conversation_id = conversation.id
        answer.conversation_id = conversation_id
        self.session.add(answer)
        self.session.commit()
        return conversation_id
