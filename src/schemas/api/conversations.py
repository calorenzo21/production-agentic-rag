from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from src.schemas.api.ask import ReasoningStep, Source


# Not in the course, which answers each question on its own (README.md).
class ConversationListItem(BaseModel):
    """A Conversation as the list returns it, without its Answers."""

    id: UUID = Field(..., description="The id a question gives as its conversation_id to continue the Conversation")
    # Conversations have no titles of their own, and are never renamed.
    name: str = Field(..., description="Its first question, as written")
    started_at: datetime = Field(..., description="When its first Answer was saved, with which it began")
    last_answer_saved_at: datetime = Field(..., description="When its last Answer was saved")

    model_config = ConfigDict(from_attributes=True)


class ConversationListResponse(BaseModel):
    """A page of the Conversations PostgreSQL holds, the one whose last Answer is newest first, and how many it holds."""

    conversations: list[ConversationListItem]
    total: int


class SavedAnswer(BaseModel):
    """An Answer as its Conversation holds it, with the question it replies to and what it was written with."""

    question: str = Field(..., description="The question, as the researcher wrote it")
    search_query: str = Field(
        ...,
        description=(
            "The question the Search used: for a follow-up, the standalone question its model rewrote it into, and for a "
            "Conversation's first question, the question as written"
        ),
    )
    text: str = Field(..., description="The Answer's text")
    sources: list[Source] = Field(..., description="Its Sources as they were shown, whatever Version of each is held since")
    model: str = Field(..., description="The Ollama model that wrote it")
    top_k: int = Field(..., description="How many of the best-matching Chunks it asked for")
    use_hybrid: bool = Field(..., description="Whether it asked for a Search by words and meaning")
    categories: list[str] | None = Field(..., description="The Categories its Search was filtered by")
    search_mode: str | None = Field(
        ...,
        description=(
            "How its Search matched: bm25, by words alone, or hybrid, by words and meaning, or null when no Search ran, as "
            "for the agent's refusal of an Out-of-scope question"
        ),
    )
    chunks_used: int | None = Field(
        ...,
        description=(
            "How many Chunks it was written from, as its response or first event said, or null for an Answer saved before "
            "it was recorded"
        ),
    )
    saved_at: datetime = Field(..., description="When it was saved")
    # Not in the course, which answers each question on its own (README.md).
    agentic: bool = Field(..., description="Whether the agent wrote it, through /ask-agentic")
    reasoning_steps: list[ReasoningStep] | None = Field(
        ..., description="The steps the agent took, as /ask-agentic returned them, or null when the agent did not write it"
    )

    model_config = ConfigDict(from_attributes=True)


class ConversationResponse(BaseModel):
    """A Conversation with its Answers."""

    id: UUID = Field(..., description="The id a question gives as its conversation_id to continue the Conversation")
    started_at: datetime = Field(..., description="When its first Answer was saved, with which it began")
    answers: list[SavedAnswer] = Field(..., description="Its Answers, in the order they were saved, the first its name")

    model_config = ConfigDict(from_attributes=True)
