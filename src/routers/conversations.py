import asyncio
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from src.dependencies import DatabaseDep
from src.exceptions import ConversationNotFound
from src.repositories.conversation import ConversationRepository
from src.schemas.api.conversations import ConversationListItem, ConversationListResponse, ConversationResponse

# Not in the course, which answers each question on its own (README.md).
router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("", response_model=ConversationListResponse)
async def list_conversations(
    database: DatabaseDep,
    # As the Paper list pages.
    limit: int = Query(default=10, ge=1, le=100, description="Number of Conversations to return (1-100)"),
    offset: int = Query(default=0, ge=0, description="Number of Conversations to skip"),
) -> ConversationListResponse:
    """
    A page of the Conversations PostgreSQL holds, the one whose last Answer is newest first, each named by its first
    question, and how many it holds.
    """

    def read() -> ConversationListResponse:
        with database.get_session() as session:
            repository = ConversationRepository(session)
            conversations = repository.get_all(limit=limit, offset=offset)
            return ConversationListResponse(
                conversations=[ConversationListItem.model_validate(row) for row in conversations], total=repository.get_count()
            )

    # In a worker thread, as /ask reaches PostgreSQL, so that while it waits for PostgreSQL, the worker's other requests do
    # not wait with it (README.md).
    return await asyncio.to_thread(read)


@router.get("/{conversation_id}", response_model=ConversationResponse)
async def open_conversation(conversation_id: UUID, database: DatabaseDep) -> ConversationResponse:
    """
    The Conversation with its Answers, in order, each with its question, its standalone question, its text, its Sources as
    they were shown and its settings.
    """

    def read() -> ConversationResponse:
        with database.get_session() as session:
            # While the session is open, as the Answers load from it.
            return ConversationResponse.model_validate(ConversationRepository(session).get(conversation_id))

    # In a worker thread, as the list reaches PostgreSQL.
    try:
        return await asyncio.to_thread(read)
    except ConversationNotFound as e:
        # As /ask answers a question in a Conversation that does not exist.
        raise HTTPException(status_code=404, detail="Conversation not found") from e


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: UUID, database: DatabaseDep) -> None:
    """Delete the Conversation and its Answers, so that it can no longer be opened, deleted or continued."""

    def delete() -> None:
        with database.get_session() as session:
            ConversationRepository(session).delete(conversation_id)

    # In a worker thread, as the list reaches PostgreSQL.
    try:
        await asyncio.to_thread(delete)
    except ConversationNotFound as e:
        raise HTTPException(status_code=404, detail="Conversation not found") from e
