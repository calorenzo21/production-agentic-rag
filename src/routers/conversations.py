import asyncio
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from src.dependencies import CacheDep, DatabaseDep
from src.exceptions import ConversationNotFound
from src.repositories.conversation import ConversationRepository
from src.schemas.api.ask import AskRequest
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
async def delete_conversation(conversation_id: UUID, database: DatabaseDep, cache_client: CacheDep) -> None:
    """
    Delete the Conversation and its Answers, so that it can no longer be opened, deleted or continued, and its first
    Answer from the cache, so that its first question asked again with the same settings gets an Answer written anew.
    The agent's first Answer was never cached, so deleting it leaves the cache as it was, an Answer /ask cached for the
    same question and settings included.
    """

    def delete() -> AskRequest | None:
        with database.get_session() as session:
            repository = ConversationRepository(session)
            first_answer = repository.get(conversation_id).answers[0]
            # The question that started the Conversation, with the settings it was asked with, which key its Answer in
            # the cache, whether it was written or came from there.
            first_question = AskRequest(
                query=first_answer.question,
                model=first_answer.model,
                top_k=first_answer.top_k,
                use_hybrid=first_answer.use_hybrid,
                categories=first_answer.categories,
                conversation_id=None,
            )
            repository.delete(conversation_id)
            return None if first_answer.agentic else first_question

    # In a worker thread, as the list reaches PostgreSQL.
    try:
        first_question = await asyncio.to_thread(delete)
    except ConversationNotFound as e:
        raise HTTPException(status_code=404, detail="Conversation not found") from e

    # Once the Conversation is deleted, so that one that does not exist removes nothing. A removal that fails is skipped,
    # and the deletion still succeeds (ADR 0006, README.md).
    if first_question is not None:
        await cache_client.remove_response(first_question)
