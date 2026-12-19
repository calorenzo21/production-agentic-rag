"""
The steps of answering a question that /ask, /stream and the agent share: the Search, with its fallback to words alone,
the reading of a Conversation's history and the saving of an Answer in its Conversation. None of them is traced: their
callers trace them, as they choose.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from src.db.interfaces.base import BaseDatabase
from src.models.conversation import Answer
from src.repositories.conversation import ConversationRepository
from src.schemas.api.ask import AskRequest, ReasoningStep, Source
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChunksFound:
    """
    The Chunks a Search found, each with its text and its Paper's arXiv ID alone, as the model reads them, the Papers they
    are from as Sources, the arXiv ID of each Chunk's Paper, in the Chunks' order, and how many Chunks matched.
    """

    chunks: list[dict[str, Any]]
    sources: list[Source]
    arxiv_ids: list[str]
    total: int


async def embed_for_search(
    embed: Callable[[str], Awaitable[list[float]]], search_query: str, use_hybrid: bool
) -> tuple[list[float] | None, str]:
    """
    The embedding of search_query, which embed asks Jina for, when the Search is by words and meaning, with the
    search_mode the Search runs with: hybrid, or bm25, without an embedding, when the Search is by words alone, as asked,
    or as Jina failed.
    """
    # Generate query embedding for hybrid search if enabled
    query_embedding = None
    search_mode = "bm25"

    if use_hybrid:
        try:
            query_embedding = await embed(search_query)
            search_mode = "hybrid"
            logger.info("Generated query embedding for hybrid search")
        except Exception as e:
            logger.warning(f"Failed to generate embeddings, falling back to BM25: {e}")
            query_embedding = None
            search_mode = "bm25"

    return query_embedding, search_mode


async def find_chunks(
    opensearch_client: OpenSearchClient,
    search_query: str,
    query_embedding: list[float] | None,
    *,
    top_k: int,
    categories: list[str] | None,
) -> ChunksFound:
    """
    The top_k Chunks that best match search_query, in the Categories: by words and meaning when it comes with its
    embedding, or else by words alone.
    """
    # Unlike the course's, in a worker thread, so that while the Search waits for OpenSearch, the worker's other
    # requests do not wait with it (README.md). Like the course's, it returns every Chunk that matches, several of a
    # Paper too.
    search_results = await asyncio.to_thread(
        opensearch_client.search_unified,
        query=search_query,
        query_embedding=query_embedding,
        size=top_k,
        from_=0,
        categories=categories,
        use_hybrid=query_embedding is not None,
        min_score=0.0,
    )

    # Extract chunks with minimal data for LLM
    chunks = []
    arxiv_ids = []
    # Each Paper once, from its first Chunk, which is its best, as the hits are ranked. The course's sources come from
    # a set, so in random order (README.md).
    sources: dict[str, Source] = {}

    for hit in search_results.get("hits", []):
        arxiv_id = hit.get("arxiv_id", "")

        # Build minimal chunk for LLM (only content + arxiv_id)
        chunk_data = {
            "arxiv_id": arxiv_id,
            "chunk_text": hit.get("chunk_text", hit.get("abstract", "")),
        }
        chunks.append(chunk_data)

        # The Paper, with the title and the PDF link its Chunk holds: the PDF of the Version held. The course's builds
        # a link from the arXiv ID, which leads to arXiv's latest Version (README.md).
        if arxiv_id:
            arxiv_ids.append(arxiv_id)
            sources.setdefault(arxiv_id, Source(arxiv_id=arxiv_id, title=hit["title"], pdf_url=hit["pdf_url"]))

    return ChunksFound(chunks=chunks, sources=list(sources.values()), arxiv_ids=arxiv_ids, total=search_results.get("total", 0))


async def read_history(database: BaseDatabase, conversation_id: UUID | None, count: int) -> list[dict[str, str]]:
    """
    The Conversation's latest Answers, at most count, each as its question, as written, then its text, as user and
    assistant messages, in the order they were saved. No messages for a question that starts a Conversation.

    Raises:
        ConversationNotFound: PostgreSQL holds no Conversation of that id
    """
    if conversation_id is None:
        return []

    def read() -> list[dict[str, str]]:
        with database.get_session() as session:
            latest = ConversationRepository(session).latest_answers(conversation_id, count)
            return [
                message
                for answer in latest
                for message in ({"role": "user", "content": answer.question}, {"role": "assistant", "content": answer.text})
            ]

    # In a worker thread, as the Search is, so that while it waits for PostgreSQL, the worker's other requests do not wait
    # with it (README.md).
    return await asyncio.to_thread(read)


async def save_answer(
    database: BaseDatabase,
    request: AskRequest,
    conversation_id: UUID,
    *,
    text: str,
    sources: list[Source],
    chunks_used: int,
    search_mode: str | None,
    search_query: str,
    reasoning_steps: Sequence[ReasoningStep] | None = None,
) -> None:
    """
    Save the Answer to the question, with what it was written with, how many Chunks included, in the Conversation the
    question continues, or, when it gave none, in a new one of that id, which is saved with it. An Answer the agent wrote
    comes with its steps, as /ask-agentic returns them, and no other does.
    """
    answer = Answer(
        question=request.query,
        search_query=search_query,
        text=text,
        sources=[source.model_dump() for source in sources],
        model=request.model,
        top_k=request.top_k,
        use_hybrid=request.use_hybrid,
        categories=request.categories,
        search_mode=search_mode,
        chunks_used=chunks_used,
        agentic=reasoning_steps is not None,
        reasoning_steps=None if reasoning_steps is None else [step.model_dump() for step in reasoning_steps],
    )
    starts_conversation = request.conversation_id is None

    def save() -> None:
        with database.get_session() as session:
            ConversationRepository(session).save_answer(answer, conversation_id, starts_conversation=starts_conversation)

    # In a worker thread, as the Search is, so that while it waits for PostgreSQL, the worker's other requests do not wait
    # with it (README.md).
    await asyncio.to_thread(save)
