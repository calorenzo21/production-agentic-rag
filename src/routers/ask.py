import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from src.dependencies import EmbeddingsDep, OllamaDep, OpenSearchDep
from src.exceptions import OllamaException, OllamaModelNotFound, OpenSearchException
from src.schemas.api.ask import AskRequest, AskResponse, Source
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)

# Two separate routers - one for regular ask, one for streaming
ask_router = APIRouter(tags=["ask"])
stream_router = APIRouter(tags=["stream"])


async def _prepare_chunks_and_sources(
    request: AskRequest,
    opensearch_client: OpenSearchClient,
    embeddings_service: JinaEmbeddingsClient,
) -> tuple[list[dict[str, Any]], list[Source], str]:
    """Shared function to prepare chunks and sources for RAG."""
    # Generate query embedding for hybrid search if enabled
    query_embedding = None
    search_mode = "bm25"

    if request.use_hybrid:
        try:
            query_embedding = await embeddings_service.embed_query(request.query)
            search_mode = "hybrid"
            logger.info("Generated query embedding for hybrid search")
        except Exception as e:
            logger.warning(f"Failed to generate embeddings, falling back to BM25: {e}")
            query_embedding = None
            search_mode = "bm25"

    # Retrieve top-k chunks
    logger.info(f"Retrieving top {request.top_k} chunks for query: '{request.query}'")

    # Unlike the course's, in a worker thread, so that while the Search waits for OpenSearch, the worker's other requests
    # do not wait with it (README.md). Like the course's, it returns every Chunk that matches, several of a Paper too.
    search_results = await asyncio.to_thread(
        opensearch_client.search_unified,
        query=request.query,
        query_embedding=query_embedding,
        size=request.top_k,
        from_=0,
        categories=request.categories,
        use_hybrid=request.use_hybrid and query_embedding is not None,
        min_score=0.0,
    )

    # Extract chunks with minimal data for LLM
    chunks = []
    # Each Paper once, from its first Chunk, which is its best, as the hits are ranked. The course's sources come from a
    # set, so in random order (README.md).
    sources: dict[str, Source] = {}

    for hit in search_results.get("hits", []):
        arxiv_id = hit.get("arxiv_id", "")

        # Build minimal chunk for LLM (only content + arxiv_id)
        chunk_data = {
            "arxiv_id": arxiv_id,
            "chunk_text": hit.get("chunk_text", hit.get("abstract", "")),
        }
        chunks.append(chunk_data)

        # The Paper, with the title and the PDF link its Chunk holds: the PDF of the Version held. The course's builds a
        # link from the arXiv ID, which leads to arXiv's latest Version (README.md).
        if arxiv_id:
            sources.setdefault(arxiv_id, Source(arxiv_id=arxiv_id, title=hit["title"], pdf_url=hit["pdf_url"]))

    return chunks, list(sources.values()), search_mode


@ask_router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    opensearch_client: OpenSearchDep,
    embeddings_service: EmbeddingsDep,
    ollama_client: OllamaDep,
) -> AskResponse:
    """
    RAG endpoint for question answering.

    1. Retrieves top-k chunks using hybrid search
    2. Passes chunks to LLM with prompt template
    3. Returns structured answer with sources
    """
    # Unlike the course's, it checks neither OpenSearch's health nor Ollama's before each question: a failure of either
    # tells instead. And no response holds the exception's text, which the course's 500 does (README.md).
    try:
        # Prepare chunks and sources using shared function
        chunks, sources, search_mode = await _prepare_chunks_and_sources(request, opensearch_client, embeddings_service)

        if not chunks:
            logger.warning(f"No chunks found for query: {request.query}")
            return AskResponse(
                query=request.query,
                answer="I couldn't find any relevant information in the papers to answer your question.",
                sources=[],
                chunks_used=0,
                search_mode=search_mode,
            )

        logger.info(f"Retrieved {len(chunks)} chunks, generating answer with {request.model}")

        # Generate answer using LLM
        rag_response = await ollama_client.generate_rag_answer(query=request.query, chunks=chunks, model=request.model)

        logger.debug(f"RAG response: {rag_response}")

        # Prepare response using pre-built sources
        response = AskResponse(
            query=request.query,
            answer=rag_response.get("answer", "Unable to generate answer"),
            sources=sources,  # Use sources from search results
            chunks_used=len(chunks),
            search_mode=search_mode,
        )

        logger.info(f"Successfully generated answer for query: '{request.query}'")
        return response

    except OpenSearchException as e:
        logger.error(f"Search error in ask endpoint: {e}")
        raise HTTPException(status_code=503, detail="Search service is currently unavailable") from e
    except OllamaModelNotFound as e:
        logger.warning(f"Ollama does not have the model asked for: {e}")
        raise HTTPException(status_code=422, detail=f"Ollama does not have the model {e.model!r}") from e
    except OllamaException as e:
        logger.error(f"Generation error in ask endpoint: {e}")
        raise HTTPException(status_code=503, detail="LLM service is currently unavailable") from e
    except Exception as e:
        # With its traceback, as the caller no longer gets the exception's text.
        logger.exception("Error in ask endpoint")
        raise HTTPException(status_code=500, detail="Failed to process question") from e


@stream_router.post("/stream")
async def ask_question_stream(
    request: AskRequest,
    opensearch_client: OpenSearchDep,
    embeddings_service: EmbeddingsDep,
    ollama_client: OllamaDep,
) -> StreamingResponse:
    """Streaming RAG endpoint - returns answer as it's generated."""
    # Unlike the course's, the Search and the wait for Ollama's first piece of text happen before the stream opens, so
    # that a failure of either answers with an HTTP status, where the course's answers 200 and tells of it in an event.
    # And it checks neither OpenSearch's health nor Ollama's inside the stream (README.md).
    try:
        # Get chunks and sources using shared function
        chunks, sources, search_mode = await _prepare_chunks_and_sources(request, opensearch_client, embeddings_service)

        if not chunks:
            logger.warning(f"No chunks found for query: {request.query}")
            return _event_stream(_one_event({"answer": "No relevant information found.", "sources": [], "done": True}))

        logger.info(f"Retrieved {len(chunks)} chunks, streaming answer with {request.model}")

        # The Answer's pieces of text, as the model writes them
        pieces = ollama_client.generate_rag_answer_stream(query=request.query, chunks=chunks, model=request.model)
        first_piece = await anext(pieces, None)

    except OpenSearchException as e:
        logger.error(f"Search error in stream endpoint: {e}")
        raise HTTPException(status_code=503, detail="Search service is currently unavailable") from e
    except OllamaModelNotFound as e:
        logger.warning(f"Ollama does not have the model asked for: {e}")
        raise HTTPException(status_code=422, detail=f"Ollama does not have the model {e.model!r}") from e
    except OllamaException as e:
        logger.error(f"Generation error in stream endpoint: {e}")
        raise HTTPException(status_code=503, detail="LLM service is currently unavailable") from e
    except Exception as e:
        # With its traceback, as the caller no longer gets the exception's text.
        logger.exception("Error in stream endpoint")
        raise HTTPException(status_code=500, detail="Failed to process question") from e

    async def generate_stream() -> AsyncGenerator[str, None]:
        try:
            # Send metadata first
            yield _event(
                {"sources": [source.model_dump() for source in sources], "chunks_used": len(chunks), "search_mode": search_mode}
            )

            # Stream the answer, from its first piece of text, which came before the stream opened
            full_response = ""
            if first_piece is not None:
                full_response += first_piece
                yield _event({"chunk": first_piece})
            async for piece in pieces:
                full_response += piece
                yield _event({"chunk": piece})

            yield _event({"answer": full_response, "done": True})

        # Unlike the course's, the event holds a fixed text rather than the exception's, which the log keeps (README.md).
        except Exception:
            logger.exception("Streaming error")
            yield _event({"error": "Failed to complete the answer"})
        finally:
            # However the stream ends, Ollama's is closed, which cancels the generation unless it is done.
            await pieces.aclose()

    return _event_stream(generate_stream())


def _event(data: dict[str, Any]) -> str:
    """A server-sent event that holds the data as JSON."""
    return f"data: {json.dumps(data)}\n\n"


async def _one_event(data: dict[str, Any]) -> AsyncGenerator[str, None]:
    """A stream of one server-sent event, which holds the data as JSON."""
    yield _event(data)


def _event_stream(events: AsyncGenerator[str, None]) -> StreamingResponse:
    """The response that streams the events."""
    # Declared as a stream of server-sent events, where the course's declares text/plain (README.md).
    return StreamingResponse(
        events, media_type="text/event-stream", headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )
