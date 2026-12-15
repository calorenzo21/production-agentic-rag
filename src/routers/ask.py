import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator
from contextlib import ExitStack
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from src.db.interfaces.base import BaseDatabase
from src.dependencies import CacheDep, DatabaseDep, EmbeddingsDep, LangfuseDep, OllamaDep, OpenSearchDep, SettingsDep
from src.exceptions import CacheUnavailable, ConversationNotFound, OllamaException, OllamaModelNotFound, OpenSearchException
from src.models.conversation import Answer
from src.repositories.conversation import ConversationRepository
from src.schemas.api.ask import AskRequest, AskResponse, Source
from src.services.cache.client import CacheClient, CachedResponse
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.langfuse.tracer import RAGTracer
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)

# Two separate routers - one for regular ask, one for streaming
ask_router = APIRouter(tags=["ask"])
stream_router = APIRouter(tags=["stream"])

# The Answer when no Chunk matches, the course's /ask's, which /stream gives too, where the course's says "No relevant
# information found." (README.md).
NO_CHUNK_ANSWER = "I couldn't find any relevant information in the papers to answer your question."
# What the error event of a stream that fails once open says, whatever the failure, as does its trace.
ANSWER_FAILED = "Failed to complete the answer"
# What the trace of a stream the researcher leaves before its Answer is saved says.
RESEARCHER_DISCONNECTED = "The researcher disconnected before the Answer was done"


async def _prepare_chunks_and_sources(
    request: AskRequest,
    search_query: str,
    opensearch_client: OpenSearchClient,
    embeddings_service: JinaEmbeddingsClient,
    rag_tracer: RAGTracer,
    trace: Any = None,
) -> tuple[list[dict[str, Any]], list[Source], str]:
    """
    Shared function to prepare chunks and sources for RAG, from a Search for search_query, where the course's searches for
    the question as written (README.md). The embedding and the Search are traced as the course's are, in the question's
    trace.
    """
    # Generate query embedding for hybrid search if enabled
    query_embedding = None
    search_mode = "bm25"

    if request.use_hybrid:
        try:
            with rag_tracer.trace_embedding(trace, search_query):
                query_embedding = await embeddings_service.embed_query(search_query)
            search_mode = "hybrid"
            logger.info("Generated query embedding for hybrid search")
        except Exception as e:
            logger.warning(f"Failed to generate embeddings, falling back to BM25: {e}")
            query_embedding = None
            search_mode = "bm25"

    # Retrieve top-k chunks
    logger.info(f"Retrieving top {request.top_k} chunks for query: '{search_query}'")

    # Search with tracing, and the search_mode it runs with in the trace's metadata (README.md).
    with rag_tracer.trace_search(trace, search_query, request.top_k, search_mode) as search_span:
        # Unlike the course's, in a worker thread, so that while the Search waits for OpenSearch, the worker's other
        # requests do not wait with it (README.md). Like the course's, it returns every Chunk that matches, several of a
        # Paper too.
        search_results = await asyncio.to_thread(
            opensearch_client.search_unified,
            query=search_query,
            query_embedding=query_embedding,
            size=request.top_k,
            from_=0,
            categories=request.categories,
            use_hybrid=request.use_hybrid and query_embedding is not None,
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

        # End search span with essential metadata
        rag_tracer.end_search(search_span, chunks, arxiv_ids, search_results.get("total", 0))

    return chunks, list(sources.values()), search_mode


async def _history(database: BaseDatabase, conversation_id: UUID | None, count: int) -> list[dict[str, str]]:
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


async def _search_query(
    ollama_client: OllamaClient,
    request: AskRequest,
    history: list[dict[str, str]],
    rag_tracer: RAGTracer,
    trace: Any = None,
) -> str:
    """
    The question the Search uses: for a follow-up, the standalone question that the question's model rewrites it into,
    with the history, as its words, such as its pronouns, match nothing useful in the Index, or the question as written
    when the rewrite comes back empty. A Conversation's first question is searched as written. Not in the course, which
    answers each question on its own (README.md). The rewrite is a generation of the question's trace.

    Raises:
        OllamaModelNotFound: Ollama does not have the question's model
        OllamaException: Ollama does not answer, or fails
    """
    if not history:
        return request.query
    messages = ollama_client.prompt_builder.create_standalone_question_messages(request.query, history)
    with rag_tracer.trace_rewrite(trace, request.model, messages) as generation:
        rewrite = await ollama_client.rewrite_as_standalone_question(messages, request.model)
        rag_tracer.end_generation(generation, rewrite)
    return rewrite.text or request.query


async def _save_answer(
    database: BaseDatabase,
    request: AskRequest,
    conversation_id: UUID,
    *,
    text: str,
    sources: list[Source],
    search_mode: str,
    search_query: str,
) -> None:
    """
    Save the Answer to the question, with what it was written with, in the Conversation the question continues, or, when
    it gave none, in a new one of that id, which is saved with it.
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
    )
    starts_conversation = request.conversation_id is None

    def save() -> None:
        with database.get_session() as session:
            ConversationRepository(session).save_answer(answer, conversation_id, starts_conversation=starts_conversation)

    # In a worker thread, as the Search is, so that while it waits for PostgreSQL, the worker's other requests do not wait
    # with it (README.md).
    await asyncio.to_thread(save)


async def _read_cache(cache_client: CacheClient, request: AskRequest) -> tuple[CachedResponse | None, bool]:
    """
    The cached response to the question, or None on a miss, and whether its Answer may be written to the cache. Unlike
    the course's, only a Conversation's first question reads the cache, and writes it, as a follow-up's Answer depends on
    its Conversation. A read that fails is a miss, whose Answer is not written to the cache either, so that a question
    waits on Redis about a second at most, where the course's waits on it to read, then to write (README.md).
    """
    if request.conversation_id is not None:
        return None, False
    try:
        return await cache_client.find_cached_response(request), True
    except CacheUnavailable:
        return None, False


async def _answer_from_cache(
    database: BaseDatabase, request: AskRequest, conversation_id: UUID, cached_response: CachedResponse
) -> AskResponse:
    """
    The response to a Conversation's first question from the cache, without an embedding, a Search or a generation. Its
    Answer starts a new Conversation, of that id, saved as a written Answer is, with the question as written as its
    standalone question, the settings asked for and the cached search_mode, so that nothing tells it from a written
    Answer. The course's returns the cached response, which here holds no conversation_id (README.md).
    """
    await _save_answer(
        database,
        request,
        conversation_id,
        text=cached_response.answer,
        sources=cached_response.sources,
        search_mode=cached_response.search_mode,
        search_query=request.query,
    )
    return AskResponse(
        query=request.query,
        answer=cached_response.answer,
        sources=cached_response.sources,
        chunks_used=cached_response.chunks_used,
        search_mode=cached_response.search_mode,
        search_query=request.query,
        conversation_id=conversation_id,
    )


async def _write_cache(cache_client: CacheClient, request: AskRequest, response: AskResponse, *, may_cache: bool) -> None:
    """
    Store the response in the exact match cache, once its Answer is saved, when the question may write it, as _read_cache
    tells. Unless no Chunk matched, which the course's does not cache either, so that asking again finds the Papers
    indexed since, or its Search fell back to words alone when words and meaning were asked for, so that asking again
    tries words and meaning, which the course's caches, labelled hybrid (README.md).
    """
    fell_back_to_words_alone = request.use_hybrid and response.search_mode == "bm25"
    if may_cache and response.chunks_used > 0 and not fell_back_to_words_alone:
        await cache_client.store_response(request, response)


@ask_router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    opensearch_client: OpenSearchDep,
    embeddings_service: EmbeddingsDep,
    ollama_client: OllamaDep,
    database: DatabaseDep,
    settings: SettingsDep,
    cache_client: CacheDep,
    langfuse_tracer: LangfuseDep,
) -> AskResponse:
    """
    RAG endpoint for question answering.

    1. Retrieves top-k chunks using hybrid search
    2. Passes chunks to LLM with prompt template
    3. Returns structured answer with sources
    """
    rag_tracer = RAGTracer(langfuse_tracer)
    start_time = time.time()
    # The Conversation the question continues, or a new one, which exists once its first Answer is saved. Chosen before
    # the question's trace starts, as its session (README.md).
    conversation_id = request.conversation_id or uuid4()

    with rag_tracer.trace_request(request, conversation_id) as trace:
        # Unlike the course's, it checks neither OpenSearch's health nor Ollama's before each question: a failure of either
        # tells instead. And no response holds the exception's text, which the course's 500 does (README.md).
        try:
            # Check exact cache first, for a Conversation's first question alone (README.md).
            cached_response, may_cache = await _read_cache(cache_client, request)
            if cached_response is not None:
                logger.info("Returning cached response for exact query match")
                with rag_tracer.trace_save(trace, conversation_id):
                    response = await _answer_from_cache(database, request, conversation_id, cached_response)
                # Marked as a hit, with its Answer, where the course's leaves the trace without an output (README.md).
                rag_tracer.end_request(trace, response, time.time() - start_time, cache_hit=True)
                return response

            # Unlike the course's, which answers each question on its own, the question belongs to a Conversation, whose
            # earlier questions and Answers the Answer is written with, read before the Search, so that a Conversation that
            # does not exist costs none (README.md).
            with rag_tracer.trace_history(trace, request.conversation_id) as history_span:
                history = await _history(database, request.conversation_id, settings.ollama_history_answers)
                rag_tracer.end_history(history_span, history)
            # A follow-up is searched by the standalone question its model rewrites it into, with that history (README.md).
            search_query = await _search_query(ollama_client, request, history, rag_tracer, trace)

            # Prepare chunks and sources using shared function
            chunks, sources, search_mode = await _prepare_chunks_and_sources(
                request, search_query, opensearch_client, embeddings_service, rag_tracer, trace
            )

            if chunks:
                logger.info(f"Retrieved {len(chunks)} chunks, generating answer with {request.model}")

                # Build prompt: the chat's messages the model is sent, which the course's builds a second time only to
                # trace it (README.md).
                with rag_tracer.trace_prompt_construction(trace, chunks) as prompt_span:
                    messages = ollama_client.prompt_builder.create_rag_messages(request.query, chunks, history)
                    rag_tracer.end_prompt(prompt_span, messages)

                # Generate answer using LLM, as free text, where the course's keeps the answer of its structured output
                # (README.md)
                with rag_tracer.trace_generation(trace, request.model, messages) as generation:
                    reply = await ollama_client.generate_rag_answer(messages, model=request.model)
                    rag_tracer.end_generation(generation, reply)
                text = reply.text
            else:
                logger.warning(f"No chunks found for query: {search_query}")
                text = NO_CHUNK_ANSWER

            # Once complete, the no-Chunk Answer too, as it is what the researcher sees. A failure before leaves the
            # Conversation as it was, and a failed first question leaves none (README.md).
            with rag_tracer.trace_save(trace, conversation_id):
                await _save_answer(
                    database,
                    request,
                    conversation_id,
                    text=text,
                    sources=sources,
                    search_mode=search_mode,
                    search_query=search_query,
                )

            # Prepare response using pre-built sources
            response = AskResponse(
                query=request.query,
                answer=text,
                sources=sources,  # Use sources from search results
                chunks_used=len(chunks),
                search_mode=search_mode,
                search_query=search_query,
                conversation_id=conversation_id,
            )

            # Store response in exact match cache, once saved (README.md).
            await _write_cache(cache_client, request, response, may_cache=may_cache)

            rag_tracer.end_request(trace, response, time.time() - start_time, cache_hit=False)
            logger.info(f"Successfully generated answer for query: '{request.query}'")
            return response

        except ConversationNotFound as e:
            raise HTTPException(status_code=404, detail="Conversation not found") from e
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
    database: DatabaseDep,
    settings: SettingsDep,
    cache_client: CacheDep,
    langfuse_tracer: LangfuseDep,
) -> StreamingResponse:
    """Streaming RAG endpoint - returns answer as it's generated."""
    rag_tracer = RAGTracer(langfuse_tracer)
    start_time = time.time()
    # The Conversation the question continues, or a new one, whose id the first event carries, though it exists only once
    # its first Answer is saved. Chosen before the question's trace starts, as its session, as /ask's is (README.md).
    conversation_id = request.conversation_id or uuid4()

    # Unlike the course's, the Search and the wait for Ollama's first piece of text happen before the stream opens, as
    # does a follow-up's rewrite, so that a failure of any answers with an HTTP status, where the course's answers 200 and
    # tells of it in an event.
    # And it checks neither OpenSearch's health nor Ollama's inside the stream (README.md).
    # The trace's context ends it as an error when a failure leaves it, which before the stream opens is an HTTP status's.
    # Langfuse gives a trace no end of its own, so the stream, which runs once the context is left, ends it itself, where
    # the course's runs within it (README.md).
    with rag_tracer.trace_request(request, conversation_id) as trace:
        try:
            # Check exact cache first, as /ask does, for a Conversation's first question alone, and before the stream
            # opens, so that a hit's Answer is saved before its first event, and a failure to save it answers with an
            # HTTP status (README.md).
            cached_response, may_cache = await _read_cache(cache_client, request)
            if cached_response is not None:
                logger.info("Returning cached response for exact streaming query match")
                # In a new Conversation, as only a Conversation's first question reads the cache.
                with rag_tracer.trace_save(trace, conversation_id):
                    response = await _answer_from_cache(database, request, conversation_id, cached_response)
                # Marked as a hit, with its Answer, once saved, as /ask's, where the course's leaves the trace without an
                # output (README.md).
                rag_tracer.end_request(trace, response, time.time() - start_time, cache_hit=True)
                return _event_stream(_events_of(response))

            # As /ask's, the question belongs to a Conversation, whose earlier questions and Answers the Answer is written
            # with, read before the Search, so that a Conversation that does not exist costs none (README.md).
            with rag_tracer.trace_history(trace, request.conversation_id) as history_span:
                history = await _history(database, request.conversation_id, settings.ollama_history_answers)
                rag_tracer.end_history(history_span, history)
            # As /ask's, a follow-up is searched by the standalone question its model rewrites it into (README.md).
            search_query = await _search_query(ollama_client, request, history, rag_tracer, trace)

            # Get chunks and sources using shared function
            chunks, sources, search_mode = await _prepare_chunks_and_sources(
                request, search_query, opensearch_client, embeddings_service, rag_tracer, trace
            )

            if not chunks:
                logger.warning(f"No chunks found for query: {search_query}")
                text = NO_CHUNK_ANSWER
                # Saved too, as it is what the researcher sees, before its one event, which is the final one (README.md).
                with rag_tracer.trace_save(trace, conversation_id):
                    await _save_answer(
                        database,
                        request,
                        conversation_id,
                        text=text,
                        sources=sources,
                        search_mode=search_mode,
                        search_query=search_query,
                    )
                # With that Answer as its output, as /ask's, where the course's leaves it without one (README.md).
                response = AskResponse(
                    query=request.query,
                    answer=text,
                    sources=sources,
                    chunks_used=0,
                    search_mode=search_mode,
                    search_query=search_query,
                    conversation_id=conversation_id,
                )
                rag_tracer.end_request(trace, response, time.time() - start_time, cache_hit=False)
                return _event_stream(
                    _one_event(
                        {
                            "answer": text,
                            "sources": [],
                            "done": True,
                            # Not in the course, which answers each question on its own (README.md).
                            "search_query": search_query,
                            "conversation_id": str(conversation_id),
                        }
                    )
                )

            logger.info(f"Retrieved {len(chunks)} chunks, streaming answer with {request.model}")

            # Build prompt: the chat's messages the model is sent, as /ask builds them, where the course's builds them a
            # second time only to trace them (README.md).
            with rag_tracer.trace_prompt_construction(trace, chunks) as prompt_span:
                messages = ollama_client.prompt_builder.create_rag_messages(request.query, chunks, history)
                rag_tracer.end_prompt(prompt_span, messages)

            # The Answer's generation, from the request for its first piece of text, before the stream opens, to its
            # last, so that the stream ends it, unless that first piece fails, which ends it here (README.md).
            with ExitStack() as generating:
                generation = generating.enter_context(rag_tracer.trace_generation(trace, request.model, messages))
                # The Answer's pieces of text, as the model writes them, then the Answer whole, with its tokens.
                reply_stream = ollama_client.generate_rag_answer_stream(messages, model=request.model)
                first_piece = await anext(reply_stream, None)
                generation_ends = generating.pop_all()

        except ConversationNotFound as e:
            raise HTTPException(status_code=404, detail="Conversation not found") from e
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
            # The Answer's generation ends with its last piece of text, or with the stream, should it end before
            # (README.md).
            with generation_ends:
                # Send metadata first
                yield _first_event(
                    sources=sources,
                    chunks_used=len(chunks),
                    search_mode=search_mode,
                    search_query=search_query,
                    conversation_id=conversation_id,
                )

                # Stream the answer, from its first piece of text, which came before the stream opened
                if first_piece is not None:
                    yield _event({"chunk": first_piece})
                async for piece in reply_stream:
                    yield _event({"chunk": piece})
                # With the streamed text, and the tokens the model read and wrote, which Ollama's last piece carries,
                # where the course's records neither (README.md).
                reply = reply_stream.reply
                rag_tracer.end_generation(generation, reply)

            # Once complete, and before the final event, so that an Answer the researcher sees as done is in its
            # Conversation. A failure before, or the researcher disconnecting before the Answer is complete, saves
            # nothing. A disconnection once the save has begun does not stop it, as it runs in a worker thread (README.md).
            with rag_tracer.trace_save(trace, conversation_id):
                await _save_answer(
                    database,
                    request,
                    conversation_id,
                    text=reply.text,
                    sources=sources,
                    search_mode=search_mode,
                    search_query=search_query,
                )
            response = AskResponse(
                query=request.query,
                answer=reply.text,
                sources=sources,
                chunks_used=len(chunks),
                search_mode=search_mode,
                search_query=search_query,
                conversation_id=conversation_id,
            )

            # Once the Answer is saved, as /ask's, so that nothing after, the researcher disconnecting included, changes
            # how it ends. The course's ends it with whatever was streamed, a stream Ollama broke off included (README.md).
            rag_tracer.end_request(trace, response, time.time() - start_time, cache_hit=False)

        # Unlike the course's, the event holds a fixed text rather than the exception's, which the log keeps, and the trace
        # ends with it at the error level, where the course's leaves it without an output (README.md).
        except Exception:
            logger.exception("Streaming error")
            rag_tracer.end_request_with_error(trace, ANSWER_FAILED)
            yield _event({"error": ANSWER_FAILED})
            return
        # The researcher disconnecting before the Answer is saved, which cancels the stream where it waits, or closes it
        # where it sends, ends the trace at the error level too, where the course's leaves it as it was (README.md).
        except (asyncio.CancelledError, GeneratorExit):
            rag_tracer.end_request_with_error(trace, RESEARCHER_DISCONNECTED)
            raise
        finally:
            # However the stream ends, Ollama's is closed, which cancels the generation unless it is done.
            await reply_stream.aclose()

        # Store response in exact match cache, once saved, as /ask does, unless /ask's would not be, and before the final
        # event, so that the same question asked once it has arrived is a hit. A write that fails is skipped, so it never
        # fails the stream. The course's caches whatever it streamed once its stream ends, though it ended before Ollama
        # said it was done (README.md).
        await _write_cache(cache_client, request, response, may_cache=may_cache)
        yield _event({"answer": reply.text, "done": True})

    return _event_stream(generate_stream())


def _event(data: dict[str, Any]) -> str:
    """A server-sent event that holds the data as JSON."""
    return f"data: {json.dumps(data)}\n\n"


def _first_event(*, sources: list[Source], chunks_used: int, search_mode: str, search_query: str, conversation_id: UUID) -> str:
    """The first event of a streamed Answer, written or from the cache, which comes before its text."""
    return _event(
        {
            "sources": [source.model_dump() for source in sources],
            "chunks_used": chunks_used,
            "search_mode": search_mode,
            # Not in the course, which answers each question on its own (README.md).
            "search_query": search_query,
            "conversation_id": str(conversation_id),
        }
    )


async def _events_of(response: AskResponse) -> AsyncGenerator[str, None]:
    """
    The events of a written Answer, for an Answer from the cache, which its new Conversation already holds: the first,
    then the whole Answer as one piece of text, then the final event. The course's sends the Answer split on whitespace, a
    word to each event, followed by a space, so that its newlines, and with them its paragraphs and lists, are lost
    (README.md).
    """
    yield _first_event(
        sources=response.sources,
        chunks_used=response.chunks_used,
        search_mode=response.search_mode,
        search_query=response.search_query,
        conversation_id=response.conversation_id,
    )
    yield _event({"chunk": response.answer})
    yield _event({"answer": response.answer, "done": True})


async def _one_event(data: dict[str, Any]) -> AsyncGenerator[str, None]:
    """A stream of one server-sent event, which holds the data as JSON."""
    yield _event(data)


def _event_stream(events: AsyncGenerator[str, None]) -> StreamingResponse:
    """The response that streams the events."""
    # Declared as a stream of server-sent events, where the course's declares text/plain (README.md).
    return StreamingResponse(
        events, media_type="text/event-stream", headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )
