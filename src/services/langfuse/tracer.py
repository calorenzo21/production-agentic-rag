"""Simple, efficient Langfuse tracing utility for RAG pipeline."""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from src.schemas.api.ask import AskRequest, AskResponse
from src.services.langfuse.client import LangfuseTracer
from src.services.ollama.client import ChatReply

logger = logging.getLogger(__name__)


def _settings(request: AskRequest) -> dict[str, Any]:
    """The settings a question asks for its Answer with, which the cache's key holds with the question."""
    return {
        "model": request.model,
        "top_k": request.top_k,
        "use_hybrid": request.use_hybrid,
        "categories": request.categories,
    }


# Not in the course, whose trace keeps the metadata it began with (README.md).
@dataclass
class RequestTrace:
    """
    A request's trace in Langfuse, with the metadata sent to it so far. Each update sends the metadata whole, so that the
    trace holds it all whether Langfuse merges the metadata an update sends with the trace's or replaces it.
    """

    trace: Any
    metadata: dict[str, Any]

    @property
    def trace_id(self) -> str:
        """The trace's id, by which the Langfuse client creates spans, generations and events within it."""
        return str(self.trace.trace_id)

    def update(self, *, output: Any = None, **metadata: Any) -> None:
        """
        Update the trace with its output, when given, and its metadata with these fields added. A failure is logged,
        where the course's fails silently.
        """
        self.metadata = {**self.metadata, **metadata}
        try:
            self.trace.update(output=output, metadata=self.metadata)
        except Exception as e:
            logger.error(f"Error updating Langfuse trace: {e}")


class RAGTracer:
    """Clean, purpose-built tracer for RAG operations."""

    def __init__(self, tracer: LangfuseTracer) -> None:
        self.tracer = tracer

    # Unlike the course's, whose every trace belongs to one hard-coded user and its session, the trace's session is the
    # question's Conversation, so that Langfuse groups a Conversation's questions, and it has no user. Its metadata
    # begins with the settings asked for. A question that fails ends its trace as an error, which the course's leaves
    # without an output. And it flushes nothing, where the course's flushes, blocking, at the end of every request: the
    # SDK sends from its own thread (README.md).
    @contextmanager
    def trace_request(self, request: AskRequest, conversation_id: UUID) -> Iterator[RequestTrace | None]:
        """Main request trace context manager."""
        settings = _settings(request)
        with self.tracer.trace_rag_request(query=request.query, session_id=str(conversation_id), metadata=settings) as sdk_trace:
            trace = RequestTrace(sdk_trace, settings) if sdk_trace else None
            try:
                yield trace
            except Exception as e:
                self.end_request_with_error(trace, str(e))
                raise

    # Not in the course, which answers each question on its own (README.md).
    @contextmanager
    def trace_history(self, trace: Any, conversation_id: UUID | None) -> Iterator[Any]:
        """
        Reading of the Conversation's history with timing. A question that starts its Conversation reads none, so it has
        no span.
        """
        span = None
        if conversation_id is not None:
            span = self.tracer.create_span(
                trace=trace, name="conversation_history", input_data={"conversation_id": str(conversation_id)}
            )
        try:
            yield span
        finally:
            if span:
                span.end()

    def end_history(self, span: Any, history: list[dict[str, str]]) -> None:
        """End history span with how many earlier Answers it holds, each a question then its Answer."""
        if not span:
            return

        self.tracer.update_span(span=span, output={"answers": len(history) // 2})

    # Not in the course, which answers each question on its own (README.md).
    @contextmanager
    def trace_rewrite(self, trace: Any, model: str, messages: list[dict[str, str]]) -> Iterator[Any]:
        """Rewrite of a follow-up into a standalone question, as a generation, with timing."""
        generation = self.tracer.create_generation(trace=trace, name="query_rewrite", model=model, input_data=messages)
        try:
            yield generation
        finally:
            if generation:
                generation.end()

    # Unlike the course's, which records every embedding as a success, a failed one is recorded as failed, with its
    # error, at the warning level, as the question goes on with a Search by words alone (README.md).
    @contextmanager
    def trace_embedding(self, trace: Any, query: str) -> Iterator[Any]:
        """Query embedding operation with timing."""
        start_time = time.time()
        span = self.tracer.create_span(
            trace=trace, name="query_embedding", input_data={"query": query, "query_length": len(query)}
        )
        output: dict[str, Any] = {"success": True}
        try:
            yield span
        except Exception as e:
            output = {"success": False, "error": str(e)}
            self.tracer.update_span(span=span, level="WARNING", status_message=str(e))
            raise
        finally:
            duration = time.time() - start_time
            if span:
                self.tracer.update_span(span=span, output={"embedding_duration_ms": round(duration * 1000, 2), **output})
                span.end()

    # Unlike the course's, it adds the search_mode the Search runs with to the trace's metadata before it runs, so that a
    # question whose Search fails, or that fails after it, keeps it (README.md).
    @contextmanager
    def trace_search(self, trace: RequestTrace | None, query: str, top_k: int, search_mode: str) -> Iterator[Any]:
        """Search operation with timing."""
        if trace:
            trace.update(search_mode=search_mode)
        span = self.tracer.create_span(trace=trace, name="search_retrieval", input_data={"query": query, "top_k": top_k})
        try:
            yield span
        finally:
            if span:
                span.end()

    def end_search(self, span: Any, chunks: list[dict[str, Any]], arxiv_ids: list[str], total_hits: int) -> None:
        """End search span with essential results."""
        if not span:
            return

        # Each once, in the order of their Papers' best Chunks, as the Sources are, where the course's come from a set, so
        # in random order (README.md).
        papers = list(dict.fromkeys(arxiv_ids))
        self.tracer.update_span(
            span=span,
            output={
                "chunks_returned": len(chunks),
                "unique_papers": len(papers),
                "total_hits": total_hits,
                "arxiv_ids": papers,
            },
        )

    # Unlike the course's, whose span times a second build of the prompt, made only to trace it, it wraps the building of
    # the chat's messages that the generation sends (README.md).
    @contextmanager
    def trace_prompt_construction(self, trace: Any, chunks: list[dict[str, Any]]) -> Iterator[Any]:
        """Prompt building with timing."""
        span = self.tracer.create_span(trace=trace, name="prompt_construction", input_data={"chunk_count": len(chunks)})
        try:
            yield span
        finally:
            if span:
                span.end()

    def end_prompt(self, span: Any, messages: list[dict[str, str]]) -> None:
        """End prompt span with final prompt: the chat's messages, as one text."""
        if not span:
            return

        prompt = "\n\n".join(message["content"] for message in messages)
        self.tracer.update_span(
            span=span,
            output={
                "prompt_length": len(prompt),
                # Don't duplicate the full prompt here since it's in llm_generation input
                "prompt_preview": prompt[:200] + "..." if len(prompt) > 200 else prompt,
            },
        )

    # Unlike the course's, a generation rather than a span, with the chat's messages as its input (README.md).
    @contextmanager
    def trace_generation(self, trace: Any, model: str, messages: list[dict[str, str]]) -> Iterator[Any]:
        """LLM generation with timing."""
        generation = self.tracer.create_generation(trace=trace, name="llm_generation", model=model, input_data=messages)
        try:
            yield generation
        finally:
            if generation:
                generation.end()

    # Unlike the course's, with the tokens the model read and wrote, which the course never records, though its README
    # offers dashboards of costs and LLM usage (README.md).
    def end_generation(self, generation: Any, reply: ChatReply) -> None:
        """End generation with the text the model wrote, and the tokens it read and wrote as its usage."""
        if not generation:
            return

        self.tracer.update_span(
            span=generation,
            output=reply.text,
            usage={"input": reply.prompt_eval_count, "output": reply.eval_count, "unit": "TOKENS"},
        )

    # Not in the course, which saves no Answer (README.md).
    @contextmanager
    def trace_save(self, trace: Any, conversation_id: UUID) -> Iterator[Any]:
        """Saving of the Answer in its Conversation with timing."""
        span = self.tracer.create_span(trace=trace, name="answer_save", input_data={"conversation_id": str(conversation_id)})
        try:
            yield span
        finally:
            if span:
                span.end()

    # Unlike the course's, it adds to the metadata the Answer's search_mode, a hit's included, and whether the Answer came
    # from the cache, so that a hit can be told apart (README.md).
    def end_request(self, trace: RequestTrace | None, response: AskResponse, total_duration: float, *, cache_hit: bool) -> None:
        """End main request trace."""
        if not trace:
            return

        trace.update(
            output={
                "answer": response.answer,
                "total_duration_seconds": round(total_duration, 3),
                "response_length": len(response.answer),
            },
            search_mode=response.search_mode,
            cache_hit=cache_hit,
        )

    # Not in the course, whose failed questions leave their traces without an output (README.md).
    def end_request_with_error(self, trace: RequestTrace | None, message: str) -> None:
        """
        End main request trace as failed: with the message as its output, and an event at the error level that holds it,
        as Langfuse gives a trace no level of its own, only its observations.
        """
        if not trace:
            return

        trace.update(output={"error": message})
        self.tracer.create_event(trace=trace, name="request_error", level="ERROR", status_message=message)
