"""Simple, efficient Langfuse tracing utility for RAG pipeline."""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal
from uuid import UUID

from langfuse import LangfuseGeneration, LangfuseSpan
from pydantic import BaseModel
from src.schemas.api.ask import AgenticAskResponse, AskRequest, AskResponse
from src.services.langfuse.client import LangfuseTracer, RequestTrace
from src.services.ollama.client import ChatReply, StructuredReply

logger = logging.getLogger(__name__)

# The endpoint that answers a question, by its path without /api/v1, which tags the question's trace.
Endpoint = Literal["ask", "stream", "ask-agentic", "stream-agentic"]
# The name of the trace of a question each endpoint answers: the course's for /ask and /stream, and the course's agent's.
_TRACE_NAMES: dict[Endpoint, str] = {
    "ask": "rag_request",
    "stream": "rag_request",
    "ask-agentic": "agentic_rag_request",
    "stream-agentic": "agentic_rag_request",
}


def _settings(request: AskRequest) -> dict[str, Any]:
    """
    The settings a question asks for its Answer with, which the cache's key holds with the question, but those it leaves
    as None, such as the Categories for every Category, which the SDK would drop from the trace's metadata with a warning.
    """
    settings = {
        "model": request.model,
        "top_k": request.top_k,
        "use_hybrid": request.use_hybrid,
        "categories": request.categories,
    }
    return {name: value for name, value in settings.items() if value is not None}


def _usage(prompt_eval_count: int | None, eval_count: int | None) -> dict[str, int] | None:
    """A generation's usage: the tokens the model read and wrote, those Ollama reported, or None when it reported neither."""
    counts = {"input": prompt_eval_count, "output": eval_count}
    return {kind: count for kind, count in counts.items() if count is not None} or None


class RAGTracer:
    """Clean, purpose-built tracer for RAG operations."""

    def __init__(self, tracer: LangfuseTracer) -> None:
        self.tracer = tracer

    # Unlike the course's, whose every trace belongs to one hard-coded user and its session, the trace's session is the
    # question's Conversation, so that Langfuse groups a Conversation's questions, and it has no user. Its metadata holds
    # the settings asked for. Every span of the question carries both. A question that fails ends its trace as an error,
    # which the course's leaves without an output. And it flushes nothing, where the course's flushes, blocking, at the
    # end of every request: the SDK sends from its own thread (README.md). The agent's questions are traced alike, under
    # the course's agent's name (README.md). The trace is tagged with the endpoint that answers the question, which the
    # course's never is, so that /ask's traces can be told from /stream's, and /ask-agentic's from /stream-agentic's
    # (README.md).
    @contextmanager
    def trace_request(self, request: AskRequest, conversation_id: UUID, *, endpoint: Endpoint) -> Iterator[RequestTrace | None]:
        """
        Main request trace context manager, rag_request for /ask and /stream, and agentic_rag_request for the agent,
        tagged with the endpoint that answers the question, which every span of it carries. Its trace ends with
        end_request, or end_agentic_request, or end_request_with_error, which it calls itself when a failure leaves it.
        """
        with self.tracer.trace_rag_request(
            query=request.query,
            session_id=str(conversation_id),
            metadata=_settings(request),
            name=_TRACE_NAMES[endpoint],
            tags=[endpoint],
        ) as trace:
            try:
                yield trace
            except Exception as e:
                self.end_request_with_error(trace, str(e))
                raise

    # Not in the course, which answers each question on its own (README.md).
    @contextmanager
    def trace_history(self, trace: RequestTrace | None, conversation_id: UUID | None) -> Iterator[LangfuseSpan | None]:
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

    def end_history(self, span: LangfuseSpan | None, history: list[dict[str, str]]) -> None:
        """End history span with how many earlier Answers it holds, each a question then its Answer."""
        if not span:
            return

        self.tracer.update_span(span=span, output={"answers": len(history) // 2})

    # Not in the course, which answers each question on its own (README.md).
    @contextmanager
    def trace_rewrite(
        self, trace: RequestTrace | None, model: str, messages: list[dict[str, str]]
    ) -> Iterator[LangfuseGeneration | None]:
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
    def trace_embedding(self, trace: RequestTrace | None, query: str) -> Iterator[LangfuseSpan | None]:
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

    # Unlike the course's, it adds the search_mode the Search runs with to the metadata of the trace's root span before it
    # runs, so that a question whose Search fails, or that fails after it, keeps it (README.md).
    @contextmanager
    def trace_search(self, trace: RequestTrace | None, query: str, top_k: int, search_mode: str) -> Iterator[LangfuseSpan | None]:
        """Search operation with timing."""
        if trace:
            self.tracer.update_span(span=trace.root, metadata={"search_mode": search_mode})
        span = self.tracer.create_span(trace=trace, name="search_retrieval", input_data={"query": query, "top_k": top_k})
        try:
            yield span
        finally:
            if span:
                span.end()

    def end_search(self, span: LangfuseSpan | None, chunks: list[dict[str, Any]], arxiv_ids: list[str], total_hits: int) -> None:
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
    def trace_prompt_construction(
        self, trace: RequestTrace | None, chunks: list[dict[str, Any]]
    ) -> Iterator[LangfuseSpan | None]:
        """Prompt building with timing."""
        span = self.tracer.create_span(trace=trace, name="prompt_construction", input_data={"chunk_count": len(chunks)})
        try:
            yield span
        finally:
            if span:
                span.end()

    def end_prompt(self, span: LangfuseSpan | None, messages: list[dict[str, str]]) -> None:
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

    # Unlike the course's, a generation rather than a span, with the chat's messages as its input, as are the agent's
    # judgements and Rephrased questions, which the course's agent means to trace as spans, through methods its tracing
    # client does not have (README.md).
    @contextmanager
    def trace_generation(
        self, trace: RequestTrace | None, model: str, messages: list[dict[str, str]], *, name: str = "llm_generation"
    ) -> Iterator[LangfuseGeneration | None]:
        """
        LLM generation with timing: the Answer's, llm_generation, or another of that name, such as one of the agent's
        judgements.
        """
        generation = self.tracer.create_generation(trace=trace, name=name, model=model, input_data=messages)
        try:
            yield generation
        finally:
            if generation:
                generation.end()

    # Unlike the course's, with the tokens the model read and wrote, which the course never records, though its README
    # offers dashboards of costs and LLM usage (README.md).
    def end_generation(self, generation: LangfuseGeneration | None, reply: ChatReply) -> None:
        """
        End generation with the text the model wrote, and the tokens it read and wrote as its usage, those Ollama
        reported.
        """
        if not generation:
            return

        self.tracer.update_span(span=generation, output=reply.text, usage=_usage(reply.prompt_eval_count, reply.eval_count))

    # Not in the course, whose agent records neither what its model wrote for a judgement nor the tokens (README.md).
    def end_structured_generation(self, generation: LangfuseGeneration | None, reply: StructuredReply[BaseModel]) -> None:
        """
        End generation with the structured output the model wrote, such as the scope judgement's score and reason, and the
        tokens it read and wrote as its usage, those Ollama reported.
        """
        if not generation:
            return

        self.tracer.update_span(
            span=generation, output=reply.output.model_dump(), usage=_usage(reply.prompt_eval_count, reply.eval_count)
        )

    # Not in the course, which saves no Answer (README.md).
    @contextmanager
    def trace_save(self, trace: RequestTrace | None, conversation_id: UUID) -> Iterator[LangfuseSpan | None]:
        """Saving of the Answer in its Conversation with timing."""
        span = self.tracer.create_span(trace=trace, name="answer_save", input_data={"conversation_id": str(conversation_id)})
        try:
            yield span
        finally:
            if span:
                span.end()

    # Unlike the course's, it adds to the metadata of the trace's root span the Answer's search_mode, a hit's included,
    # and whether the Answer came from the cache, so that a hit can be told apart (README.md).
    def end_request(self, trace: RequestTrace | None, response: AskResponse, total_duration: float, *, cache_hit: bool) -> None:
        """End main request trace: its root span, once its output and metadata are set."""
        self._end_with_answer(
            trace, response.answer, total_duration, metadata={"search_mode": response.search_mode, "cache_hit": cache_hit}
        )

    # Unlike the course's agent's, whose output holds its steps as strings, which its spans hold here, it ends as /ask's,
    # with the Answer, a refusal included (README.md).
    def end_agentic_request(self, trace: RequestTrace | None, response: AgenticAskResponse, total_duration: float) -> None:
        """
        End the agent's trace with its Answer. Its root span's metadata already holds the search_mode of the Search that
        ran, which each Search adds before it runs, and none for an Out-of-scope question, which runs none.
        """
        self._end_with_answer(trace, response.answer, total_duration, metadata=None)

    def _end_with_answer(
        self, trace: RequestTrace | None, answer: str, total_duration: float, metadata: dict[str, Any] | None
    ) -> None:
        """End main request trace with the Answer as its output: its root span, once its output and metadata are set."""
        if not trace:
            return

        self.tracer.update_span(
            span=trace.root,
            output={
                "answer": answer,
                "total_duration_seconds": round(total_duration, 3),
                "response_length": len(answer),
            },
            metadata=metadata,
        )
        trace.root.end()

    # Not in the course, whose failed questions leave their traces without an output (README.md).
    def end_request_with_error(self, trace: RequestTrace | None, message: str) -> None:
        """
        End main request trace as failed: with the message as its output, and an event at the error level that holds it,
        then its root span.
        """
        if not trace:
            return

        self.tracer.update_span(span=trace.root, output={"error": message})
        self.tracer.create_event(trace=trace, name="request_error", level="ERROR", status_message=message)
        trace.root.end()
