import asyncio
import time
from collections.abc import AsyncGenerator
from uuid import UUID, uuid4

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from src.dependencies import AgenticRAGDep, DatabaseDep, LangfuseDep, OllamaDep, SettingsDep
from src.routers.events import RESEARCHER_DISCONNECTED, event, event_stream
from src.routers.failures import http_exception_for
from src.schemas.api.ask import AgenticAskResponse, AskRequest
from src.services.agents.agentic_rag import AgentEvent, AnswerStart
from src.services.answering import read_history, save_answer
from src.services.langfuse.client import RequestTrace
from src.services.langfuse.tracer import RAGTracer

router = APIRouter(tags=["agentic-rag"])
# Not in the course, whose agent does not stream (README.md).
stream_router = APIRouter(tags=["agentic-rag-stream"])


@router.post("/ask-agentic", response_model=AgenticAskResponse)
async def ask_agentic(
    request: AskRequest,
    agentic_rag: AgenticRAGDep,
    database: DatabaseDep,
    settings: SettingsDep,
    langfuse_tracer: LangfuseDep,
) -> AgenticAskResponse:
    """
    The agent's Answer to a question: it judges whether the question is in scope, and refuses an Out-of-scope question
    without a Search. Otherwise it searches with the question's settings, judges whether the Chunks found suit the
    question, searches once more with a Rephrased question when they do not, and writes the Answer from those that suit
    it, with their Sources, or says that no Search found any. The Answer is saved in the Conversation the question
    continues, or a new one, with its steps, and neither read from the cache nor written to it (ADR 0008). The question is
    a trace in Langfuse, whose id the response returns.
    """
    rag_tracer = RAGTracer(langfuse_tracer)
    start_time = time.time()
    # The Conversation the question continues, or a new one, which exists once its first Answer is saved, as /ask's. The
    # course's answers each question on its own (README.md). Chosen before the question's trace starts, as its session.
    conversation_id = request.conversation_id or uuid4()

    # As /ask's, its trace ends as an error when a failure leaves it, with the failure's status and message (README.md).
    with rag_tracer.trace_request(request, conversation_id, endpoint="ask-agentic") as trace:
        # Unlike the course's, which answers 500 with the exception's text, whatever the failure, it fails as /ask does,
        # and saves nothing (README.md).
        try:
            # The Conversation's earlier questions and Answers, read before the agent starts, as /ask reads them before
            # the Search, so that a Conversation that does not exist costs no generation.
            with rag_tracer.trace_history(trace, request.conversation_id) as history_span:
                history = await read_history(database, request.conversation_id, settings.ollama_history_answers)
                rag_tracer.end_history(history_span, history)
            # Each of its steps a span or a generation of the question's trace.
            run = await agentic_rag.ask(request, history, trace)
            answer = run.answer
            # Once complete, a refusal too, as it is what the researcher sees.
            with rag_tracer.trace_save(trace, conversation_id):
                await save_answer(
                    database,
                    request,
                    conversation_id,
                    text=answer.text,
                    sources=answer.sources,
                    chunks_used=answer.chunks_used,
                    search_mode=answer.search_mode,
                    search_query=run.search_query,
                    reasoning_steps=run.reasoning_steps,
                )

            response = AgenticAskResponse(
                query=request.query,
                answer=answer.text,
                sources=answer.sources,
                chunks_used=answer.chunks_used,
                search_mode=answer.search_mode,
                search_query=run.search_query,
                conversation_id=conversation_id,
                reasoning_steps=run.reasoning_steps,
                retrieval_attempts=run.retrieval_attempts,
                # Where the course's is never set, so that /feedback cannot be used from a response (README.md).
                trace_id=trace.id if trace else None,
            )
            rag_tracer.end_agentic_request(trace, response, time.time() - start_time)
            return response

        except Exception as e:
            raise http_exception_for(e, "ask-agentic") from e


@stream_router.post("/stream-agentic")
async def stream_agentic(
    request: AskRequest,
    agentic_rag: AgenticRAGDep,
    ollama_client: OllamaDep,
    database: DatabaseDep,
    settings: SettingsDep,
    langfuse_tracer: LangfuseDep,
) -> StreamingResponse:
    """
    The agent's Answer to a question, as /ask-agentic gives it, streamed as /stream streams /ask's: each step as it ends,
    then /stream's events, the first with the question's trace id, then each piece of the Answer's text as it is written,
    or a refusal's text in one piece, then the whole Answer once it is saved with its steps (ADR 0008). Not in the course,
    whose agent does not stream (README.md).
    """
    rag_tracer = RAGTracer(langfuse_tracer)
    start_time = time.time()
    # As /ask-agentic's, chosen before the question's trace starts, as its session.
    conversation_id = request.conversation_id or uuid4()

    # The stream opens once the Conversation and the model are checked, so that those two failures answer with an HTTP
    # status, as /stream's do, and the steps that take most of a question's time are sent as each ends. The trace's
    # context ends it as an error when a failure leaves it, before the stream opens, and the stream ends it otherwise.
    with rag_tracer.trace_request(request, conversation_id, endpoint="stream-agentic") as trace:
        try:
            with rag_tracer.trace_history(trace, request.conversation_id) as history_span:
                history = await read_history(database, request.conversation_id, settings.ollama_history_answers)
                rag_tracer.end_history(history_span, history)
            # Before the agent starts, as its first step asks the model.
            await ollama_client.check_model(request.model)
        except Exception as e:
            raise http_exception_for(e, "stream-agentic") from e

    async def generate_stream() -> AsyncGenerator[str, None]:
        run_stream = agentic_rag.stream(request, history, trace)
        try:
            try:
                async for agent_event in run_stream:
                    yield _event_of(agent_event, conversation_id, trace)
            finally:
                # However the run ends, the graph is stopped, which cancels the Answer's generation in Ollama unless it
                # is done.
                await run_stream.aclose()
            run = run_stream.run

            # Once complete, a refusal too, and before the final event, so that an Answer the researcher sees as done is
            # in its Conversation, with its steps, as sent. A failure before, or the researcher disconnecting, saves
            # nothing.
            with rag_tracer.trace_save(trace, conversation_id):
                await save_answer(
                    database,
                    request,
                    conversation_id,
                    text=run.answer.text,
                    sources=run.answer.sources,
                    chunks_used=run.answer.chunks_used,
                    search_mode=run.answer.search_mode,
                    search_query=run.search_query,
                    reasoning_steps=run.reasoning_steps,
                )
            response = AgenticAskResponse(
                query=request.query,
                answer=run.answer.text,
                sources=run.answer.sources,
                chunks_used=run.answer.chunks_used,
                search_mode=run.answer.search_mode,
                search_query=run.search_query,
                conversation_id=conversation_id,
                reasoning_steps=run.reasoning_steps,
                retrieval_attempts=run.retrieval_attempts,
                trace_id=trace.id if trace else None,
            )
            rag_tracer.end_agentic_request(trace, response, time.time() - start_time)

        # Unlike /stream's, a failure of OpenSearch or Ollama can come once the stream is open, at any step, so the event
        # holds the message /ask-agentic answers the same failure with, never the exception's text, which the log keeps,
        # and the trace ends with it at the error level.
        except Exception as e:
            message = str(http_exception_for(e, "stream-agentic").detail)
            rag_tracer.end_request_with_error(trace, message)
            yield event({"error": message})
            return
        # The researcher disconnecting before the Answer is saved ends the trace at the error level too, as /stream's.
        except (asyncio.CancelledError, GeneratorExit):
            rag_tracer.end_request_with_error(trace, RESEARCHER_DISCONNECTED)
            raise

        yield event({"answer": run.answer.text, "done": True})

    return event_stream(generate_stream())


def _event_of(agent_event: AgentEvent, conversation_id: UUID, trace: RequestTrace | None) -> str:
    """
    The server-sent event that sends what the agent's run streamed: a step, as its model dumps it, told apart by its step
    key, or /stream's first event, with the trace's id too, or a piece of the Answer's text.
    """
    if isinstance(agent_event, str):
        return event({"chunk": agent_event})
    if isinstance(agent_event, AnswerStart):
        return event(
            {
                "sources": [source.model_dump() for source in agent_event.sources],
                "chunks_used": agent_event.chunks_used,
                "search_mode": agent_event.search_mode,
                "search_query": agent_event.search_query,
                "conversation_id": str(conversation_id),
                "trace_id": trace.id if trace else None,
            }
        )
    return event(agent_event.model_dump())
