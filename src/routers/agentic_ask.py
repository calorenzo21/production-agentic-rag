import time
from uuid import uuid4

from fastapi import APIRouter
from src.dependencies import AgenticRAGDep, DatabaseDep, LangfuseDep, SettingsDep
from src.routers.failures import http_exception_for
from src.schemas.api.ask import AgenticAskResponse, AskRequest
from src.services.answering import read_history, save_answer
from src.services.langfuse.tracer import RAGTracer

router = APIRouter(tags=["agentic-rag"])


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
    with rag_tracer.trace_request(request, conversation_id, name="agentic_rag_request") as trace:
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
