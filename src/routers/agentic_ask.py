from uuid import uuid4

from fastapi import APIRouter
from src.dependencies import AgenticRAGDep, DatabaseDep, SettingsDep
from src.routers.failures import http_exception_for
from src.schemas.api.ask import AgenticAskResponse, AskRequest
from src.services.answering import read_history, save_answer

router = APIRouter(tags=["agentic-rag"])


@router.post("/ask-agentic", response_model=AgenticAskResponse)
async def ask_agentic(
    request: AskRequest, agentic_rag: AgenticRAGDep, database: DatabaseDep, settings: SettingsDep
) -> AgenticAskResponse:
    """
    The agent's Answer to a question: it judges whether the question is in scope, and refuses an Out-of-scope question
    without a Search. Otherwise it searches with the question's settings, judges whether the Chunks found suit the
    question, searches once more with a Rephrased question when they do not, and writes the Answer from those that suit
    it, with their Sources, or says that no Search found any. The Answer is saved in the Conversation the question
    continues, or a new one, with its steps, and neither read from the cache nor written to it (ADR 0008).
    """
    # The Conversation the question continues, or a new one, which exists once its first Answer is saved, as /ask's. The
    # course's answers each question on its own (README.md).
    conversation_id = request.conversation_id or uuid4()

    # Unlike the course's, which answers 500 with the exception's text, whatever the failure, it fails as /ask does, and
    # saves nothing (README.md).
    try:
        # The Conversation's earlier questions and Answers, read before the agent starts, as /ask reads them before the
        # Search, so that a Conversation that does not exist costs no generation.
        history = await read_history(database, request.conversation_id, settings.ollama_history_answers)
        run = await agentic_rag.ask(request, history)
        answer = run.answer
        # Once complete, a refusal too, as it is what the researcher sees.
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
    except Exception as e:
        raise http_exception_for(e, "ask-agentic") from e

    return AgenticAskResponse(
        query=request.query,
        answer=answer.text,
        sources=answer.sources,
        chunks_used=answer.chunks_used,
        search_mode=answer.search_mode,
        search_query=run.search_query,
        conversation_id=conversation_id,
        reasoning_steps=run.reasoning_steps,
        retrieval_attempts=run.retrieval_attempts,
        # The agent is not traced yet.
        trace_id=None,
    )
