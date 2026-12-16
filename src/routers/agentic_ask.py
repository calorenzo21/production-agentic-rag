import logging
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from src.dependencies import AgenticRAGDep, DatabaseDep
from src.exceptions import OllamaException, OllamaModelNotFound, OpenSearchException
from src.schemas.api.ask import AgenticAskResponse, AskRequest
from src.services.answering import save_answer

logger = logging.getLogger(__name__)

router = APIRouter(tags=["agentic-rag"])


@router.post("/ask-agentic", response_model=AgenticAskResponse)
async def ask_agentic(request: AskRequest, agentic_rag: AgenticRAGDep, database: DatabaseDep) -> AgenticAskResponse:
    """
    The agent's Answer to a question: it judges whether the question is in scope, and refuses an Out-of-scope question
    without a Search. Otherwise it searches with the question's settings, judges whether the Chunks found suit the
    question, searches once more with a Rephrased question when they do not, and writes the Answer from those that suit
    it, with their Sources, or says that no Search found any. The Answer is saved in a new Conversation, with its steps,
    and neither read from the cache nor written to it (ADR 0008).
    """
    # Follow-ups through the agent come with its Standalone question, in a later slice of Week 7.
    if request.conversation_id is not None:
        raise HTTPException(status_code=422, detail="The agent answers only a Conversation's first question for now")
    conversation_id = uuid4()

    # Unlike the course's, which answers 500 with the exception's text, whatever the failure, it fails as /ask does, and
    # saves nothing (README.md).
    try:
        answer = await agentic_rag.ask(request)
        # Once complete, a refusal too, as it is what the researcher sees.
        await save_answer(
            database,
            request,
            conversation_id,
            text=answer.text,
            sources=answer.sources,
            search_mode=answer.search_mode,
            search_query=request.query,
            reasoning_steps=answer.reasoning_steps,
        )
    except OpenSearchException as e:
        logger.error(f"Search error in ask-agentic endpoint: {e}")
        raise HTTPException(status_code=503, detail="Search service is currently unavailable") from e
    except OllamaModelNotFound as e:
        logger.warning(f"Ollama does not have the model asked for: {e}")
        raise HTTPException(status_code=422, detail=f"Ollama does not have the model {e.model!r}") from e
    except OllamaException as e:
        logger.error(f"Generation error in ask-agentic endpoint: {e}")
        raise HTTPException(status_code=503, detail="LLM service is currently unavailable") from e
    except Exception as e:
        # With its traceback, as the caller does not get the exception's text.
        logger.exception("Error in ask-agentic endpoint")
        raise HTTPException(status_code=500, detail="Failed to process question") from e

    return AgenticAskResponse(
        query=request.query,
        answer=answer.text,
        sources=answer.sources,
        chunks_used=answer.chunks_used,
        search_mode=answer.search_mode,
        search_query=request.query,
        conversation_id=conversation_id,
        reasoning_steps=answer.reasoning_steps,
        retrieval_attempts=answer.retrieval_attempts,
        # The agent is not traced yet.
        trace_id=None,
    )
