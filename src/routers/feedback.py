from fastapi import APIRouter, HTTPException
from src.dependencies import LangfuseDep
from src.schemas.api.feedback import FeedbackRequest, FeedbackResponse

# A router of its own, where the course serves /feedback in /ask-agentic's (README.md).
router = APIRouter(tags=["agentic-rag"])


# Not traced, as in the course.
@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(request: FeedbackRequest, langfuse_tracer: LangfuseDep) -> FeedbackResponse:
    """
    A researcher's judgement of the agent's Answer, a score of the trace whose id /ask-agentic returned, recorded in
    Langfuse as user-feedback, with the comment. It answers 503 when tracing is off.
    """
    # Whether tracing is on, where the course's checks whether the tracer exists, which it always does, so that it answers
    # 500 when tracing is off (README.md).
    if langfuse_tracer.client is None:
        raise HTTPException(status_code=503, detail="Langfuse tracing is disabled. Cannot submit feedback.")

    langfuse_tracer.submit_feedback(trace_id=request.trace_id, score=request.score, comment=request.comment)
    return FeedbackResponse(success=True, message="Feedback recorded successfully")
