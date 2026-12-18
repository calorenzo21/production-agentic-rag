from pydantic import BaseModel, ConfigDict, Field


# The course's, which it defines with /ask's, in src/schemas/api/ask.py.
class FeedbackRequest(BaseModel):
    """Request model for user feedback on RAG answers."""

    trace_id: str = Field(..., description="Langfuse trace ID from the response")
    score: float = Field(..., description="Feedback score (0-1 or -1 to 1)", ge=-1, le=1)
    comment: str | None = Field(None, description="Optional feedback comment", max_length=1000)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "trace_id": "0123456789abcdef0123456789abcdef",
                "score": 1.0,
                "comment": "This answer was very helpful and accurate!",
            }
        }
    )


class FeedbackResponse(BaseModel):
    """Response model for feedback submission."""

    success: bool = Field(..., description="Whether feedback was recorded successfully")
    message: str = Field(..., description="Status message")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "success": True,
                "message": "Feedback recorded successfully",
            }
        }
    )
