"""Pydantic models for Ollama structured outputs."""

from pydantic import BaseModel, Field


class RAGResponse(BaseModel):
    """Structured response model for RAG queries. /ask keeps only its answer, as the course's does."""

    answer: str = Field(description="Comprehensive answer based on the provided paper excerpts")
    sources: list[str] = Field(
        default_factory=list,
        description="List of PDF URLs from papers used in the answer",
    )
    confidence: str | None = Field(
        default=None,
        description="Confidence level: high, medium, or low based on excerpt relevance",
    )
    citations: list[str] | None = Field(
        default=None,
        description="Specific arXiv IDs or paper titles referenced in the answer",
    )


class StandaloneQuestion(BaseModel):
    """
    Structured output of the rewrite of a follow-up, which the Search uses. Not in the course, which answers each question
    on its own (README.md).
    """

    question: str = Field(description="The follow-up, rewritten so that it can be understood without the conversation")
