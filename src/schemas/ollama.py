"""Pydantic models for Ollama structured outputs."""

from pydantic import BaseModel, Field


class StandaloneQuestion(BaseModel):
    """
    Structured output of the rewrite of a follow-up, which the Search uses. Not in the course, which answers each question
    on its own (README.md).
    """

    question: str = Field(description="The follow-up, rewritten so that it can be understood without the conversation")
