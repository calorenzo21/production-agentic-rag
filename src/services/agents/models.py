"""
The structured outputs the agent's model writes, the course's: their fields and descriptions are the JSON schema Ollama
holds the model to. The course's other models, for sources, tool artefacts, routing decisions, grading results and
reasoning steps as strings, are left out, as the agent's state and steps hold those (README.md).
"""

from typing import Literal

from pydantic import BaseModel, Field


class GuardrailScoring(BaseModel):
    """Scoring result of a user query for guardrail validation.

    :param score: Relevance score between 0 and 100
    :param reason: Brief explanation for the score
    """

    score: int = Field(ge=0, le=100, description="Relevance score between 0 and 100")
    reason: str = Field(description="Brief reason for the score")


class GradeDocuments(BaseModel):
    """Binary score for document relevance check.

    :param binary_score: Relevance score: 'yes' or 'no'
    :param reasoning: Explanation for the relevance decision
    """

    binary_score: Literal["yes", "no"] = Field(description="Document relevance: 'yes' or 'no'")
    reasoning: str = Field(default="", description="Explanation for the decision")


class QueryRewriteOutput(BaseModel):
    """Structured output for query rewriting."""

    rewritten_query: str = Field(description="The improved query optimized for document retrieval")
    reasoning: str = Field(description="Brief explanation of how the query was improved")
