from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from src.config import get_settings


class AskRequest(BaseModel):
    """Request model for RAG question answering."""

    query: str = Field(..., description="User's question", min_length=1, max_length=1000)
    top_k: int = Field(3, description="Number of top chunks to retrieve", ge=1, le=10)
    use_hybrid: bool = Field(True, description="Use hybrid search (BM25 + vector)")
    # OLLAMA_MODEL by default, which the course never reads, as its default is fixed at llama3.2:1b (README.md).
    model: str = Field(
        default_factory=lambda: get_settings().ollama_model,
        description="Ollama model to use for generation, OLLAMA_MODEL by default",
    )
    categories: list[str] | None = Field(None, description="Filter by arXiv categories")
    # Not in the course, which answers each question on its own (README.md).
    conversation_id: UUID | None = Field(
        None, description="The Conversation the question continues. Without one, the question starts a new Conversation"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What are transformers in machine learning?",
                "top_k": 3,
                "use_hybrid": True,
                "model": "llama3.2:1b",
                "categories": ["cs.AI", "cs.LG"],
                "conversation_id": "0c7f3e2a-5b1d-4f8e-9a6c-2d4b8e1f7a90",
            }
        }
    )


class Source(BaseModel):
    """A Paper from whose Chunks an Answer was written, with the title and the PDF link its Chunks hold."""

    arxiv_id: str = Field(..., description="The Paper's arXiv ID, without its Version")
    title: str = Field(..., description="The Paper's title")
    pdf_url: str = Field(..., description="The PDF of the Version the curator holds")


class AnswerResponse(BaseModel):
    """
    What a question gets back, through /ask or the agent's /ask-agentic: its Answer, with its Sources, what it was written
    from, and the Conversation it was saved in.
    """

    query: str = Field(..., description="Original user question")
    answer: str = Field(..., description="Generated answer from LLM")
    # Papers, where the course's are links to their PDFs (README.md).
    sources: list[Source] = Field(..., description="Source papers, each once, in the order of its best chunk")
    chunks_used: int = Field(..., description="Number of chunks used for generation")
    # Null only when no Search ran, as for the agent's refusal of an Out-of-scope question, so /ask's narrows it. The
    # course's agent echoes use_hybrid (README.md).
    search_mode: str | None = Field(
        ..., description="The Search the Answer was written from, or the last that ran: bm25 or hybrid, or null when none ran"
    )
    # Not in the course, which answers each question on its own (README.md).
    search_query: str = Field(
        ...,
        description=(
            "The question the Search used: for a follow-up, the standalone question its model rewrote it into, and for a "
            "Conversation's first question, the question as written"
        ),
    )
    conversation_id: UUID = Field(..., description="The Conversation the Answer was saved in, new when the question gave none")


class AskResponse(AnswerResponse):
    """Response model for RAG question answering."""

    # Never null, as /ask searches for every question.
    search_mode: str = Field(..., description="Search mode used: bm25 or hybrid")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What are transformers in machine learning?",
                "answer": "Transformers are a neural network architecture...",
                "sources": [
                    {
                        "arxiv_id": "1706.03762",
                        "title": "Attention Is All You Need",
                        "pdf_url": "https://arxiv.org/pdf/1706.03762v7",
                    },
                    {
                        "arxiv_id": "1810.04805",
                        "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
                        "pdf_url": "https://arxiv.org/pdf/1810.04805v2",
                    },
                ],
                "chunks_used": 3,
                "search_mode": "hybrid",
                "search_query": "What are transformers in machine learning?",
                "conversation_id": "0c7f3e2a-5b1d-4f8e-9a6c-2d4b8e1f7a90",
            }
        }
    )


# Not in the course, whose reasoning_steps are strings that lose each step's details, and always end with "Generated
# answer from context", even for a refusal (README.md). The same steps are saved with the agent's Answer.
class StandaloneStep(BaseModel):
    """
    A follow-up's Standalone question, which the agent judges, searches for and rephrases, a step not in the course, which
    answers each question on its own (README.md).
    """

    step: Literal["standalone"] = "standalone"
    question: str


class ScopeStep(BaseModel):
    """The scope judgement: the question's score, from 0 to 100, and whether it is in scope, at 60 or more."""

    step: Literal["scope"] = "scope"
    score: int
    in_scope: bool


class SearchStep(BaseModel):
    """A Search the agent ran: which of its Searches it was, from 1, what it searched for, and how many Chunks it found."""

    step: Literal["search"] = "search"
    attempt: int
    query: str
    chunks: int


class GradeStep(BaseModel):
    """The judgement of the Chunks a Search found, all together: whether they suit the question, and why."""

    step: Literal["grade"] = "grade"
    relevant: bool
    reasoning: str


class RephraseStep(BaseModel):
    """The Rephrased question the agent searches next, as the Chunks it found did not suit the question."""

    step: Literal["rephrase"] = "rephrase"
    question: str


ReasoningStep = Annotated[StandaloneStep | ScopeStep | SearchStep | GradeStep | RephraseStep, Field(discriminator="step")]


# Unlike /ask's, its search_mode is null when no Search ran, as for an Out-of-scope question.
class AgenticAskResponse(AnswerResponse):
    """Response model for a question the agent answered: /ask's, with the steps the agent took."""

    reasoning_steps: list[ReasoningStep] = Field(..., description="The steps the agent took, in order")
    retrieval_attempts: int = Field(..., description="How many Searches the agent ran, at most 2")
    # Where the course's is never set, so that /feedback cannot be used from a response (README.md).
    trace_id: str | None = Field(
        None,
        description="The id of the question's trace in Langfuse, 32 hexadecimal characters, or null when tracing is off",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What are transformers in machine learning?",
                "answer": "Transformers are a neural network architecture...",
                "sources": [
                    {
                        "arxiv_id": "1706.03762",
                        "title": "Attention Is All You Need",
                        "pdf_url": "https://arxiv.org/pdf/1706.03762v7",
                    },
                ],
                "chunks_used": 3,
                "search_mode": "hybrid",
                "search_query": "What are transformers in machine learning?",
                "conversation_id": "0c7f3e2a-5b1d-4f8e-9a6c-2d4b8e1f7a90",
                "reasoning_steps": [
                    {"step": "scope", "score": 92, "in_scope": True},
                    {"step": "search", "attempt": 1, "query": "What are transformers in machine learning?", "chunks": 3},
                    {"step": "grade", "relevant": True, "reasoning": "The Chunks describe the transformer architecture."},
                ],
                "retrieval_attempts": 1,
                "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
            }
        }
    )
