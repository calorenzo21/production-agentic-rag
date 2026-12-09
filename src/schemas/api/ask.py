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


class AskResponse(BaseModel):
    """Response model for RAG question answering."""

    query: str = Field(..., description="Original user question")
    answer: str = Field(..., description="Generated answer from LLM")
    # Papers, where the course's are links to their PDFs (README.md).
    sources: list[Source] = Field(..., description="Source papers, each once, in the order of its best chunk")
    chunks_used: int = Field(..., description="Number of chunks used for generation")
    search_mode: str = Field(..., description="Search mode used: bm25 or hybrid")
    # Not in the course, which answers each question on its own (README.md).
    search_query: str = Field(
        ...,
        description=(
            "The question the Search used: for a follow-up, the standalone question its model rewrote it into, and for a "
            "Conversation's first question, the question as written"
        ),
    )
    conversation_id: UUID = Field(..., description="The Conversation the Answer was saved in, new when the question gave none")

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
