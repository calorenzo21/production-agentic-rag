from src.services.agents.agentic_rag import AgenticRAGService
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.langfuse.client import LangfuseTracer
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient


def make_agentic_rag_service(
    opensearch_client: OpenSearchClient,
    embeddings_client: JinaEmbeddingsClient,
    ollama_client: OllamaClient,
    langfuse_tracer: LangfuseTracer,
) -> AgenticRAGService:
    """
    The agent, with the clients and the tracer the API built at startup. Unlike the course's, it takes neither a model,
    which its caller passes and which it does not take, so that every call to /ask-agentic answers 500, nor a top_k or a
    Search mode: each question brings its own (README.md).
    """
    return AgenticRAGService(opensearch_client, embeddings_client, ollama_client, langfuse_tracer)
