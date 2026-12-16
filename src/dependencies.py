from collections.abc import Generator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session
from src.config import Settings, get_settings
from src.db.interfaces.base import BaseDatabase
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.cache.client import CacheClient
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.langfuse.client import LangfuseTracer
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient


def get_database(request: Request) -> BaseDatabase:
    """Get database from the request state."""
    database: BaseDatabase = request.app.state.database
    return database


def get_db_session(database: Annotated[BaseDatabase, Depends(get_database)]) -> Generator[Session, None, None]:
    """Get database session dependency."""
    with database.get_session() as session:
        yield session


def get_opensearch_client(request: Request) -> OpenSearchClient:
    """Get OpenSearch client from the request state."""
    opensearch_client: OpenSearchClient = request.app.state.opensearch_client
    return opensearch_client


def get_embeddings_service(request: Request) -> JinaEmbeddingsClient:
    """Get embeddings service from the request state."""
    embeddings_service: JinaEmbeddingsClient = request.app.state.embeddings_service
    return embeddings_service


def get_ollama_client(request: Request) -> OllamaClient:
    """Get Ollama client from the request state."""
    ollama_client: OllamaClient = request.app.state.ollama_client
    return ollama_client


# Unlike the course's, it never returns None: the API starts with the cache's client even without Redis (README.md).
def get_cache_client(request: Request) -> CacheClient:
    """Get cache client from the request state."""
    cache_client: CacheClient = request.app.state.cache_client
    return cache_client


def get_langfuse_tracer(request: Request) -> LangfuseTracer:
    """Get Langfuse tracer from the request state."""
    langfuse_tracer: LangfuseTracer = request.app.state.langfuse_tracer
    return langfuse_tracer


# Unlike the course's, which builds the agent on every request, passing its factory a model it does not take, so that
# every call answers 500, the agent is built once, at startup (README.md).
def get_agentic_rag(request: Request) -> AgenticRAGService:
    """Get the agent from the request state."""
    agentic_rag: AgenticRAGService = request.app.state.agentic_rag
    return agentic_rag


# Dependency annotations
SettingsDep = Annotated[Settings, Depends(get_settings)]
DatabaseDep = Annotated[BaseDatabase, Depends(get_database)]
SessionDep = Annotated[Session, Depends(get_db_session)]
OpenSearchDep = Annotated[OpenSearchClient, Depends(get_opensearch_client)]
EmbeddingsDep = Annotated[JinaEmbeddingsClient, Depends(get_embeddings_service)]
OllamaDep = Annotated[OllamaClient, Depends(get_ollama_client)]
CacheDep = Annotated[CacheClient, Depends(get_cache_client)]
LangfuseDep = Annotated[LangfuseTracer, Depends(get_langfuse_tracer)]
AgenticRAGDep = Annotated[AgenticRAGService, Depends(get_agentic_rag)]
