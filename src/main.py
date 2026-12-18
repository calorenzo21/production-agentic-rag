import asyncio
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from src.config import get_settings
from src.db.factory import make_database
from src.routers import agentic_ask, conversations, feedback, hybrid_search, models, papers, ping
from src.routers.ask import ask_router, stream_router
from src.services.agents.factory import make_agentic_rag_service
from src.services.cache.factory import make_cache_client
from src.services.embeddings.factory import make_embeddings_service
from src.services.langfuse.factory import make_langfuse_tracer
from src.services.ollama.factory import make_ollama_client
from src.services.opensearch.factory import make_opensearch_client

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Lifespan for the API.
    """
    logger.info("Starting RAG API...")

    settings = get_settings()
    app.state.settings = settings

    database = make_database()
    app.state.database = database
    logger.info("Database connected")

    # Initialize search service
    opensearch_client = make_opensearch_client()
    app.state.opensearch_client = opensearch_client

    # Verify OpenSearch connectivity and create index if needed
    if opensearch_client.health_check():
        logger.info("OpenSearch connected successfully")

        # Setup hybrid index (supports all search types)
        setup_results = opensearch_client.setup_indices(force=False)
        if setup_results.get("hybrid_index"):
            logger.info("Hybrid index created")
        else:
            logger.info("Hybrid index already exists")

        # Get index statistics
        stats = opensearch_client.get_index_stats()
        logger.info(f"OpenSearch ready: {stats.get('document_count', 0)} documents indexed")
    else:
        logger.warning("OpenSearch connection failed - search features will be limited")

    # Unlike the course, the API builds neither the arXiv client nor the PDF parser: no endpoint downloads or parses
    # PDFs, and the API image has no Docling. Of the course's other services, it builds the Jina and Ollama clients, the
    # cache's, and the tracer.
    embeddings_service = make_embeddings_service()
    app.state.embeddings_service = embeddings_service
    ollama_client = make_ollama_client()
    app.state.ollama_client = ollama_client
    # Unlike the course's, the cache's client does not reach Redis at startup, so the API starts without Redis (README.md).
    cache_client = make_cache_client(settings)
    app.state.cache_client = cache_client
    # The SDK sends traces from its own thread, so nothing on a request's path waits on Langfuse (README.md).
    langfuse_tracer = make_langfuse_tracer()
    app.state.langfuse_tracer = langfuse_tracer
    # Once, with its graph compiled, where the course's builds it on every request, and with the tracer /ask and /stream
    # are traced with (README.md).
    app.state.agentic_rag = make_agentic_rag_service(opensearch_client, embeddings_service, ollama_client, langfuse_tracer)

    logger.info("API ready")
    yield

    # Cleanup. The course never closes the Jina client or the cache's, nor shuts the tracer down (README.md). Its Ollama
    # client holds no connection to close.
    await embeddings_service.close()
    await ollama_client.close()
    await cache_client.close()
    # The SDK blocks until the traces still pending are sent, so the tracer shuts down in a worker thread.
    await asyncio.to_thread(langfuse_tracer.shutdown)
    database.teardown()
    logger.info("API shutdown complete")


app = FastAPI(
    title="arXiv Paper Curator API",
    description="Personal arXiv CS.AI paper curator with RAG capabilities",
    version=os.getenv("APP_VERSION", "0.1.0"),
    lifespan=lifespan,
)

# Include routers
app.include_router(ping.router, prefix="/api/v1")
app.include_router(papers.router, prefix="/api/v1")
app.include_router(hybrid_search.router, prefix="/api/v1")  # Hybrid search supporting all modes
app.include_router(ask_router, prefix="/api/v1")  # RAG question answering with LLM
app.include_router(stream_router, prefix="/api/v1")  # Streaming RAG responses
app.include_router(models.router, prefix="/api/v1")  # The models that can write an Answer
app.include_router(conversations.router, prefix="/api/v1")  # The Conversations PostgreSQL holds
app.include_router(agentic_ask.router, prefix="/api/v1")  # The agent's Answers
app.include_router(agentic_ask.stream_router, prefix="/api/v1")  # The agent's Answers, streamed
app.include_router(feedback.router, prefix="/api/v1")  # Scores of the agent's Answers


if __name__ == "__main__":
    uvicorn.run(app, port=8000, host="0.0.0.0")  # noqa: S104
