import httpx
from src.config import Settings, get_settings
from src.services.langfuse.client import LangfuseTracer


# Unlike the course's, it takes the settings and a transport, as the Jina and Ollama clients' factories do, and caches no
# tracer: the API shuts down the one it builds when it stops, so a cached one would come back shut down at its next
# startup (README.md).
def make_langfuse_tracer(settings: Settings | None = None, transport: httpx.BaseTransport | None = None) -> LangfuseTracer:
    """
    Create and return a Langfuse tracer instance.

    :param settings: Optional settings instance
    :param transport: None reaches Langfuse's public API over the network. Tests pass a transport that fakes it.
    :returns: Configured Langfuse tracer
    """
    if settings is None:
        settings = get_settings()
    return LangfuseTracer(settings, transport=transport)
