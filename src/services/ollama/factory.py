import httpx
from src.config import Settings, get_settings
from src.services.ollama.client import OllamaClient


# Unlike the course's, it takes the settings and a transport, as the Jina client's factory does, and caches no client: the
# API closes the one it builds when it stops, so a cached one would come back closed at its next startup (README.md).
def make_ollama_client(settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None) -> OllamaClient:
    """
    Create and return an Ollama client instance.

    :param settings: Optional settings instance
    :param transport: None reaches Ollama over the network. Tests pass a transport that fakes Ollama.
    :returns: Configured Ollama client
    """
    if settings is None:
        settings = get_settings()
    return OllamaClient(settings, transport=transport)
