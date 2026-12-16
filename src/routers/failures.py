"""
How a question's failure answers, the same through /ask, /stream before its stream opens, and /ask-agentic: with an HTTP
status and a fixed message, never the exception's text, which the log keeps, where the course's answers 500 with that text
(README.md).
"""

import logging

from fastapi import HTTPException
from src.exceptions import ConversationNotFound, OllamaException, OllamaModelNotFound, OpenSearchException

logger = logging.getLogger(__name__)


def http_exception_for(error: Exception, endpoint: str) -> HTTPException:
    """
    The HTTP status and message a question's failure answers with, logged with the endpoint it failed in: 404 for a
    Conversation PostgreSQL does not hold, 503 when OpenSearch fails the Search, 422 for a model Ollama does not have,
    naming it, 503 when Ollama does not answer or fails, or writes an output it cannot use, and 500 for any other failure.

    Args:
        error: The failure, caught as it left the question
        endpoint: The endpoint it failed in, such as "ask", for the log
    """
    if isinstance(error, ConversationNotFound):
        return HTTPException(status_code=404, detail="Conversation not found")
    if isinstance(error, OpenSearchException):
        logger.error(f"Search error in {endpoint} endpoint: {error}")
        return HTTPException(status_code=503, detail="Search service is currently unavailable")
    # Before any other failure of Ollama, of which it is one.
    if isinstance(error, OllamaModelNotFound):
        logger.warning(f"Ollama does not have the model asked for: {error}")
        return HTTPException(status_code=422, detail=f"Ollama does not have the model {error.model!r}")
    if isinstance(error, OllamaException):
        logger.error(f"Generation error in {endpoint} endpoint: {error}")
        return HTTPException(status_code=503, detail="LLM service is currently unavailable")
    # With its traceback, as the caller does not get the exception's text.
    logger.error(f"Error in {endpoint} endpoint", exc_info=error)
    return HTTPException(status_code=500, detail="Failed to process question")
