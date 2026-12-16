"""Custom exceptions for the Mother-of-AI application."""


class RepositoryException(Exception):
    """Base exception for repository-related errors."""


class PaperNotFound(RepositoryException):
    """Exception raised when paper data is not found."""


class PaperNotSaved(RepositoryException):
    """Exception raised when paper data is not saved."""


class ConversationNotFound(RepositoryException):
    """Exception raised when PostgreSQL holds no Conversation of the id asked for, as when none was ever saved."""


class ParsingException(Exception):
    """Base exception for parsing-related errors."""


# Week 2: PDF parsing exceptions (implemented)
class PDFParsingException(ParsingException):
    """Base exception for PDF parsing-related errors."""


class PDFValidationError(PDFParsingException):
    """Exception raised when PDF file validation fails."""


class PDFDownloadException(Exception):
    """Base exception for PDF download-related errors."""


class PDFDownloadTimeoutError(PDFDownloadException):
    """Exception raised when PDF download times out."""


class PDFTooLargeError(PDFDownloadException):
    """Exception raised when a PDF download exceeds the size limit."""


class PDFCacheException(Exception):
    """Exception raised for PDF cache-related errors."""


# Week 3+: OpenSearch exceptions (placeholders for Week 1)
class OpenSearchException(Exception):
    """Base exception for OpenSearch-related errors."""


class PapersNotIndexed(OpenSearchException):
    """Exception raised when the indexing of Papers fails, with how many Papers it indexed before failing."""

    def __init__(self, message: str, *, papers_indexed: int) -> None:
        super().__init__(message)
        self.papers_indexed = papers_indexed


# Week 2+: ArXiv API exceptions
class ArxivAPIException(Exception):
    """Base exception for arXiv API-related errors."""


class ArxivAPITimeoutError(ArxivAPIException):
    """Exception raised when arXiv API request times out."""


class ArxivAPIRateLimitError(ArxivAPIException):
    """Exception raised when arXiv API rate limit is exceeded."""


class ArxivParseError(ArxivAPIException):
    """Exception raised when arXiv API response parsing fails."""


# Week 2+: Metadata fetching exceptions
class MetadataFetchingException(Exception):
    """Base exception for metadata fetching pipeline errors."""


class PipelineException(MetadataFetchingException):
    """Exception raised during pipeline execution."""


class LLMException(Exception):
    """Base exception for LLM-related errors."""


class OllamaException(LLMException):
    """Exception raised for Ollama service errors."""


class OllamaConnectionError(OllamaException):
    """Exception raised when cannot connect to Ollama service."""


class OllamaTimeoutError(OllamaException):
    """Exception raised when Ollama service times out."""


class OllamaModelNotFound(OllamaException):
    """Exception raised when Ollama does not have the model asked for, as when it was never pulled."""

    def __init__(self, model: str) -> None:
        super().__init__(f"Ollama does not have the model {model!r}")
        self.model = model


# Week 7+: not in the course, whose agent falls back without a word when a model's output is unusable (README.md).
class OllamaOutputUnusable(OllamaException):
    """
    Exception raised when a model writes output that cannot be used, such as a structured output that does not match its
    schema, which fails the question as Ollama failing does.
    """


# Week 6+: cache exceptions. Not in the course, whose cache client reports a failed read as a miss (README.md).
class CacheUnavailable(Exception):
    """Exception raised when Redis fails a read of the cache, or does not answer it in time."""


# General application exceptions
class ConfigurationError(Exception):
    """Exception raised when configuration is invalid."""
