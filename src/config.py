from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"


class DefaultSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        extra="ignore",
        frozen=True,
        env_nested_delimiter="__",
    )


class ArxivSettings(DefaultSettings):
    """arXiv API client settings."""

    # Without its prefix, it would also read unprefixed variables such as MAX_RESULTS.
    model_config = SettingsConfigDict(env_prefix="ARXIV__")

    base_url: str = "https://export.arxiv.org/api/query"
    namespaces: dict[str, str] = Field(
        default={
            "atom": "http://www.w3.org/2005/Atom",
            "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
            "arxiv": "http://arxiv.org/schemas/atom",
        }
    )
    # The course's Week 3 creates it whenever the settings load. The arXiv client creates it when it first needs it
    # instead, as the API and the migrations load the settings too, as a user who cannot create it (README.md).
    pdf_cache_dir: str = "./data/arxiv_pdfs"
    rate_limit_delay: float = 3.0  # seconds between requests
    timeout_seconds: int = 30
    # The course's Week 3 lowers it to 15. README.md records 5, to spend few Jina tokens, as a Deviation.
    max_results: int = 5
    search_category: str = "cs.AI"  # Default category to search
    download_max_retries: int = 3  # attempts at each PDF download, the first one included
    download_retry_delay_base: float = 5.0  # the nth retry waits n times this many seconds
    max_concurrent_downloads: int = 5
    max_concurrent_parsing: int = 1


class PDFParserSettings(DefaultSettings):
    """PDF parser service settings."""

    # Without its prefix, it would also read unprefixed variables such as MAX_PAGES.
    model_config = SettingsConfigDict(env_prefix="PDF_PARSER__")

    max_pages: int = 30
    max_file_size_mb: int = 20
    do_ocr: bool = False
    do_table_structure: bool = True


class ChunkingSettings(DefaultSettings):
    """Text chunking settings."""

    # Without its prefix, it would also read unprefixed variables such as CHUNK_SIZE.
    model_config = SettingsConfigDict(env_prefix="CHUNKING__")

    chunk_size: int = 600  # Target words per chunk
    overlap_size: int = 100  # Words to overlap between chunks
    min_chunk_size: int = 100  # Minimum words for a valid chunk
    section_based: bool = True  # Use section-based chunking when available


class OpenSearchSettings(DefaultSettings):
    """OpenSearch client settings."""

    # Without its prefix, it would also read unprefixed variables such as HOST and PASSWORD.
    model_config = SettingsConfigDict(env_prefix="OPENSEARCH__")

    host: str = "https://localhost:9200"
    index_name: str = "arxiv-papers"
    chunk_index_suffix: str = "chunks"  # The chunk index is the index name followed by it: arxiv-papers-chunks

    # Vector search settings. The course never reads them, as its chunk index's mapping hard-codes both (README.md).
    vector_dimension: int = 1024  # Jina embeddings dimension
    vector_space_type: str = "cosinesimil"  # cosinesimil, l2, innerproduct

    # Hybrid search settings. The course never reads the pipeline's name, which its code hard-codes too (README.md).
    rrf_pipeline_name: str = "hybrid-rrf-pipeline"
    # How many Chunks each half of a Search by words and meaning keeps, on every page: this many times the largest page.
    # The course never reads it (README.md).
    hybrid_search_size_multiplier: int = 2

    # The course's OpenSearch needs neither TLS nor a login. This one requires both, as the rag_app user.
    username: str = "rag_app"
    password: str = ""
    ca_certs: str = "secrets/opensearch/ca.crt"


class RedisSettings(DefaultSettings):
    """Redis cache settings."""

    # Without its prefix, it would also read unprefixed variables such as HOST and PASSWORD.
    model_config = SettingsConfigDict(env_prefix="REDIS__")

    host: str = "localhost"
    port: int = 6379
    # The course's Redis requires none. This one requires the password make setup generates (README.md).
    password: str = ""
    db: int = 0
    decode_responses: bool = True
    # The course waits 30 seconds for each, and retries, so a Redis that hangs stalls every request. This client waits 1
    # second at most and does not retry, so the API never waits on Redis for much longer than a second (README.md).
    socket_timeout: int = 1
    socket_connect_timeout: int = 1

    # Cache settings
    ttl_hours: int = 6  # Cache TTL in hours


class LangfuseSettings(DefaultSettings):
    """Langfuse tracing settings."""

    # Without its prefix, it would also read unprefixed variables such as HOST and DEBUG.
    model_config = SettingsConfigDict(env_prefix="LANGFUSE__")

    public_key: str = ""
    secret_key: str = ""
    # The course's is http://localhost:3000, where the interface listens here. This Langfuse listens on 3001 (README.md).
    host: str = "http://127.0.0.1:3001"
    enabled: bool = True
    flush_at: int = 15  # Number of events before flushing
    flush_interval: float = 1.0  # Seconds between flushes
    # The course never passes it to the SDK (README.md).
    timeout: int = 30
    # The course's max_retries is left out, as the SDK does not take it and retries on its own (README.md).
    debug: bool = False


class Settings(DefaultSettings):
    """Application settings."""

    app_version: str = "0.1.0"
    debug: bool = True
    environment: Literal["development", "staging", "production"] = "development"
    service_name: str = "rag-api"

    # PostgreSQL configuration
    postgres_database_url: str = "postgresql://rag_user@localhost:5432/rag_db"
    postgres_echo_sql: bool = False
    postgres_pool_size: int = 20
    postgres_max_overflow: int = 0

    # Ollama configuration (used in Week 1 notebook)
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:1b"
    ollama_timeout: int = 300  # 5 minutes for LLM operations
    # The context, in tokens, that Ollama generates an Answer in. Unlike the course, which lets Ollama choose it from the
    # memory available, fixed, so that a prompt of 10 Chunks never silently loses its system prompt (README.md).
    ollama_num_ctx: int = 16384
    # How many of a Conversation's latest Answers, with their questions, a follow-up's Answer is written with, so that
    # the prompt fits the context above. Not in the course, which answers each question on its own (README.md).
    ollama_history_answers: int = 10

    # Jina AI embeddings configuration. make setup cannot generate the key: the maintainer pastes it into .env.
    jina_api_key: str = ""

    # arXiv settings
    arxiv: ArxivSettings = Field(default_factory=ArxivSettings)

    # PDF parser settings
    pdf_parser: PDFParserSettings = Field(default_factory=PDFParserSettings)

    # Text chunking settings
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)

    # OpenSearch settings
    opensearch: OpenSearchSettings = Field(default_factory=OpenSearchSettings)

    # Redis settings, for the cache
    redis: RedisSettings = Field(default_factory=RedisSettings)

    # Langfuse settings, for tracing
    langfuse: LangfuseSettings = Field(default_factory=LangfuseSettings)

    @field_validator("postgres_database_url")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        if not v.startswith(("postgresql://", "postgresql+psycopg2://")):
            raise ValueError("Database URL must start with 'postgresql://' or 'postgresql+psycopg2://'")
        return v


@lru_cache
def get_settings() -> Settings:
    """Get application settings."""
    return Settings()
