import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
from langfuse import Langfuse  # type: ignore[import-untyped]  # It ships no type information.
from src.config import Settings

logger = logging.getLogger(__name__)


class LangfuseTracer:
    """Wrapper for Langfuse tracing client."""

    # Unlike the course's, it takes a transport, as the Jina and Ollama clients do, and gives the SDK an HTTP client built
    # on it, which the SDK's background ingestion and its API calls both send through. It passes the SDK the retries and
    # the timeout, which the course's never does (README.md).
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        """
        :param settings: The application's settings, whose Langfuse settings the tracer reads
        :param transport: None reaches Langfuse over the network. Tests pass a transport that fakes Langfuse.
        """
        self.settings = settings.langfuse
        self.client: Langfuse | None = None
        self._http_client: httpx.Client | None = None

        if self.settings.enabled and self.settings.public_key and self.settings.secret_key:
            try:
                self._http_client = httpx.Client(transport=transport, timeout=self.settings.timeout)
                self.client = Langfuse(
                    public_key=self.settings.public_key,
                    secret_key=self.settings.secret_key,
                    host=self.settings.host,
                    flush_at=self.settings.flush_at,
                    flush_interval=self.settings.flush_interval,
                    max_retries=self.settings.max_retries,
                    timeout=self.settings.timeout,
                    httpx_client=self._http_client,
                    debug=self.settings.debug,
                )
                logger.info(f"Langfuse tracing initialized (host: {self.settings.host})")
            except Exception as e:
                logger.error(f"Failed to initialize Langfuse: {e}")
                self.client = None
        else:
            logger.info("Langfuse tracing disabled or missing credentials")

    @contextmanager
    def trace_rag_request(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        """
        Context manager for tracing a RAG request.

        :param query: The user's query
        :param user_id: Optional user identifier
        :param session_id: Optional session identifier
        :param metadata: Additional metadata to attach to the trace
        :returns: Trace object if Langfuse is enabled, None otherwise
        """
        if not self.client:
            yield None
            return

        # Unlike the course's, the trace is yielded outside the try, which catches the failures of its creation alone.
        # The course's catches any exception raised inside the traced request too, an HTTPException included, then
        # yields again, which Python turns into a RuntimeError, so the client gets a bare 500 (README.md).
        try:
            # Create a trace using v2 API
            trace = self.client.trace(
                name="rag_request",
                input={"query": query},
                metadata=metadata or {},
                user_id=user_id,
                session_id=session_id,
            )
        except Exception as e:
            logger.error(f"Error creating Langfuse trace: {e}")
            trace = None
        yield trace

    def create_span(
        self,
        trace: Any,
        name: str,
        input_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        """
        Create a span within a trace.

        :param trace: Parent trace object
        :param name: Name of the span
        :param input_data: Input data for the span
        :param metadata: Additional metadata
        :returns: Span object if successful, None otherwise
        """
        if not trace or not self.client:
            return None

        try:
            # Create a span using v2 API
            return self.client.span(
                trace_id=trace.trace_id,
                name=name,
                input=input_data,
                metadata=metadata or {},
            )
        except Exception as e:
            logger.error(f"Error creating span {name}: {e}")
            return None

    def create_generation(
        self,
        trace: Any,
        name: str,
        model: str,
        # Any JSON, such as a chat's messages, which the SDK sends as they are.
        input_data: Any | None = None,
        output: str | None = None,
        metadata: dict[str, Any] | None = None,
        usage: dict[str, Any] | None = None,
    ) -> Any:
        """
        Create a generation (LLM call) within a trace.

        :param trace: Parent trace object
        :param name: Name of the generation
        :param model: Model name
        :param input_data: Input/prompt data
        :param output: Generated output
        :param metadata: Additional metadata
        :param usage: Token usage information
        :returns: Generation object if successful, None otherwise
        """
        if not trace or not self.client:
            return None

        try:
            # Create a generation using v2 API
            return self.client.generation(
                trace_id=trace.trace_id,
                name=name,
                model=model,
                input=input_data,
                output=output,
                metadata=metadata or {},
                usage=usage,
            )
        except Exception as e:
            logger.error(f"Error creating generation {name}: {e}")
            return None

    # Not in the course, which records no event: a failed question's, at the error level (README.md).
    def create_event(self, trace: Any, name: str, level: str, status_message: str) -> Any:
        """
        Create an event within a trace.

        :param trace: Parent trace object
        :param name: Name of the event
        :param level: Langfuse's level (DEBUG, DEFAULT, WARNING, ERROR)
        :param status_message: Status message
        :returns: Event object if successful, None otherwise
        """
        if not trace or not self.client:
            return None

        try:
            return self.client.event(trace_id=trace.trace_id, name=name, level=level, status_message=status_message)
        except Exception as e:
            logger.error(f"Error creating event {name}: {e}")
            return None

    # The course's helpers that score a trace and end a span are left out, as nothing calls them (README.md).

    def update_span(
        self,
        span: Any,
        output: Any | None = None,
        metadata: dict[str, Any] | None = None,
        level: str | None = None,
        status_message: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        """
        Update a span with output or additional metadata.

        :param span: Span object to update
        :param output: Output data
        :param metadata: Additional metadata
        :param level: Log level (DEBUG, INFO, WARNING, ERROR)
        :param status_message: Status message
        :param usage: A generation's token usage, which the course's never records (README.md)
        """
        if not span:
            return

        try:
            # For v2 API, we can update spans with end_time and output
            if output is not None:
                # Update the span with output data
                span.update(output=output)
            if metadata:
                span.update(metadata=metadata)
            if level:
                span.update(level=level)
            if status_message:
                span.update(status_message=status_message)
            if usage:
                span.update(usage=usage)
        except Exception as e:
            logger.error(f"Error updating span: {e}")

    def flush(self) -> None:
        """Flush any pending traces."""
        if self.client:
            try:
                self.client.flush()
            except Exception as e:
                logger.error(f"Error flushing Langfuse: {e}")

    # The course never calls it, and never closes the SDK's HTTP client. The API calls it when it stops (README.md).
    def shutdown(self) -> None:
        """Shutdown the Langfuse client, once the traces still pending are sent, and close its HTTP client."""
        if self.client:
            try:
                self.client.flush()
                self.client.shutdown()
            except Exception as e:
                logger.error(f"Error shutting down Langfuse: {e}")
        if self._http_client:
            self._http_client.close()
