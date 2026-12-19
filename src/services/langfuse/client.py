import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from langfuse import Langfuse, LangfuseEvent, LangfuseGeneration, LangfuseSpan, propagate_attributes
from langfuse.types import SpanLevel
from opentelemetry import context as otel_context
from opentelemetry.context import Context
from opentelemetry.sdk.trace import TracerProvider
from src.config import Settings

logger = logging.getLogger(__name__)


# Not in the course, whose SDK v3 sets a trace's session and metadata on the trace itself (README.md).
@dataclass(frozen=True)
class RequestTrace:
    """
    A question's trace: its root span, and the OpenTelemetry context the SDK's propagation of attributes built as the root
    span started, which holds the trace's session, metadata and tags, so that every span started in it carries them.
    """

    root: LangfuseSpan
    context: Context

    @property
    def id(self) -> str:
        """The trace's id, its root span's trace id, 32 hexadecimal characters, which /ask-agentic returns."""
        return self.root.trace_id


@contextmanager
def _in_context_of(trace: RequestTrace) -> Iterator[None]:
    """
    Within the trace's context, so that what starts there carries the trace's session, metadata and tags, wherever it
    starts, as in a stream, which runs once the context it was opened in is left.
    """
    token = otel_context.attach(trace.context)
    try:
        yield
    finally:
        otel_context.detach(token)


class LangfuseTracer:
    """Wrapper for Langfuse tracing client."""

    # Unlike the course's, it takes a transport, as the Jina and Ollama clients do, and gives the SDK an HTTP client built
    # on it, which the SDK's check of the keys sends through. The SDK sends spans as OpenTelemetry, through requests, to
    # Langfuse's OTLP endpoint, from a tracer provider of the tracer's own, so that it installs none for the whole process.
    # It passes the SDK the timeout, which the course's never does (README.md).
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        """
        :param settings: The application's settings, whose Langfuse settings the tracer reads
        :param transport: None reaches Langfuse's public API over the network. Tests pass a transport that fakes it.
        """
        self.settings = settings.langfuse
        self.client: Langfuse | None = None
        self._http_client: httpx.Client | None = None
        self._tracer_provider: TracerProvider | None = None

        if self.settings.enabled and self.settings.public_key and self.settings.secret_key:
            try:
                self._http_client = httpx.Client(transport=transport, timeout=self.settings.timeout)
                # Shut down with the tracer, rather than when the interpreter exits.
                self._tracer_provider = TracerProvider(shutdown_on_exit=False)
                self.client = Langfuse(
                    public_key=self.settings.public_key,
                    secret_key=self.settings.secret_key,
                    # host is deprecated.
                    base_url=self.settings.host,
                    flush_at=self.settings.flush_at,
                    flush_interval=self.settings.flush_interval,
                    timeout=self.settings.timeout,
                    httpx_client=self._http_client,
                    tracer_provider=self._tracer_provider,
                    debug=self.settings.debug,
                )
                logger.info(f"Langfuse tracing initialized (host: {self.settings.host})")
            except Exception as e:
                logger.error(f"Failed to initialize Langfuse: {e}")
                self.client = None
        else:
            logger.info("Langfuse tracing disabled or missing credentials")

    # Unlike the course's, the trace has no user, it has tags, and the agent's questions are traced by the same tracer,
    # where the course's agent calls methods the rewritten tracing client does not have (README.md).
    @contextmanager
    def trace_rag_request(
        self,
        query: str,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        name: str = "rag_request",
        tags: list[str] | None = None,
    ) -> Iterator[RequestTrace | None]:
        """
        Context manager for tracing a RAG request.

        :param query: The user's query
        :param session_id: Optional session identifier
        :param metadata: Additional metadata to attach to the trace, which every span of it carries
        :param name: The trace's name, its root span's: rag_request for /ask and /stream, agentic_rag_request for the agent
        :param tags: The trace's tags, which every span of it carries, such as the endpoint that answered the question
        :returns: Trace if Langfuse is enabled, None otherwise
        """
        if not self.client:
            yield None
            return

        # Unlike the course's, the trace is yielded outside the try, which catches the failures of its creation alone.
        # The course's catches any exception raised inside the traced request too, an HTTPException included, then
        # yields again, which Python turns into a RuntimeError, so the client gets a bare 500 (README.md).
        try:
            # The session, the metadata and the tags are set as the root span starts, within the SDK's propagation of
            # attributes, whose context every other span of the trace starts in, as Langfuse copies nothing from a trace
            # to its spans. No span is made current, as one held across a stream's yield logs a detach error (README.md).
            with propagate_attributes(session_id=session_id, metadata=metadata, tags=tags):
                root = self.client.start_observation(name=name, input={"query": query})
                trace: RequestTrace | None = RequestTrace(root=root, context=otel_context.get_current())
        except Exception as e:
            logger.error(f"Error creating Langfuse trace: {e}")
            trace = None
        yield trace

    def create_span(
        self,
        trace: RequestTrace | None,
        name: str,
        input_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LangfuseSpan | None:
        """
        Create a span within a trace.

        :param trace: Parent trace
        :param name: Name of the span
        :param input_data: Input data for the span
        :param metadata: Additional metadata
        :returns: Span object if successful, None otherwise
        """
        if not trace:
            return None

        try:
            with _in_context_of(trace):
                return trace.root.start_observation(name=name, as_type="span", input=input_data, metadata=metadata)
        except Exception as e:
            logger.error(f"Error creating span {name}: {e}")
            return None

    def create_generation(
        self,
        trace: RequestTrace | None,
        name: str,
        model: str,
        # Any JSON, such as a chat's messages, which the SDK sends as they are.
        input_data: Any | None = None,
        output: str | None = None,
        metadata: dict[str, Any] | None = None,
        usage: dict[str, int] | None = None,
    ) -> LangfuseGeneration | None:
        """
        Create a generation (LLM call) within a trace.

        :param trace: Parent trace
        :param name: Name of the generation
        :param model: Model name
        :param input_data: Input/prompt data
        :param output: Generated output
        :param metadata: Additional metadata
        :param usage: Token usage information
        :returns: Generation object if successful, None otherwise
        """
        if not trace:
            return None

        try:
            with _in_context_of(trace):
                return trace.root.start_observation(
                    name=name,
                    as_type="generation",
                    model=model,
                    input=input_data,
                    output=output,
                    metadata=metadata,
                    usage_details=usage,
                )
        except Exception as e:
            logger.error(f"Error creating generation {name}: {e}")
            return None

    # Not in the course, which records no event: a failed question's, at the error level, on the trace's root span, so
    # that it belongs to it (README.md).
    def create_event(self, trace: RequestTrace | None, name: str, level: SpanLevel, status_message: str) -> LangfuseEvent | None:
        """
        Create an event within a trace.

        :param trace: Parent trace
        :param name: Name of the event
        :param level: Langfuse's level (DEBUG, DEFAULT, WARNING, ERROR)
        :param status_message: Status message
        :returns: Event object if successful, None otherwise
        """
        if not trace:
            return None

        try:
            with _in_context_of(trace):
                return trace.root.create_event(name=name, level=level, status_message=status_message)
        except Exception as e:
            logger.error(f"Error creating event {name}: {e}")
            return None

    # The course's helpers that score a trace and end a span are left out, as nothing calls them (README.md).

    def update_span(
        self,
        span: LangfuseSpan | LangfuseGeneration | None,
        output: Any | None = None,
        metadata: dict[str, Any] | None = None,
        level: SpanLevel | None = None,
        status_message: str | None = None,
        usage: dict[str, int] | None = None,
    ) -> None:
        """
        Update a span with output or additional metadata, before it ends, as an update to a span that has ended does
        nothing.

        :param span: Span object to update
        :param output: Output data
        :param metadata: Additional metadata, added to the span's
        :param level: Langfuse's level (DEBUG, DEFAULT, WARNING, ERROR)
        :param status_message: Status message
        :param usage: A generation's token usage, which the course's never records (README.md)
        """
        if not span:
            return

        try:
            span.update(output=output, metadata=metadata, level=level, status_message=status_message, usage_details=usage)
        except Exception as e:
            logger.error(f"Error updating span: {e}")

    # Week 7's, which /feedback calls, through the SDK v5's create_score, where the course's calls score, which its SDK v3
    # does not have, so it records no score. The SDK queues the score, so it returns at once, sending nothing (README.md).
    def submit_feedback(
        self,
        trace_id: str,
        score: float,
        name: str = "user-feedback",
        comment: str | None = None,
    ) -> None:
        """
        Score a trace with a researcher's judgement. The SDK sends the score from its own thread, through the tracer's HTTP
        client, so nothing waits on Langfuse, nor learns whether it holds the trace.

        :param trace_id: The trace's id, as /ask-agentic returns it
        :param score: The score, from -1 to 1
        :param name: The score's name
        :param comment: The researcher's comment, if any
        """
        if not self.client:
            return

        try:
            self.client.create_score(trace_id=trace_id, name=name, value=score, comment=comment)
        except Exception as e:
            logger.error(f"Error submitting feedback: {e}")

    def flush(self) -> None:
        """Flush any pending traces."""
        if self.client:
            try:
                self.client.flush()
            except Exception as e:
                logger.error(f"Error flushing Langfuse: {e}")

    # The course never calls it, and never closes the SDK's HTTP client. The API calls it when it stops (README.md).
    def shutdown(self) -> None:
        """
        Shutdown the Langfuse client, once the spans still pending are sent, then its tracer provider, and close its HTTP
        client.
        """
        if self.client:
            try:
                # It flushes first.
                self.client.shutdown()
            except Exception as e:
                logger.error(f"Error shutting down Langfuse: {e}")
        if self._tracer_provider:
            try:
                self._tracer_provider.shutdown()
            except Exception as e:
                logger.error(f"Error shutting down the tracer provider: {e}")
        if self._http_client:
            self._http_client.close()
