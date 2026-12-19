"""
How a streamed Answer is sent, the same through /stream and /stream-agentic: as server-sent events, each one data line
that holds its JSON, then a blank line.
"""

import json
from collections.abc import AsyncGenerator
from typing import Any

from fastapi.responses import StreamingResponse

# What the trace of a stream the researcher leaves before its Answer is saved says.
RESEARCHER_DISCONNECTED = "The researcher disconnected before the Answer was done"


def event(data: dict[str, Any]) -> str:
    """A server-sent event that holds the data as JSON."""
    return f"data: {json.dumps(data)}\n\n"


def event_stream(events: AsyncGenerator[str, None]) -> StreamingResponse:
    """The response that streams the events."""
    # Declared as a stream of server-sent events, where the course's declares text/plain (README.md).
    return StreamingResponse(
        events, media_type="text/event-stream", headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )
