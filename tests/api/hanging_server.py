"""
A server that hangs, at the network's edge, such as OpenSearch or Redis, for the API tests of what the API does while it
waits for one.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


class HangingServer:
    """
    A server at a host and port where it refuses every connection, as if it were down, until it hangs: it then accepts
    connections, but never answers a request.
    """

    def __init__(self, hostname: str | None, port: int | None) -> None:
        self._hostname = hostname
        self._port = port

    @asynccontextmanager
    async def hanging(self) -> AsyncIterator[asyncio.Event]:
        """
        Hang until the block ends, then drop every connection, and refuse new ones again, so that whatever waits for an
        answer fails at once. The event is set once the server is asked a request.
        """
        asked = asyncio.Event()
        connections: list[asyncio.StreamWriter] = []

        async def never_answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            connections.append(writer)
            try:
                await reader.readline()
                asked.set()
                # Until the connection is dropped, at either end.
                await reader.read()
            finally:
                # Also when the client gave up first, as a connection accepted after the block ended is dropped here alone.
                writer.close()

        server = await asyncio.start_server(never_answer, self._hostname, self._port)
        try:
            yield asked
        finally:
            server.close()
            for writer in connections:
                writer.close()
            # Until every connection is dropped.
            await server.wait_closed()
