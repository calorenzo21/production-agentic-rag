# Langfuse SDK v5 and a v4 server for Week 7

The course's Week 7 moves the API to the Langfuse Python SDK v3, against the Langfuse v3 server that ADR 0007 already runs. But the SDK v3 is deprecated, and the v3 server gets security patches only until 31 January 2027, while the v4 server, generally available since 29 July 2026, gets them with no end date announced. The course's v3 tracing code cannot be kept anyway: its rewrite of the tracing client breaks Week 6's tracer, and its agent's spans call methods the client does not have, while ADR 0008's agent is traced as `/ask` is. So Week 7 moves Langfuse to the v4 server and the API to the SDK v5, the current major, as the course is a reference rather than a default (ADR 0010), and the README records both as Deviations.

A v4 server drops what the SDK v2 sends without an error, and the SDK v5 needs a v4 server. So the API first moves to the SDK v4, which writes to both servers, and then the server and the SDK v5 move together.

## Considered Options

- **The SDK v3, as in the course**: rejected because it is deprecated, ignores its flush settings for spans unless they come from the environment, and cannot read traces from a v4 server.
- **The SDK v4 against the v3 server**: rejected because the server loses its security patches weeks after this decision, and the SDK v4, a major behind, gets only critical fixes.
- **Upgrading the v3 server's data in place**: rejected because its migrations are irreversible, need ClickHouse upgraded first and have open bugs in their backfill, while the traces it holds are a developer's. The v4 server starts on new, empty volumes.
- **A floating `:4` tag**: rejected because Langfuse's `:3` tags once served a v4 build whose migrations destroyed data, and one v4 release was never published. The tags are exact, starting at `4.99.0`, and moved by hand.
- **Staying on the SDK v2**: rejected because a v4 server drops what it sends.

## Consequences

ClickHouse moves to 26.3, as the v4 server needs 25.12 or later, and Langfuse's Redis evicts nothing, as the v4 server requires. The v4 server answers 404 to `/api/public/traces`, so the smoke checks read observations and scores through its newer endpoints. The Week 6 traces held by the v3 server are not carried over.

The SDK v5 sends spans as compressed OpenTelemetry over `requests`, not through the HTTP client the SDK v2 took, and sends scores to their own endpoint, so the tests' fake Langfuse changes. A trace's session and settings are set as its root span starts, and the v4 server copies nothing from a trace to its spans, so every span of a question carries them. The `search_mode`, and whether the Answer came from the cache, are known later, so they are the root span's metadata rather than the trace's, and metadata reaches Langfuse encoded as JSON.
