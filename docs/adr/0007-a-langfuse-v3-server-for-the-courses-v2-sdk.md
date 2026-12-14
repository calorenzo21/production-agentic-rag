# A Langfuse v3 server for the course's v2 SDK

Week 6 of the course traces each question with the Langfuse Python SDK v2, sent to a `langfuse/langfuse:2` server, but Langfuse v2 has reached its end of life and gets no security patches, and Week 7 replaces both with v3. So this repository runs the Langfuse v3 server, with the services the course's Week 7 adds for it: a worker, ClickHouse, MinIO, and Langfuse's own Redis and PostgreSQL. The API keeps the course's Week 6 tracing code on the v2 SDK, which Langfuse supports in full against a v3 server. ADR 0002 makes the course's versions the default but keeps security even where it costs fidelity, so the README records this as a Deviation.

Like every service in this repository, Langfuse publishes on loopback only, its web on `127.0.0.1:3001` as in the course's Week 7, since the interface holds port 3000 (ADR 0005). `make setup` generates its secrets and the project's API keys, and Langfuse creates its organisation, project and admin at startup and refuses sign-up. MinIO runs from `cgr.dev/chainguard/minio`, which Langfuse's own Compose file uses, as `minio/minio` was archived in April 2026 and gets no updates.

## Considered Options

- **Langfuse v2, as the course's Week 6**: rejected because its server gets no security patches.
- **Langfuse v4, with the SDK v4 or later**: rejected for now because a v4 server rejects the SDK v2, so the course's Week 6 tracing code would be rewritten and Week 7's translated, although v4 is the only line patched after January 2027.
- **MinIO from `minio/minio`, as the course's Week 7**: rejected because the image is no longer maintained.

## Consequences

Week 6 brings Week 7's Langfuse services a Week early, six containers beside OpenSearch and Airflow, and Langfuse sizes its stack at 4 cores and 16 GiB on its own. The ClickHouse that the course's Week 6 adds and leaves unused is used. Traces hold each question with the Chunks of its prompt, and outlive the Conversation they belong to.

Langfuse v3 gets security patches until 31 January 2027, so Week 7 decides again: its course code moves to the SDK v3, which a v3 server supports, while a v4 server accepts it only as deprecated, with traces delayed by up to 15 minutes.
