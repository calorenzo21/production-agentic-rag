"""Checks a running stack: `make start`, then `make smoke`.

These tests guard what the course does not give us: its services working together, and every
security Deviation. README.md lists them.
"""

import json
import os
import re
import ssl
import subprocess
import time
import tomllib
from collections.abc import Iterator
from pathlib import Path

import httpx
import psycopg2
import pytest
from dotenv import dotenv_values
from redis import AuthenticationError, Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

REPOSITORY = Path(__file__).parents[2]
ENV = dotenv_values(REPOSITORY / ".env")
TEST_SETTINGS = dotenv_values(REPOSITORY / ".env.test")
OPENSEARCH_URL = "https://localhost:9200"
CERTIFICATE_AUTHORITY = ssl.create_default_context(cafile=REPOSITORY / "secrets/opensearch/ca.crt")
APP_LOGIN = ("rag_app", ENV["OPENSEARCH_APP_PASSWORD"])


def compose(*arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    # pytest loads .env.test into the environment, where it takes precedence over .env for Compose too, so Redis's
    # password and Langfuse's keys, which it empties, would fail compose.yml's check that they are set. Compose runs
    # without every setting .env.test lists, even one the shell sets, so that it reads them from the stack's .env.
    without_test_settings = {name: value for name, value in os.environ.items() if name not in TEST_SETTINGS}
    return subprocess.run(
        ["docker", "compose", *arguments],
        cwd=REPOSITORY,
        env=without_test_settings,
        check=check,
        capture_output=True,
        text=True,
    )


def services() -> dict[str, dict]:
    output = compose("ps", "--all", "--format", "json").stdout
    return {service["Service"]: service for service in map(json.loads, output.splitlines())}


def superuser_sql(database: str, sql: str) -> str:
    """Run SQL as the superuser, over the socket inside the container."""
    return compose("exec", "-T", "postgres", "psql", "-U", "postgres", "-d", database, "-tAc", sql).stdout.strip()


def connect(user: str, password: str, database: str) -> None:
    """Log in from outside the container: PostgreSQL trusts loopback connections from inside it."""
    psycopg2.connect(host="localhost", port=5432, user=user, password=password, dbname=database).close()


# Langfuse's v4 server and the services the course's Week 7 adds for its v3 server (ADRs 0007 and 0009).
LANGFUSE_SERVICES = {"langfuse", "langfuse-worker", "clickhouse", "langfuse-postgres", "langfuse-redis", "langfuse-minio"}


def test_every_service_is_healthy() -> None:
    state = services()

    assert state.keys() == {
        "migrate",
        "api",
        "redis",
        "opensearch",
        "opensearch-dashboards",
        "airflow",
        "postgres",
        *LANGFUSE_SERVICES,
    }
    assert state.pop("migrate")["ExitCode"] == 0
    for name, service in state.items():
        assert service["Health"] == "healthy", name


def test_ports_are_published_on_loopback_only() -> None:
    published = [port for service in services().values() for port in service["Publishers"] if port["PublishedPort"]]

    assert published
    assert {port["URL"] for port in published} == {"127.0.0.1"}


def test_langfuse_publishes_its_web_worker_and_object_storage_alone() -> None:
    state = services()

    published = {
        (name, port["URL"], port["PublishedPort"])
        for name in LANGFUSE_SERVICES
        for port in state[name]["Publishers"]
        if port["PublishedPort"]
    }

    # Its web on 3001, as in the course's Week 7, since the interface holds 3000, and its object storage where the
    # browser uploads media.
    assert published == {
        ("langfuse", "127.0.0.1", 3001),
        ("langfuse-worker", "127.0.0.1", 3030),
        ("langfuse-minio", "127.0.0.1", 9090),
    }


def test_the_api_reaches_the_database_opensearch_redis_langfuse_and_native_ollama() -> None:
    response = httpx.get("http://localhost:8000/api/v1/health", timeout=10)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok", body
    assert body["services"]["database"]["status"] == "healthy"
    # OpenSearch only answers over TLS, to a user with a password, so this proves the API connects over TLS as rag_app.
    assert body["services"]["opensearch"]["status"] == "healthy"
    # Redis only answers a client that sends its password, so this proves the API sends the generated one.
    assert body["services"]["redis"]["status"] == "healthy"
    # Langfuse refuses any keys but its project's, so this proves the API sends the generated ones, which it was set up with.
    assert body["services"]["langfuse"]["status"] == "healthy"
    assert body["services"]["ollama"]["status"] == "healthy"


def test_the_api_reports_the_papers_and_chunks_the_index_holds() -> None:
    opensearch = settings_in("api", "OPENSEARCH__")
    chunk_index = f"{opensearch['OPENSEARCH__INDEX_NAME']}-{opensearch['OPENSEARCH__CHUNK_INDEX_SUFFIX']}"
    # Exact below its precision threshold, 40,000 at most, which the Papers the stack holds stay far below. The health
    # check counts them exactly however many there are.
    distinct_arxiv_ids = {"papers": {"cardinality": {"field": "arxiv_id", "precision_threshold": 40_000}}}
    with httpx.Client(base_url=OPENSEARCH_URL, auth=APP_LOGIN, verify=CERTIFICATE_AUTHORITY) as client:
        chunk_count = client.get(f"/{chunk_index}/_count").json()["count"]
        search = client.post(f"/{chunk_index}/_search", json={"size": 0, "aggs": distinct_arxiv_ids})
    paper_count = search.json()["aggregations"]["papers"]["value"]

    response = httpx.get("http://localhost:8000/api/v1/health", timeout=10)

    # Each of the chunk index's documents is a Chunk, and each distinct arXiv ID its Chunks hold a Paper.
    assert response.json()["services"]["opensearch"] == {
        "status": "healthy",
        "message": f"Index '{chunk_index}' with {paper_count} Papers and {chunk_count} Chunks",
    }


def test_a_real_search_answers_by_words_and_meaning_with_papers_rag_db_holds() -> None:
    response = httpx.post("http://localhost:8000/api/v1/hybrid-search/", json={"query": "language models"}, timeout=10)

    # The API reaches OpenSearch over TLS as rag_app, and OpenSearch takes its query over the chunk index's mapping.
    assert response.status_code == 200, response.text
    found = response.json()
    # Not by words alone, which the API falls back to when Jina fails, so the API's Jina key embedded the query, and
    # OpenSearch fused the two halves with the RRF pipeline, which the API created as rag_app.
    assert found["search_mode"] == "hybrid"
    held = set(superuser_sql("rag_db", "SELECT arxiv_id FROM papers").splitlines())
    assert {hit["arxiv_id"] for hit in found["hits"]} <= held


def ollama_model() -> str:
    """
    The API's OLLAMA_MODEL, named as Ollama lists it: with :latest when it has no tag. A setting missing or empty in .env
    takes compose.yml's default, which .env.example gives.
    """
    model = ENV.get("OLLAMA_MODEL") or dotenv_values(REPOSITORY / ".env.example")["OLLAMA_MODEL"]
    assert model, "OLLAMA_MODEL is missing from .env.example"
    return model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"


def ask(question: dict[str, str]) -> httpx.Response:
    """Ask the API a question through /ask, as long as it waits for Ollama, OLLAMA_TIMEOUT by default."""
    return httpx.post("http://localhost:8000/api/v1/ask", json=question, timeout=300)


CONVERSATIONS = "http://localhost:8000/api/v1/conversations"


@pytest.fixture(scope="module")
def conversations_started() -> Iterator[set[str]]:
    """
    The ids of the Conversations the checks start, which the API deletes once they are done, whether or not they pass, so
    that the smoke leaves none of them in rag_db, which it checks, nor their first Answers in the cache, so that the next
    smoke gets its real question's Answer written anew.
    """
    started: set[str] = set()
    yield started
    # For each, what deleting it answers, then what opening it answers.
    statuses: dict[str, tuple[int, int]] = {}
    for conversation_id in started:
        conversation = f"{CONVERSATIONS}/{conversation_id}"
        deleted = httpx.delete(conversation, timeout=10)
        statuses[conversation_id] = (deleted.status_code, httpx.get(conversation, timeout=10).status_code)
    # Each deleted, then gone.
    assert statuses == dict.fromkeys(started, (204, 404))


@pytest.fixture(scope="module")
def real_answer(conversations_started: set[str]) -> dict:
    """
    A real question's Answer, from the native Ollama, with OLLAMA_MODEL, which may load the model first. Its Conversation
    is deleted once the checks are done.
    """
    response = ask({"query": "What can language models do?"})

    assert response.status_code == 200, response.text
    answer: dict = response.json()
    conversations_started.add(answer["conversation_id"])
    return answer


def test_a_real_question_gets_an_answer_from_native_ollama_with_ollama_model_and_papers_rag_db_holds_as_sources(
    real_answer: dict,
) -> None:
    model = ollama_model()

    assert real_answer["answer"]
    # Each Source with the PDF link of the Version rag_db holds.
    held = set(superuser_sql("rag_db", "SELECT arxiv_id, pdf_url FROM papers").splitlines())
    sources = {f"{source['arxiv_id']}|{source['pdf_url']}" for source in real_answer["sources"]}
    assert sources, real_answer
    assert sources <= held
    # The native Ollama keeps the model that wrote the Answer loaded for a while, 5 minutes by default.
    loaded = httpx.get("http://localhost:11434/api/ps", timeout=10).json()["models"]
    assert model in {loaded_model["name"] for loaded_model in loaded}


def test_the_real_questions_answer_is_saved_with_how_many_chunks_it_used_and_its_search_mode(real_answer: dict) -> None:
    # Its Conversation's first Answer, as the follow-up's checks add another.
    saved, *_ = httpx.get(f"{CONVERSATIONS}/{real_answer['conversation_id']}", timeout=10).json()["answers"]

    # With how many Chunks it used, which the migration added to the real PostgreSQL, so that a reopened Conversation shows
    # them in the interface, as it shows its Search mode.
    assert real_answer["chunks_used"] > 0, real_answer
    assert (saved["chunks_used"], saved["search_mode"]) == (real_answer["chunks_used"], real_answer["search_mode"])


def stream(question: dict[str, str]) -> list[dict]:
    """
    Ask the API a question through /stream, as long as it waits for Ollama, OLLAMA_TIMEOUT by default, and return its
    events, each the JSON its data holds, in the order they came.
    """
    response = httpx.post("http://localhost:8000/api/v1/stream", json=question, timeout=300)

    assert response.status_code == 200, response.text
    return [json.loads(event.removeprefix("data: ")) for event in response.text.split("\n\n") if event]


FOLLOW_UP = "What are their limitations?"


@pytest.fixture(scope="module")
def streamed_follow_up(real_answer: dict, conversations_started: set[str]) -> list[dict]:
    """
    The events of a follow-up in the real question's Conversation, through /stream, the interface's endpoint, so that
    each endpoint answers a real question against the native Ollama, as the real question goes through /ask.
    """
    sent = stream({"query": FOLLOW_UP, "conversation_id": real_answer["conversation_id"]})

    # Deleted too, should the follow-up have started a Conversation of its own.
    conversations_started.add(sent[0]["conversation_id"])
    return sent


def test_a_follow_up_in_the_real_questions_conversation_gets_an_answer_and_a_search_query_of_its_own(
    real_answer: dict, streamed_follow_up: list[dict]
) -> None:
    first, last = streamed_follow_up[0], streamed_follow_up[-1]
    assert first["conversation_id"] == real_answer["conversation_id"]
    assert (last.get("done"), bool(last.get("answer"))) == (True, True), last
    # The standalone question the model rewrote it into, as its words name nothing to search for.
    assert first["search_query"] not in {FOLLOW_UP, real_answer["search_query"]}, first


@pytest.fixture(scope="module")
def answer_again(real_answer: dict, conversations_started: set[str]) -> dict:
    """The real question's Answer when it is asked again, through /ask. Its Conversation is deleted once the checks are done."""
    # Cached only when searched by words and meaning, as asked, so Jina embedded the question.
    assert real_answer["search_mode"] == "hybrid", real_answer

    response = ask({"query": real_answer["query"]})

    assert response.status_code == 200, response.text
    again: dict = response.json()
    conversations_started.add(again["conversation_id"])
    return again


def test_the_real_question_asked_again_gets_its_answer_word_for_word_from_the_cache_in_a_new_conversation(
    real_answer: dict, answer_again: dict
) -> None:
    assert answer_again["conversation_id"] != real_answer["conversation_id"]
    # Word for word, with its Sources, which the native Ollama, at the course's temperature, would not write twice.
    assert {**answer_again, "conversation_id": None} == {**real_answer, "conversation_id": None}


def observations(**filters: str | bool) -> list[dict]:
    """
    The observations Langfuse holds that match the filters, with their input, output, metadata, model, usage and their
    trace's tags, read with the project's keys through the v4 server's observations' endpoint, as it answers 404 to
    /api/public/traces, following its cursor through every page, any of which may be empty while a cursor follows.
    """
    keys = (ENV["LANGFUSE__PUBLIC_KEY"], ENV["LANGFUSE__SECRET_KEY"])
    query: dict[str, str | bool | int] = {
        "fields": "core,basic,io,metadata,model,usage,trace_context",
        "limit": 100,
        **filters,
    }
    found: list[dict] = []
    with httpx.Client(base_url=LANGFUSE_URL, auth=keys, timeout=10) as langfuse:
        while True:
            page = langfuse.get("/api/public/v2/observations", params=query)
            assert page.status_code == 200, page.text
            found += page.json()["data"]
            cursor = page.json()["meta"].get("cursor")
            if not cursor:
                return found
            query["cursor"] = cursor


def root_of(trace: list[dict]) -> dict:
    """The trace's root span, the one of its observations without a parent, which holds its session and its output."""
    [root] = [observation for observation in trace if observation["parentObservationId"] is None]
    return root


def tags_of(trace: list[dict]) -> set[tuple[str, ...]]:
    """The tags the observations of the trace carry, each observation's together, its root's included."""
    return {tuple(observation["tags"]) for observation in trace}


def traced_question(answer: dict) -> list[dict] | None:
    """
    The observations of the trace of the question that got the Answer, read by its trace id, once Langfuse holds its root
    span, in its Conversation's session, which ends with the question as its input and its metadata saying whether it was
    a hit. None until then. The v4 server returns each input and output as the text the SDK sent, JSON for a dictionary.
    """
    for root in observations(sessionId=answer["conversation_id"], isRootObservation=True):
        if json.loads(root["input"]) == {"query": answer["query"]} and "cache_hit" in (root["metadata"] or {}):
            return observations(traceId=root["traceId"])
    return None


def traced_questions(*answers: dict) -> list[list[dict]]:
    """The traces of the questions that got the Answers, as traced_question reads them, once Langfuse holds them all."""
    # The API's SDK sends them within a second, and Langfuse's worker writes them within seconds more.
    for _ in range(30):
        traces = [traced_question(answer) for answer in answers]
        if all(traces):
            return [trace for trace in traces if trace]
        time.sleep(2)

    missing = [answer["conversation_id"] for answer, trace in zip(answers, traces, strict=True) if not trace]
    raise AssertionError(f"No trace of the questions in Conversations {missing}")


def test_the_real_question_and_its_hit_are_traced_in_langfuse_each_in_its_conversations_session(
    real_answer: dict, answer_again: dict
) -> None:
    written, hit = traced_questions(real_answer, answer_again)

    written_root, hit_root = root_of(written), root_of(hit)
    # Whether the Answer came from the cache, with the Answer, on the trace's root span, which carries its session and no
    # user, which the v4 server reports as an empty one.
    assert (written_root["sessionId"], written_root["userId"], written_root["metadata"]["cache_hit"]) == (
        real_answer["conversation_id"],
        "",
        False,
    )
    assert (hit_root["sessionId"], hit_root["metadata"]["cache_hit"], json.loads(hit_root["output"])["answer"]) == (
        answer_again["conversation_id"],
        True,
        real_answer["answer"],
    )
    # Each tagged on every observation with the endpoint that answered it, so that /ask's traces can be told from /stream's.
    assert (tags_of(written), tags_of(hit)) == ({("ask",)}, {("ask",)})
    # Langfuse read the tokens the native Ollama counted for the Answer, which the API sends as the SDK's usage details.
    [generation] = [observation for observation in written if observation["name"] == "llm_generation"]
    assert generation["usageDetails"]["input"] > 0, generation
    assert generation["usageDetails"]["output"] > 0, generation


@pytest.fixture(scope="module")
def streamed_again(real_answer: dict, conversations_started: set[str]) -> list[dict]:
    """
    The events of the real question when it is asked again, through /stream. Its Conversation is deleted once the checks
    are done.
    """
    # Cached only when searched by words and meaning, as asked, so Jina embedded the question.
    assert real_answer["search_mode"] == "hybrid", real_answer

    sent = stream({"query": real_answer["query"]})

    conversations_started.add(sent[0]["conversation_id"])
    return sent


def test_the_real_question_asked_again_through_stream_gets_its_answer_from_the_cache_in_one_piece(
    real_answer: dict, streamed_again: list[dict]
) -> None:
    first, *pieces, last = streamed_again

    assert first["conversation_id"] != real_answer["conversation_id"]
    assert {**first, "conversation_id": None} == {
        "sources": real_answer["sources"],
        "chunks_used": real_answer["chunks_used"],
        "search_mode": real_answer["search_mode"],
        "search_query": real_answer["search_query"],
        "conversation_id": None,
    }
    # Whole, in one piece, where the native Ollama streams an Answer in many.
    assert (pieces, last) == ([{"chunk": real_answer["answer"]}], {"answer": real_answer["answer"], "done": True})


def test_the_real_follow_up_and_hit_through_stream_are_traced_in_langfuse_each_in_its_conversations_session(
    real_answer: dict, streamed_follow_up: list[dict], streamed_again: list[dict]
) -> None:
    follow_up, hit = traced_questions(
        {"conversation_id": real_answer["conversation_id"], "query": FOLLOW_UP},
        {"conversation_id": streamed_again[0]["conversation_id"], "query": real_answer["query"]},
    )

    follow_up_root, hit_root = root_of(follow_up), root_of(hit)
    assert (
        follow_up_root["metadata"]["cache_hit"],
        hit_root["metadata"]["cache_hit"],
        json.loads(hit_root["output"])["answer"],
    ) == (False, True, real_answer["answer"])
    assert (tags_of(follow_up), tags_of(hit)) == ({("stream",)}, {("stream",)})
    # With the text streamed, and the tokens the native Ollama counted, which the last piece of its stream carries.
    [generation] = [observation for observation in follow_up if observation["name"] == "llm_generation"]
    assert generation["output"] == streamed_follow_up[-1]["answer"], generation
    assert generation["usageDetails"]["input"] > 0, generation
    assert generation["usageDetails"]["output"] > 0, generation


def test_the_api_names_ollama_model_as_the_default_among_the_models_native_ollama_has_that_can_write_an_answer() -> None:
    model = ollama_model()

    response = httpx.get("http://localhost:8000/api/v1/models", timeout=10)

    assert response.status_code == 200, response.text
    models = response.json()
    assert models["default"] == model
    # Ollama has it, as the maintainer pulled it, and it can write an Answer.
    assert model in models["models"], models


def ask_the_agent(question: str, conversations_started: set[str]) -> dict:
    """
    The agent's Answer to a real question, through /ask-agentic, from the native Ollama with OLLAMA_MODEL, as long as its
    five generations at most may wait for Ollama, OLLAMA_TIMEOUT each by default. Its Conversation is deleted once the
    checks are done.
    """
    response = httpx.post("http://localhost:8000/api/v1/ask-agentic", json={"query": question}, timeout=5 * 300)

    assert response.status_code == 200, response.text
    answer: dict = response.json()
    conversations_started.add(answer["conversation_id"])
    return answer


def oldest_paper() -> tuple[str, str]:
    """The arXiv ID and the title of the Paper rag_db has held longest, which later Ingestions leave as it is."""
    oldest = superuser_sql("rag_db", "SELECT arxiv_id || '|' || title FROM papers ORDER BY published_date, arxiv_id LIMIT 1")
    arxiv_id, title = oldest.split("|", 1)
    return arxiv_id, title


@pytest.fixture(scope="module")
def agents_answer(conversations_started: set[str]) -> dict:
    """
    The agent's Answer to a real question plainly in scope, about the Paper rag_db has held longest, as the model judges
    the Chunks a question as broad as /ask's finds unsuitable, and the Answer then hangs on the Rephrased question it
    writes. Its Conversation is deleted once the checks are done.
    """
    _, title = oldest_paper()
    return ask_the_agent(f"What does the paper '{title}' propose?", conversations_started)


def test_a_real_question_plainly_in_scope_gets_the_agents_answer_with_papers_rag_db_holds_as_sources_saved_with_its_steps(
    agents_answer: dict,
) -> None:
    arxiv_id, _ = oldest_paper()
    answer = agents_answer

    assert answer["answer"], answer
    # Each Source with the PDF link of the Version rag_db holds, the Paper asked about among them.
    held = set(superuser_sql("rag_db", "SELECT arxiv_id, pdf_url FROM papers").splitlines())
    sources = {f"{source['arxiv_id']}|{source['pdf_url']}" for source in answer["sources"]}
    assert arxiv_id in {source["arxiv_id"] for source in answer["sources"]}, answer
    assert sources <= held
    assert answer["reasoning_steps"][0]["in_scope"] is True, answer
    # Saved, with whether the agent wrote it and its steps, which the migration added to the real PostgreSQL.
    [saved] = httpx.get(f"{CONVERSATIONS}/{answer['conversation_id']}", timeout=10).json()["answers"]
    assert (saved["agentic"], saved["reasoning_steps"]) == (True, answer["reasoning_steps"])


def traced_by_id(trace_id: str, *names: str) -> list[dict]:
    """
    The observations of the trace of that id, read by it, once Langfuse holds its root span, which ends last, and an
    observation of each name.
    """
    # The API's SDK sends them within a second, and Langfuse's worker writes them within seconds more.
    for _ in range(30):
        trace = observations(traceId=trace_id)
        if {"agentic_rag_request", *names} <= {observation["name"] for observation in trace}:
            return trace
        time.sleep(2)

    raise AssertionError(f"No trace {trace_id} with {names}: {[observation['name'] for observation in trace]}")


def test_the_agents_real_question_is_traced_in_langfuse_with_its_generations_under_the_trace_id_it_returned(
    agents_answer: dict,
) -> None:
    # Of 32 hexadecimal characters, the root span's trace id.
    assert re.fullmatch(r"[0-9a-f]{32}", agents_answer["trace_id"] or ""), agents_answer

    trace = traced_by_id(agents_answer["trace_id"], "guardrail_validation", "document_grading", "llm_generation")

    root = root_of(trace)
    assert (root["name"], root["sessionId"], json.loads(root["output"])["answer"], tags_of(trace)) == (
        "agentic_rag_request",
        agents_answer["conversation_id"],
        agents_answer["answer"],
        {("ask-agentic",)},
    )
    # Langfuse read the tokens the native Ollama counted for the scope judgement, each judgement of the Chunks and the
    # Answer, which the API sends as the SDK's usage details.
    generations = [
        observation
        for observation in trace
        if observation["name"] in {"guardrail_validation", "document_grading", "llm_generation"}
    ]
    assert all(generation["usageDetails"]["input"] > 0 for generation in generations), generations
    assert all(generation["usageDetails"]["output"] > 0 for generation in generations), generations
    # The scope judgement's output, with its score, as the response's first step holds it.
    [scope] = [observation for observation in trace if observation["name"] == "guardrail_validation"]
    assert json.loads(scope["output"])["score"] == agents_answer["reasoning_steps"][0]["score"], scope


def scores_of(trace_id: str) -> list[dict]:
    """
    The scores Langfuse holds for the trace of that id, with their comments, read with the project's keys through the v4
    server's scores' endpoint, /api/public/v3/scores, as it answers 404 to reading /api/public/scores.
    """
    keys = (ENV["LANGFUSE__PUBLIC_KEY"], ENV["LANGFUSE__SECRET_KEY"])
    query = {"traceId": trace_id, "fields": "details", "limit": 100}
    response = httpx.get(f"{LANGFUSE_URL}/api/public/v3/scores", params=query, auth=keys, timeout=10)
    assert response.status_code == 200, response.text
    scores: list[dict] = response.json()["data"]
    return scores


def test_a_score_sent_through_feedback_for_the_agents_real_question_reaches_langfuse_on_its_trace(
    agents_answer: dict,
) -> None:
    feedback = {"trace_id": agents_answer["trace_id"], "score": 1, "comment": "Sent by make smoke."}

    response = httpx.post("http://localhost:8000/api/v1/feedback", json=feedback, timeout=10)

    assert (response.status_code, response.json()) == (200, {"success": True, "message": "Feedback recorded successfully"})
    # The API's SDK sends it within a second, and Langfuse's worker writes it within seconds more.
    for _ in range(30):
        scores = scores_of(agents_answer["trace_id"])
        if scores:
            break
        time.sleep(2)
    assert [(score["name"], score["value"], score["comment"]) for score in scores] == [
        ("user-feedback", 1, "Sent by make smoke.")
    ]


def test_a_real_question_plainly_out_of_scope_is_refused_by_the_agent_without_a_search_or_sources(
    conversations_started: set[str],
) -> None:
    # Scored 40 by llama3.2:1b, where questions such as how long to knead bread score 59, just below the threshold.
    answer = ask_the_agent("What is a good recipe for chocolate chip cookies?", conversations_started)

    assert answer["answer"].startswith("I apologize, but I can only help with questions about academic research papers"), answer
    assert (answer["sources"], answer["search_mode"], answer["retrieval_attempts"]) == ([], None, 0), answer
    assert [step["step"] for step in answer["reasoning_steps"]] == ["scope"], answer


@pytest.fixture(scope="module")
def agents_stream(conversations_started: set[str]) -> list[dict]:
    """
    The events of agents_answer's question, through /stream-agentic, the interface's endpoint with the agent on, from the
    native Ollama with OLLAMA_MODEL, as long as its five generations at most may wait for Ollama, OLLAMA_TIMEOUT each by
    default, each the JSON its data holds, in the order they came. Its Conversation is deleted once the checks are done.
    """
    _, title = oldest_paper()
    question = {"query": f"What does the paper '{title}' propose?"}
    response = httpx.post("http://localhost:8000/api/v1/stream-agentic", json=question, timeout=5 * 300)

    assert response.status_code == 200, response.text
    sent = [json.loads(event.removeprefix("data: ")) for event in response.text.split("\n\n") if event]
    conversations_started.update(event["conversation_id"] for event in sent if "conversation_id" in event)
    return sent


def test_a_real_question_streamed_by_the_agent_sends_its_steps_then_streams_events_ending_with_the_final_one(
    agents_stream: list[dict],
) -> None:
    steps = [event for event in agents_stream if "step" in event]
    first, *pieces, final = agents_stream[len(steps) :]

    # Each step before /stream's events, the scope judgement first.
    assert agents_stream[: len(steps)] == steps
    assert steps[0]["step"] == "scope", agents_stream
    assert {"sources", "chunks_used", "search_mode", "search_query", "conversation_id", "trace_id"} <= first.keys(), first
    assert pieces, agents_stream
    assert all(piece.keys() == {"chunk"} for piece in pieces), pieces
    assert (final.get("done"), final.get("answer")) == (True, "".join(piece["chunk"] for piece in pieces)), final
    # Saved, with the steps it sent.
    [saved] = httpx.get(f"{CONVERSATIONS}/{first['conversation_id']}", timeout=10).json()["answers"]
    assert (saved["agentic"], saved["reasoning_steps"]) == (True, steps)


def test_the_agents_real_streamed_question_is_traced_in_langfuse_under_the_trace_id_its_first_event_carried(
    agents_stream: list[dict],
) -> None:
    [first] = [event for event in agents_stream if "sources" in event]
    assert re.fullmatch(r"[0-9a-f]{32}", first["trace_id"] or ""), first

    trace = traced_by_id(first["trace_id"], "guardrail_validation", "answer_save")

    root = root_of(trace)
    assert (root["name"], root["sessionId"], json.loads(root["output"])["answer"], tags_of(trace)) == (
        "agentic_rag_request",
        first["conversation_id"],
        agents_stream[-1]["answer"],
        {("stream-agentic",)},
    )


def test_the_api_lists_the_papers_rag_db_holds() -> None:
    response = httpx.get("http://localhost:8000/api/v1/papers/", params={"limit": 100}, timeout=10)

    assert response.status_code == 200, response.text
    held = set(superuser_sql("rag_db", "SELECT arxiv_id FROM papers").splitlines())
    listed = response.json()
    assert listed["total"] == len(held)
    assert len(listed["papers"]) == min(len(held), 100)
    assert {paper["arxiv_id"] for paper in listed["papers"]} <= held


def test_the_api_does_not_run_as_root() -> None:
    assert compose("exec", "-T", "api", "id", "-u").stdout.strip() != "0"


def test_migrations_create_the_schema_the_models_expect() -> None:
    assert superuser_sql("rag_db", "SELECT to_regclass('public.papers')") == "papers"
    drift = compose("exec", "-T", "api", "alembic", "check", check=False)
    assert drift.returncode == 0, drift.stdout + drift.stderr


def test_the_course_database_password_is_rejected() -> None:
    with pytest.raises(psycopg2.OperationalError, match="password authentication failed"):
        connect("rag_user", "rag_password", "rag_db")
    connect("rag_user", ENV["RAG_DB_PASSWORD"], "rag_db")


def test_the_application_user_is_not_a_superuser() -> None:
    assert superuser_sql("rag_db", "SELECT rolsuper FROM pg_roles WHERE rolname = 'rag_user'") == "f"


def test_airflow_metadata_lives_in_its_own_database() -> None:
    assert superuser_sql("airflow", "SELECT to_regclass('public.dag')") == "dag"
    assert superuser_sql("rag_db", "SELECT to_regclass('public.dag')") == ""


@pytest.mark.parametrize(
    ("user", "password", "database"),
    [("airflow", ENV["AIRFLOW_DB_PASSWORD"], "rag_db"), ("rag_user", ENV["RAG_DB_PASSWORD"], "airflow")],
)
def test_database_users_cannot_cross_into_each_others_data(user: str, password: str, database: str) -> None:
    with pytest.raises(psycopg2.OperationalError, match="permission denied for database"):
        connect(user, password, database)


def test_airflow_tasks_can_use_the_application_database_code() -> None:
    code = "from src.db.factory import make_database; from src.models import Paper; make_database()"

    attempt = compose("exec", "-T", "airflow", "python", "-c", code, check=False)

    assert attempt.returncode == 0, attempt.stderr


def installed_version(service: str, package: str) -> str | None:
    """The version of a package installed in a service's container, or None if it is not installed."""
    code = (
        "import importlib.metadata as metadata, sys\n"
        "try: print(metadata.version(sys.argv[1]))\n"
        "except metadata.PackageNotFoundError: pass"
    )
    return compose("exec", "-T", service, "python", "-c", code, package).stdout.strip() or None


@pytest.mark.parametrize("package", ["sqlalchemy", "pydantic"])
def test_airflow_and_the_api_share_the_version_of(package: str) -> None:
    versions = {service: installed_version(service, package) for service in ("airflow", "api")}

    assert versions["airflow"] is not None
    assert versions["airflow"] == versions["api"], versions


def locked_version(package: str) -> str | None:
    lock = tomllib.loads((REPOSITORY / "uv.lock").read_text())
    return next((entry["version"] for entry in lock["package"] if entry["name"] == package), None)


@pytest.mark.parametrize("package", ["docling", "opensearch-py", "httpx"])
def test_airflow_runs_the_locked_version_of(package: str) -> None:
    version = installed_version("airflow", package)

    assert version is not None
    assert version == locked_version(package)


def can_import(service: str, module: str) -> bool:
    # Checks the import, not the distribution: the `docling` distribution only depends on `docling-slim`, which has the code.
    code = "import importlib.util, sys; print(importlib.util.find_spec(sys.argv[1]) is not None)"
    return compose("exec", "-T", service, "python", "-c", code, module).stdout.strip() == "True"


def test_the_api_image_has_no_docling() -> None:
    assert not can_import("api", "docling")


def test_airflow_imports_every_dag() -> None:
    # --local parses the DAGs now instead of reading what the DAG processor last recorded. The bundle puts the DAGs
    # folder on the path, as the DAG processor does.
    errors = compose(
        "exec", "-T", "airflow", "airflow", "dags", "list-import-errors", "--local", "--bundle-name", "dags-folder", check=False
    )

    assert errors.returncode == 0, errors.stdout + errors.stderr


def environment(container: str) -> dict[str, str]:
    """The environment a container was created with, which every process in it receives.

    docker inspect reads it from outside, so it also covers the containers without Python, and migrate's, which has exited.
    It holds secrets, which a failed assertion on it would print.
    """
    inspected = subprocess.run(
        ["docker", "inspect", "--format", "{{json .Config.Env}}", container], check=True, capture_output=True, text=True
    )
    return dict(variable.split("=", 1) for variable in json.loads(inspected.stdout))


def settings_in(service: str, prefix: str) -> dict[str, str]:
    return {name: value for name, value in environment(services()[service]["ID"]).items() if name.startswith(prefix)}


@pytest.mark.parametrize("prefix", ["ARXIV__", "PDF_PARSER__"])
def test_airflow_alone_receives_the_ingestion_settings_from_env(prefix: str) -> None:
    # A setting missing or empty in .env takes compose.yml's default, which is the value .env.example gives it.
    example = dotenv_values(REPOSITORY / ".env.example")
    expected = {name: ENV.get(name) or value for name, value in example.items() if name.startswith(prefix)}

    assert expected
    assert settings_in("airflow", prefix) == expected
    assert settings_in("api", prefix) == {}


def test_the_api_and_airflow_alone_receive_the_opensearch_settings() -> None:
    expected = {name for name in dotenv_values(REPOSITORY / ".env.example") if name.startswith("OPENSEARCH__")}

    assert expected
    for name, service in services().items():
        received = {variable for variable in environment(service["ID"]) if variable.startswith("OPENSEARCH__")}
        assert received == (expected if name in {"api", "airflow"} else set()), name


# The indexing's settings that hold no secret: the chunker's, and the chunk index's and its vectors'.
INDEXING_SETTINGS = (
    "CHUNKING__",
    "OPENSEARCH__CHUNK_INDEX_SUFFIX",
    "OPENSEARCH__VECTOR_DIMENSION",
    "OPENSEARCH__VECTOR_SPACE_TYPE",
)


def test_the_api_and_airflow_alone_receive_the_indexing_settings_from_env() -> None:
    # A setting missing or empty in .env takes compose.yml's default, which is the value .env.example gives it.
    example = dotenv_values(REPOSITORY / ".env.example")
    expected = {name: ENV.get(name) or value for name, value in example.items() if name.startswith(INDEXING_SETTINGS)}

    assert len(expected) == 7
    for name, service in services().items():
        received = {
            variable: value for variable, value in environment(service["ID"]).items() if variable.startswith(INDEXING_SETTINGS)
        }
        # Both run the indexing: Airflow each day, and the API's container for make reindex.
        assert received == (expected if name in {"api", "airflow"} else {}), name


def test_the_api_and_airflow_alone_receive_the_jina_key_from_env() -> None:
    key = ENV.get("JINA_API_KEY")
    paste_your_key = "make setup cannot generate the Jina AI key: paste yours into .env"
    assert key, paste_your_key
    assert key != dotenv_values(REPOSITORY / ".env.example")["JINA_API_KEY"], paste_your_key
    environments = {name: environment(service["ID"]) for name, service in services().items()}

    # Service names only, as the key is a secret, which a failed assertion on it would print.
    receiving_a_key = {name for name, variables in environments.items() if "JINA_API_KEY" in variables}
    receiving_the_key = {name for name, variables in environments.items() if variables.get("JINA_API_KEY") == key}
    assert receiving_a_key == receiving_the_key == {"api", "airflow"}


def test_the_api_alone_receives_the_redis_settings_with_the_password_from_env() -> None:
    expected = {name for name in dotenv_values(REPOSITORY / ".env.example") if name.startswith("REDIS__")}
    environments = {name: environment(service["ID"]) for name, service in services().items()}

    assert expected
    for name, variables in environments.items():
        received = {variable for variable in variables if variable.startswith("REDIS__")}
        # Airflow included, which never uses Redis.
        assert received == (expected if name == "api" else set()), name
    # Compared apart, as the password is a secret, which a failed assertion on it would print.
    receives_the_generated_password = environments["api"]["REDIS__PASSWORD"] == ENV["REDIS__PASSWORD"]
    assert receives_the_generated_password


def test_the_api_alone_receives_the_langfuse_settings_with_the_keys_from_env() -> None:
    expected = {name for name in dotenv_values(REPOSITORY / ".env.example") if name.startswith("LANGFUSE__")}
    environments = {name: environment(service["ID"]) for name, service in services().items()}

    assert expected
    for name, variables in environments.items():
        received = {variable for variable in variables if variable.startswith("LANGFUSE__")}
        # Langfuse's own services included, which receive the keys under their own names.
        assert received == (expected if name == "api" else set()), name
    # Compared apart, as the keys are secrets, which a failed assertion on them would print.
    keys = ("LANGFUSE__PUBLIC_KEY", "LANGFUSE__SECRET_KEY")
    receives_the_generated_keys = all(environments["api"][key] == ENV[key] for key in keys)
    assert receives_the_generated_keys


# Each of Langfuse's secrets in .env, with the services that use it, all of them Langfuse's but the project's keys, which
# the API sends traces with.
LANGFUSE_SECRETS = {
    "LANGFUSE_NEXTAUTH_SECRET": {"langfuse"},
    "LANGFUSE_SALT": {"langfuse", "langfuse-worker"},
    "LANGFUSE_ENCRYPTION_KEY": {"langfuse", "langfuse-worker"},
    "LANGFUSE_POSTGRES_PASSWORD": {"langfuse", "langfuse-worker", "langfuse-postgres"},
    "LANGFUSE_CLICKHOUSE_PASSWORD": {"langfuse", "langfuse-worker", "clickhouse"},
    "LANGFUSE_REDIS_PASSWORD": {"langfuse", "langfuse-worker", "langfuse-redis"},
    "LANGFUSE_MINIO_SECRET_KEY": {"langfuse", "langfuse-worker", "langfuse-minio"},
    "LANGFUSE_ADMIN_PASSWORD": {"langfuse"},
    "LANGFUSE__PUBLIC_KEY": {"langfuse", "api"},
    "LANGFUSE__SECRET_KEY": {"langfuse", "api"},
}


def test_each_langfuse_secret_reaches_only_the_services_that_use_it() -> None:
    generated = {name for name, value in dotenv_values(REPOSITORY / ".env.example").items() if value == "generated-by-make-setup"}
    assert {name for name in generated if name.startswith("LANGFUSE")} == LANGFUSE_SECRETS.keys()
    environments = {name: environment(service["ID"]) for name, service in services().items()}

    # By value, as a database URL holds its password. Service names only, as the values are secrets, which a failed
    # assertion on them would print.
    receiving = {
        secret: {name for name, variables in environments.items() if any(ENV[secret] in value for value in variables.values())}
        for secret in LANGFUSE_SECRETS
    }

    assert receiving == LANGFUSE_SECRETS


def test_no_container_receives_the_former_flat_opensearch_settings() -> None:
    former = {"OPENSEARCH_HOST", "OPENSEARCH_USERNAME", "OPENSEARCH_PASSWORD", "OPENSEARCH_CA_CERTS"}

    for name, service in services().items():
        received = environment(service["ID"]).keys() & former
        assert not received, name


def test_the_week_1_dag_runs() -> None:
    run = compose("exec", "-T", "airflow", "airflow", "dags", "test", "hello_world_week1", check=False)

    assert "state=success" in run.stdout + run.stderr, run.stdout + run.stderr


def airflow_login(password: str) -> str:
    with httpx.Client(base_url="http://localhost:8080") as airflow:
        csrf_token = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', airflow.get("/auth/login/").text)
        assert csrf_token, "the login form has no CSRF token"
        response = airflow.post(
            "/auth/login/", data={"username": "admin", "password": password, "csrf_token": csrf_token.group(1)}
        )
    return response.headers["location"]


def test_airflow_rejects_admin_admin_and_accepts_the_generated_password() -> None:
    assert "/login" in airflow_login("admin")
    assert "/login" not in airflow_login(ENV["AIRFLOW_ADMIN_PASSWORD"])


def test_airflow_hides_its_configuration() -> None:
    value = compose("exec", "-T", "airflow", "airflow", "config", "get-value", "api", "expose_config")

    assert value.stdout.strip().lower() == "false"


def test_opensearch_refuses_plain_http() -> None:
    with pytest.raises(httpx.TransportError):
        httpx.get("http://localhost:9200/")


def test_opensearch_requires_a_password() -> None:
    assert httpx.get(OPENSEARCH_URL, verify=CERTIFICATE_AUTHORITY).status_code == 401


# Demo logins from the image's own internal_users.yml. Its demo setup changes admin's password but keeps kibanaserver's.
@pytest.mark.parametrize("user", ["admin", "kibanaserver"])
def test_opensearch_rejects_the_demo_login(user: str) -> None:
    assert httpx.get(OPENSEARCH_URL, auth=(user, user), verify=CERTIFICATE_AUTHORITY).status_code == 401


def test_opensearch_certificate_verifies_against_our_authority() -> None:
    response = httpx.get(f"{OPENSEARCH_URL}/_cluster/health", auth=APP_LOGIN, verify=CERTIFICATE_AUTHORITY)

    assert response.status_code == 200


def test_the_application_user_only_controls_the_project_indices() -> None:
    with httpx.Client(base_url=OPENSEARCH_URL, auth=APP_LOGIN, verify=CERTIFICATE_AUTHORITY) as opensearch:
        assert opensearch.put("/not-this-project").status_code == 403
        try:
            created = opensearch.put("/arxiv-papers-smoke-test")
            assert created.status_code == 200, created.text
        finally:
            opensearch.delete("/arxiv-papers-smoke-test")


def test_redis_refuses_a_command_without_its_password_and_accepts_one_with_the_generated_password() -> None:
    # Without retrying, which redis-py does by default, also when Redis refuses a client.
    with (
        Redis(host="localhost", port=6379, retry=Retry(NoBackoff(), retries=0)) as anonymous,
        pytest.raises(AuthenticationError),
    ):
        anonymous.ping()
    with Redis(host="localhost", port=6379, password=ENV["REDIS__PASSWORD"]) as client:
        assert client.ping()


def test_dashboards_requires_a_login() -> None:
    assert httpx.get("http://localhost:5601/app/home").status_code == 302


LANGFUSE_URL = "http://127.0.0.1:3001"


def image_tag(service: str) -> str:
    """The tag of the image compose.yml runs the service from."""
    image: str = json.loads(compose("config", "--format", "json").stdout)["services"][service]["image"]
    return image.rsplit(":", 1)[1]


def test_langfuse_runs_the_exact_v4_release_compose_pins_on_clickhouse_26_3() -> None:
    web, worker = image_tag("langfuse"), image_tag("langfuse-worker")

    health = httpx.get(f"{LANGFUSE_URL}/api/public/health", timeout=10)
    clickhouse = compose("exec", "-T", "clickhouse", "clickhouse-client", "--query", "SELECT version()").stdout.strip()

    # An exact release that the worker shares, as Langfuse's :3 tags once served a v4 build whose migrations destroyed data.
    assert re.fullmatch(r"4\.\d+\.\d+", web), web
    assert worker == web
    # Which the web runs, as it reports.
    assert health.status_code == 200, health.text
    assert health.json()["version"] == web
    # As the v4 server needs 25.12 or later.
    assert clickhouse.startswith("26.3."), clickhouse


def test_langfuse_refuses_a_sign_up() -> None:
    # A sign-up Langfuse would accept were it allowed, as it checks the request before whether sign-up is.
    someone = {"name": "Someone", "email": "someone@example.com", "password": "a-password-1"}

    response = httpx.post(f"{LANGFUSE_URL}/api/auth/signup", json=someone, timeout=10)

    assert (response.status_code, response.json()) == (422, {"message": "Sign up is disabled."})


def langfuse_projects(public_key: str, secret_key: str) -> httpx.Response:
    """The projects Langfuse's public API lists for a pair of keys: the one they belong to."""
    return httpx.get(f"{LANGFUSE_URL}/api/public/projects", auth=(public_key, secret_key), timeout=10)


def test_langfuse_public_api_accepts_the_project_keys_from_env() -> None:
    public_key, secret_key = ENV["LANGFUSE__PUBLIC_KEY"], ENV["LANGFUSE__SECRET_KEY"]

    accepted = langfuse_projects(public_key, secret_key)

    # Langfuse created the project with them at its first start.
    assert accepted.status_code == 200, accepted.text
    assert [project["id"] for project in accepted.json()["data"]] == ["agentic-rag"]
    # Named, as a failed assertion would print the call with its public key.
    refused = langfuse_projects(public_key, "sk-lf-not-the-projects")
    assert refused.status_code == 401


def langfuse_login(password: str) -> str | None:
    """Log in to Langfuse as its admin, as its login form does, and return the email its session then holds, if any."""
    with httpx.Client(base_url=LANGFUSE_URL, timeout=10) as langfuse:
        csrf_token = langfuse.get("/api/auth/csrf").json()["csrfToken"]
        credentials = {"email": "admin@example.com", "password": password, "csrfToken": csrf_token, "json": "true"}
        langfuse.post("/api/auth/callback/credentials", data=credentials)
        session = langfuse.get("/api/auth/session").json()
    return session.get("user", {}).get("email") if session else None


def test_langfuse_rejects_the_courses_admin_password_and_accepts_the_generated_one() -> None:
    assert langfuse_login("admin123") is None
    # Named, as a failed assertion would print the call with its password.
    logged_in_as = langfuse_login(ENV["LANGFUSE_ADMIN_PASSWORD"])
    assert logged_in_as == "admin@example.com"
