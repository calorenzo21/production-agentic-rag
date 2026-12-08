"""
A question answered through /ask, against a real PostgreSQL and OpenSearch, both disposable, with Jina AI and Ollama faked
at their HTTP edges. The Papers whose Chunks an Answer is written from are stored as the Ingestion stores them, then
indexed with the indexing module, as the DAG indexes them.
"""

import asyncio
from collections.abc import Iterator

import pytest
from httpx import AsyncClient
from src.config import get_settings
from src.db.interfaces.base import BaseDatabase

from tests.api.hanging_opensearch import HangingOpenSearch
from tests.fake_jina import Failure as JinaFailure
from tests.fake_jina import FakeJina
from tests.fake_ollama import Failure as OllamaFailure
from tests.fake_ollama import FakeOllama
from tests.papers import content, hold_and_index, paper, words

ASK = "/api/v1/ask"
# A request that reaches neither OpenSearch nor Ollama.
PAPERS = "/api/v1/papers/"
# A question asked by words alone, so that the Chunks it matches come back in the order of their BM25 scores.
BY_WORDS_ALONE = {"use_hybrid": False}
# What the API answers when OpenSearch fails the Search, whatever the failure, so that its text never reaches the caller.
SEARCH_UNAVAILABLE = {"detail": "Search service is currently unavailable"}
# What the API answers when Ollama does not answer or fails, whatever the failure, so that its text never reaches the caller.
LLM_UNAVAILABLE = {"detail": "LLM service is currently unavailable"}
# The course's system prompt, unchanged, as its Week 5 holds it in src/services/ollama/prompts/rag_system.txt.
COURSE_SYSTEM_PROMPT = (
    "You are an AI assistant specialized in answering questions about academic papers from arXiv. Your task is to provide "
    "accurate, helpful answers based ONLY on the provided paper excerpts.\n"
    "\n"
    "Instructions:\n"
    "1. Base your answer STRICTLY on the provided paper excerpts\n"
    "2. If the excerpts don't contain enough information to answer the question, say so clearly\n"
    "3. Cite the specific papers (by title or arXiv ID) when providing information\n"
    "4. Be concise but comprehensive in your response - LIMIT YOUR RESPONSE TO 300 WORDS MAXIMUM\n"
    "5. Maintain academic accuracy and precision\n"
    "6. If multiple papers discuss the topic, synthesize the information coherently\n"
    "7. Use direct quotes from the chunks when particularly relevant\n"
    "8. Structure your answer logically with clear paragraphs when appropriate\n"
    "9. Keep it less than 200 words\n"
    "\n"
    "Remember:\n"
    "- Do NOT make up information not present in the excerpts\n"
    "- Do NOT use knowledge beyond what's provided in the paper excerpts\n"
    "- Always acknowledge uncertainty when the excerpts are ambiguous or incomplete\n"
    "- Prioritize relevance and clarity in your response"
)


@pytest.fixture
def ollama_model_named_otherwise(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """
    OLLAMA_MODEL names another model than the one the course's request fixes, llama3.2:1b. The API reads the settings
    once per process, so they are read again at its next startup, and again after the test.
    """
    model = "qwen2.5:7b"
    monkeypatch.setenv("OLLAMA_MODEL", model)
    get_settings.cache_clear()
    yield model
    get_settings.cache_clear()


async def test_the_answer_comes_with_its_sources_one_per_paper_in_the_order_of_each_papers_best_chunk(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    ollama.writes("Attention weighs each word by its relevance [arXiv:2411.00002].")
    await hold_and_index(
        database,
        # Two Chunks that match, one per section, neither as well as the second Paper's.
        paper(
            "2411.00001",
            **content(
                ("Method", words(300, about="method") + " attention"),
                ("Results", words(300, about="result") + " attention attention"),
            ),
        ),
        # Its one Chunk matches best of all. The curator holds it at its second Version.
        paper(
            "2411.00002", version=2, **content(("Evaluation", words(300, about="evaluation") + " attention attention attention"))
        ),
    )

    response = await client.post(ASK, json={"query": "attention", "top_k": 10, **BY_WORDS_ALONE})

    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["answer"], answer["chunks_used"], answer["sources"]) == (
        "Attention weighs each word by its relevance [arXiv:2411.00002].",
        3,
        [
            # The PDF of the Version held, where the course's link, built from the arXiv ID, leads to arXiv's latest.
            {"arxiv_id": "2411.00002", "title": "The title of 2411.00002", "pdf_url": "https://arxiv.org/pdf/2411.00002v2"},
            {"arxiv_id": "2411.00001", "title": "The title of 2411.00001", "pdf_url": "https://arxiv.org/pdf/2411.00001v1"},
        ],
    )


async def test_ollama_receives_the_course_system_prompt_then_the_chunks_and_the_question_in_a_context_of_16384_tokens(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(
        database,
        # Each has one Chunk, its title and abstract, as it has no Content. The first matches the question best.
        paper("2411.00001", title="Attention in transformers", abstract="Attention weighs words."),
        paper("2411.00002", title="Recurrent networks", abstract="Some attention."),
    )

    await client.post(ASK, json={"query": "attention", **BY_WORDS_ALONE})

    [chat] = ollama.chat_requests
    assert (chat["messages"], chat.get("options")) == (
        [
            {"role": "system", "content": COURSE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "### Context from Papers:\n\n"
                    "[1. arXiv:2411.00001]\nAttention in transformers\n\nAbstract: Attention weighs words.\n\n"
                    "[2. arXiv:2411.00002]\nRecurrent networks\n\nAbstract: Some attention.\n\n"
                    "### Question:\nattention\n\n"
                    "### Answer (cite sources using [arXiv:id] format):\n"
                ),
            },
        ],
        # The course's temperature and top_p, which Ollama applies only among the options, and the context, fixed, which
        # Ollama would otherwise choose from the memory available.
        {"temperature": 0.7, "top_p": 0.9, "num_ctx": 16384},
    )


async def test_the_default_model_is_ollama_model_and_a_question_can_ask_for_another(
    ollama_model_named_otherwise: str, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    await client.post(ASK, json={"query": "attention"})
    await client.post(ASK, json={"query": "attention", "model": "llama3.2:3b"})

    assert [chat["model"] for chat in ollama.chat_requests] == [ollama_model_named_otherwise, "llama3.2:3b"]


@pytest.mark.parametrize("failure", list(JinaFailure), ids=lambda failure: failure.value)
async def test_when_jina_fails_the_answer_is_written_from_a_search_by_words_alone(
    failure: JinaFailure, client: AsyncClient, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Speech recognition for children"), paper("2411.00002"))
    jina.keeps_failing(failure)

    response = await client.post(ASK, json={"query": "speech recognition"})

    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["search_mode"], answer["answer"], [source["arxiv_id"] for source in answer["sources"]]) == (
        "bm25",
        ollama.answer,
        ["2411.00001"],
    )


async def test_when_no_chunk_matches_the_course_message_comes_back_without_sources(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Speech recognition for children"))

    response = await client.post(ASK, json={"query": "photosynthesis", **BY_WORDS_ALONE})

    assert response.json() == {
        "query": "photosynthesis",
        "answer": "I couldn't find any relevant information in the papers to answer your question.",
        "sources": [],
        "chunks_used": 0,
        "search_mode": "bm25",
    }
    # Without asking any model to write it.
    assert ollama.chat_requests == []


async def test_a_question_answers_503_without_the_exceptions_text_when_opensearch_does_not_answer(
    opensearch_down: None, client: AsyncClient, ollama: FakeOllama
) -> None:
    response = await client.post(ASK, json={"query": "attention"})

    assert (response.status_code, response.json(), ollama.chat_requests) == (503, SEARCH_UNAVAILABLE, [])


@pytest.mark.parametrize("failure", list(OllamaFailure), ids=lambda failure: failure.value)
async def test_a_question_answers_503_without_the_exceptions_text_when_ollama_does_not_answer_or_fails(
    failure: OllamaFailure, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.keeps_failing(failure)

    response = await client.post(ASK, json={"query": "attention"})

    assert (response.status_code, response.json()) == (503, LLM_UNAVAILABLE)


async def test_a_question_answers_422_naming_a_model_ollama_does_not_have(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.lacks("llama3.2:3b")

    response = await client.post(ASK, json={"query": "attention", "model": "llama3.2:3b"})

    assert (response.status_code, response.json()) == (422, {"detail": "Ollama does not have the model 'llama3.2:3b'"})


async def test_the_api_answers_another_request_while_a_question_waits_for_an_opensearch_that_does_not_answer(
    hanging_opensearch: HangingOpenSearch, client: AsyncClient
) -> None:
    async with hanging_opensearch.hanging() as asked:
        question = asyncio.create_task(client.post(ASK, json={"query": "attention"}))
        # Well before opensearch-py's timeout, 10 seconds, which a question that stalls the API would wait out first.
        async with asyncio.timeout(5):
            await asked.wait()
            papers = await client.get(PAPERS)

        assert (papers.status_code, question.done()) == (200, False)
    # OpenSearch then drops the Search's connection, so that the question is answered, and ends with the test.
    await question
