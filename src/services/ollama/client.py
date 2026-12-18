import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError
from src.config import Settings
from src.exceptions import (
    OllamaConnectionError,
    OllamaException,
    OllamaModelNotFound,
    OllamaOutputUnusable,
    OllamaTimeoutError,
)
from src.schemas.ollama import StandaloneQuestion
from src.services.ollama.prompts import RAGPromptBuilder

logger = logging.getLogger(__name__)


# Not in the course, whose client returns the text alone, so that no trace records the tokens a model read and wrote
# (README.md).
@dataclass(frozen=True)
class ChatReply:
    """
    What a model wrote in reply to a chat's messages, with how many tokens it read and wrote, as Ollama counts them:
    prompt_eval_count and eval_count, each None when Ollama does not report it.
    """

    text: str
    prompt_eval_count: int | None
    eval_count: int | None

    @classmethod
    def of(cls, response: dict[str, Any], text: str) -> "ChatReply":
        """The reply that Ollama's response to a chat request holds, with the text the client read from it."""
        return cls(text=text, prompt_eval_count=response.get("prompt_eval_count"), eval_count=response.get("eval_count"))


# Not in the course, whose agent's structured outputs come back without the tokens the model read and wrote, which no
# trace records (README.md).
@dataclass(frozen=True)
class StructuredReply[Output: BaseModel]:
    """
    A structured output a model wrote in reply to a chat's messages, such as one of the agent's judgements, with how many
    tokens it read and wrote, as Ollama counts them: prompt_eval_count and eval_count, each None when Ollama does not
    report it.
    """

    output: Output
    prompt_eval_count: int | None
    eval_count: int | None


# Not in the course, whose streaming client yields Ollama's chunks, from which its caller reads the text alone, so that no
# trace records the tokens a model read and wrote (README.md).
class ChatReplyStream:
    """
    What a model writes in reply to a chat's messages, streamed: its pieces of text, as it writes them, through async
    iteration, and the reply they make so far, which, once the model is done, holds how many tokens it read and wrote, as
    Ollama's last piece of the stream carries them.
    """

    def __init__(self, chunks: AsyncGenerator[dict[str, Any], None]) -> None:
        """:param chunks: Ollama's JSON chunks, as the client's chat_stream yields them"""
        self._chunks = chunks
        self._text = ""
        # Ollama's latest chunk, the last once the model is done, which alone tells the tokens it read and wrote.
        self._latest: dict[str, Any] = {}

    def __aiter__(self) -> "ChatReplyStream":
        return self

    async def __anext__(self) -> str:
        """
        The next piece of text the model writes.

        Raises:
            OllamaModelNotFound: Ollama does not have the model
            OllamaException: Ollama does not answer, or fails, before the reply is done
        """
        async for chunk in self._chunks:
            self._latest = chunk
            piece: str = chunk.get("message", {}).get("content", "")
            if piece:
                self._text += piece
                return piece
        raise StopAsyncIteration

    @property
    def reply(self) -> ChatReply:
        """The text written so far, with the tokens the model read and wrote once it is done, and None before."""
        return ChatReply.of(self._latest, self._text)

    async def aclose(self) -> None:
        """Close Ollama's stream, which cancels the generation unless the model is done."""
        await self._chunks.aclose()


def named_as_ollama_lists(model: str) -> str:
    """
    A model's name as Ollama lists it: with its tag, which Ollama takes as latest when the name has none. The tag is looked
    for after the name's last slash, as a registry's host before it may hold a port.
    """
    return model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"


class OllamaClient:
    """Client for interacting with Ollama local LLM service."""

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        """Initialize Ollama client with settings.

        :param settings: The application's settings
        :param transport: None reaches Ollama over the network. Tests pass a transport that fakes Ollama.
        """
        self.base_url = settings.ollama_host
        self.timeout = httpx.Timeout(settings.ollama_timeout)
        # Unlike the course's, which opens a client for each request, one client, whose transport the tests choose, and
        # which its owner closes (README.md).
        self.client = httpx.AsyncClient(timeout=self.timeout, transport=transport)
        self.num_ctx = settings.ollama_num_ctx
        self.prompt_builder = RAGPromptBuilder()

    async def health_check(self) -> dict[str, Any]:
        """
        Check if Ollama service is healthy and responding.

        Returns:
            Dictionary with health status information
        """
        try:
            # Check version endpoint for health
            response = await self.client.get(f"{self.base_url}/api/version")

            if response.status_code == 200:
                version_data = response.json()
                return {
                    "status": "healthy",
                    "message": "Ollama service is running",
                    "version": version_data.get("version", "unknown"),
                }
            else:
                raise OllamaException(f"Ollama returned status {response.status_code}")

        except httpx.ConnectError as e:
            raise OllamaConnectionError(f"Cannot connect to Ollama service: {e}") from e
        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(f"Ollama service timeout: {e}") from e
        except OllamaException:
            raise
        except Exception as e:
            raise OllamaException(f"Ollama health check failed: {e!s}") from e

    async def list_models(self) -> list[dict[str, Any]]:
        """
        Get list of available models.

        Returns:
            List of model information dictionaries
        """
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")

            if response.status_code == 200:
                data = response.json()
                models: list[dict[str, Any]] = data.get("models", [])
                return models
            else:
                raise OllamaException(f"Failed to list models: {response.status_code}")

        except httpx.ConnectError as e:
            raise OllamaConnectionError(f"Cannot connect to Ollama service: {e}") from e
        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(f"Ollama service timeout: {e}") from e
        except OllamaException:
            raise
        except Exception as e:
            raise OllamaException(f"Error listing models: {e}") from e

    async def list_completion_models(self) -> list[str]:
        """
        The names of the models Ollama has whose capabilities include completion, which can write an Answer, in the order
        Ollama lists them. So an embedding-only model, such as bge-m3, is left out. Not in the course, whose Gradio app
        offers a fixed list of models, some of which Ollama may not have (README.md).

        Raises:
            OllamaException: Ollama does not answer, or fails
        """
        names = [model["name"] for model in await self.list_models()]
        capabilities_of = dict(zip(names, await asyncio.gather(*(self._capabilities(name) for name in names)), strict=True))
        return [name for name in names if "completion" in capabilities_of[name]]

    async def _capabilities(self, model: str) -> list[str]:
        """
        A model's capabilities, such as completion or embedding, which Ollama tells through /api/show.

        Raises:
            OllamaException: Ollama does not answer, or fails
        """
        try:
            response = await self.client.post(f"{self.base_url}/api/show", json={"model": model})

            if response.status_code == 200:
                # None, when Ollama tells no capabilities, so that the model is left out rather than the listing failing.
                capabilities: list[str] = response.json().get("capabilities") or []
                return capabilities
            # A model removed after Ollama listed it, which has none, so that it is left out rather than the listing failing.
            elif response.status_code == 404:
                return []
            else:
                raise OllamaException(f"Failed to show model {model!r}: {response.status_code}")

        except httpx.ConnectError as e:
            raise OllamaConnectionError(f"Cannot connect to Ollama service: {e}") from e
        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(f"Ollama service timeout: {e}") from e
        except OllamaException:
            raise
        except Exception as e:
            raise OllamaException(f"Error showing model {model!r}: {e}") from e

    async def check_model(self, model: str) -> None:
        """
        Check that Ollama has the model, through /api/show, without asking it for anything, so that a question can be
        refused before any of its steps runs, as /stream-agentic's is before its stream opens. Not in the course, whose
        agent does not stream (README.md).

        Raises:
            OllamaModelNotFound: Ollama does not have the model
            OllamaException: Ollama does not answer, or fails
        """
        try:
            response = await self.client.post(f"{self.base_url}/api/show", json={"model": model})

            if response.status_code == 404:
                raise OllamaModelNotFound(model)
            if response.status_code != 200:
                raise OllamaException(f"Failed to show model {model!r}: {response.status_code}")

        except httpx.ConnectError as e:
            raise OllamaConnectionError(f"Cannot connect to Ollama service: {e}") from e
        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(f"Ollama service timeout: {e}") from e
        except OllamaException:
            raise
        except Exception as e:
            raise OllamaException(f"Error showing model {model!r}: {e}") from e

    async def generate(self, model: str, prompt: str, stream: bool = False, **kwargs: Any) -> dict[str, Any] | None:
        """
        Generate text using specified model.

        Args:
            model: Model name to use
            prompt: Input prompt for generation
            stream: Whether to stream response (not implemented)
            **kwargs: Additional generation parameters

        Returns:
            Response dictionary or None if failed
        """
        try:
            data = {"model": model, "prompt": prompt, "stream": stream, **kwargs}

            logger.info(f"Sending request to Ollama: model={model}, stream={stream}, extra_params={kwargs}")
            response = await self.client.post(f"{self.base_url}/api/generate", json=data)

            if response.status_code == 200:
                generated: dict[str, Any] = response.json()
                return generated
            else:
                raise OllamaException(f"Generation failed: {response.status_code}")

        except httpx.ConnectError as e:
            raise OllamaConnectionError(f"Cannot connect to Ollama service: {e}") from e
        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(f"Ollama service timeout: {e}") from e
        except OllamaException:
            raise
        except Exception as e:
            raise OllamaException(f"Error generating with Ollama: {e}") from e

    async def chat(self, model: str, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        """
        Have a model write the next message of a chat, through Ollama's /api/chat, which the course does not use: it
        generates through /api/generate (README.md).

        Args:
            model: Model name to use
            messages: The chat's messages, each a role and its content
            **kwargs: Additional generation parameters

        Returns:
            Response dictionary, with the message the model wrote

        Raises:
            OllamaModelNotFound: Ollama does not have the model
            OllamaException: Ollama does not answer, or fails
        """
        try:
            data = {"model": model, "messages": messages, "stream": False, **kwargs}

            logger.info(f"Sending chat request to Ollama: model={model}")
            response = await self.client.post(f"{self.base_url}/api/chat", json=data)

            # As Ollama answers a model it does not have, which the course's client reports as any other failure (README.md).
            if response.status_code == 404:
                raise OllamaModelNotFound(model)
            if response.status_code == 200:
                reply: dict[str, Any] = response.json()
                return reply
            else:
                raise OllamaException(f"Chat failed: {response.status_code}")

        except httpx.ConnectError as e:
            raise OllamaConnectionError(f"Cannot connect to Ollama service: {e}") from e
        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(f"Ollama service timeout: {e}") from e
        except OllamaException:
            raise
        except Exception as e:
            raise OllamaException(f"Error chatting with Ollama: {e}") from e

    async def chat_stream(
        self, model: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> AsyncGenerator[dict[str, Any], None]:
        """
        Have a model write the next message of a chat, streamed through Ollama's /api/chat, where the course's streams
        through /api/generate (README.md).

        Args:
            model: Model name to use
            messages: The chat's messages, each a role and its content
            **kwargs: Additional generation parameters

        Yields:
            JSON chunks from streaming response, each with part of the message the model writes, the last of them done

        Raises:
            OllamaModelNotFound: Ollama does not have the model
            OllamaException: Ollama does not answer, or fails
        """
        try:
            data = {"model": model, "messages": messages, "stream": True, **kwargs}

            logger.info(f"Starting streaming chat: model={model}")

            async with self.client.stream("POST", f"{self.base_url}/api/chat", json=data) as response:
                if response.status_code == 404:
                    raise OllamaModelNotFound(model)
                if response.status_code != 200:
                    raise OllamaException(f"Streaming chat failed: {response.status_code}")

                done = False
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            chunk: dict[str, Any] = json.loads(line)
                        except json.JSONDecodeError:
                            logger.warning(f"Failed to parse streaming chunk: {line}")
                            continue
                        # How Ollama reports a failure once the stream has begun, such as its model runner's, which the
                        # course's client yields as any other chunk (README.md).
                        if "error" in chunk:
                            raise OllamaException(f"Streaming chat failed: {chunk['error']}")
                        done = chunk.get("done") is True
                        yield chunk

                # Unlike the course's, a stream that ends before Ollama says it is done fails, as it holds only part of
                # the message (README.md).
                if not done:
                    raise OllamaException("Streaming chat ended before the message was done")

        except httpx.ConnectError as e:
            raise OllamaConnectionError(f"Cannot connect to Ollama service: {e}") from e
        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(f"Ollama service timeout: {e}") from e
        except OllamaException:
            raise
        except Exception as e:
            raise OllamaException(f"Error in streaming chat: {e}") from e

    async def rewrite_as_standalone_question(self, messages: list[dict[str, str]], model: str) -> ChatReply:
        """
        Have a model rewrite a follow-up, with the Conversation's earlier questions and Answers, into a standalone question,
        which the Search uses, as the follow-up's words, such as its pronouns, match nothing useful in the Index. Not in the
        course, which answers each question on its own (README.md).

        Args:
            messages: The chat's messages that ask for the rewrite, which the prompt builder's
                create_standalone_question_messages builds from the follow-up, as written, and the Conversation's earlier
                questions and Answers, so that its caller can trace what the model read
            model: Model to use for the rewrite: the question's own

        Returns:
            The standalone question, without the blank space around it, so empty when the model writes none, or writes
            JSON that holds none, as when Ollama stops it before its JSON is closed, with the tokens the model read and
            wrote

        Raises:
            OllamaModelNotFound: Ollama does not have the model
            OllamaException: Ollama does not answer, or fails
        """
        # As structured output, so that the model writes the question alone, without a preamble or quotes. At
        # temperature 0, so that a follow-up gets the same standalone question each time, in the Answer's context. And at
        # most 128 tokens, far more than a question needs, as Ollama holds the model to the schema until its JSON is
        # closed, which a model may never do: a rewrite cut off there holds no question, so the follow-up is searched as
        # written.
        response = await self.chat(
            model=model,
            messages=messages,
            format=StandaloneQuestion.model_json_schema(),
            options={"temperature": 0, "num_ctx": self.num_ctx, "num_predict": 128},
        )
        try:
            rewrite = StandaloneQuestion.model_validate_json(response.get("message", {}).get("content", ""))
        except ValidationError:
            logger.warning("The rewrite of a follow-up holds no standalone question")
            return ChatReply.of(response, "")
        return ChatReply.of(response, rewrite.question.strip())

    async def write_structured_output[Output: BaseModel](
        self, messages: list[dict[str, str]], model: str, output_type: type[Output], *, temperature: float
    ) -> StructuredReply[Output]:
        """
        Have a model write a structured output, such as the agent's judgements and its Rephrased question, through /api/chat
        with the output's JSON schema as Ollama's format, as the standalone question is written. The course's agent asks its
        Ollama client for a LangChain model, with get_langchain_model, which the client never defines (README.md).

        Args:
            messages: The chat's messages that ask for the output
            model: Model to use: the question's own
            output_type: The structured output's model, whose JSON schema the model is held to
            temperature: The temperature to write at

        Returns:
            The structured output, with the tokens the model read and wrote

        Raises:
            OllamaModelNotFound: Ollama does not have the model
            OllamaOutputUnusable: The model wrote JSON that does not match the output's schema, as when Ollama stops it
                before its JSON is closed
            OllamaException: Ollama does not answer, or fails
        """
        # In at most 512 tokens, far more than a judgement's few sentences of reasoning need, as Ollama holds the model to
        # the schema until its JSON is closed, which a model may never do: an output cut off there does not match its
        # schema, and fails the question within seconds rather than after OLLAMA_TIMEOUT.
        response = await self.chat(
            model=model,
            messages=messages,
            format=output_type.model_json_schema(),
            options={"temperature": temperature, "num_ctx": self.num_ctx, "num_predict": 512},
        )
        try:
            output = output_type.model_validate_json(response.get("message", {}).get("content", ""))
        except ValidationError as e:
            raise OllamaOutputUnusable(f"The model's {output_type.__name__} does not match its schema: {e}") from e
        return StructuredReply(output, response.get("prompt_eval_count"), response.get("eval_count"))

    async def generate_rag_answer(self, messages: list[dict[str, str]], model: str = "llama3.2") -> ChatReply:
        """
        Generate a RAG answer using retrieved chunks.

        Args:
            messages: The chat's messages that hold the retrieved chunks and the question, which the prompt builder's
                create_rag_messages builds, with the Conversation's earlier questions and Answers. The course's takes the
                question and the chunks, and builds its prompt itself, so that /ask builds a second one to trace it
                (README.md).
            model: Model to use for generation

        Returns:
            The Answer's text, as the model wrote it, where the course's returns its structured output, whose answer alone
            /ask keeps, with the tokens the model read and wrote, which the course's leaves out (README.md)

        Raises:
            OllamaModelNotFound: Ollama does not have the model
            OllamaException: Ollama does not answer, or fails, or the model writes nothing
        """
        try:
            response = await self.chat(**self._answer_request(messages, model))

            content: str = response.get("message", {}).get("content", "")
            if content:
                return ChatReply.of(response, content)
            else:
                raise OllamaException("No response generated from Ollama")

        # As they are, where the course's wraps them in another, so that a model Ollama does not have is told apart
        # (README.md).
        except OllamaException:
            raise
        except Exception as e:
            logger.error(f"Error generating RAG answer: {e}")
            raise OllamaException(f"Failed to generate RAG answer: {e}") from e

    def generate_rag_answer_stream(self, messages: list[dict[str, str]], model: str = "llama3.2") -> ChatReplyStream:
        """
        Generate a streaming RAG answer using retrieved chunks.

        Args:
            messages: The chat's messages that hold the retrieved chunks and the question, which the prompt builder's
                create_rag_messages builds, with the Conversation's earlier questions and Answers, as generate_rag_answer
                takes them. The course's takes the question and the chunks, and builds its prompt itself, so that
                /stream builds a second one to trace it (README.md).
            model: Model to use for generation

        Returns:
            The Answer's pieces of text, as the model writes them, then the Answer whole, with the tokens the model read
            and wrote, where the course's yields Ollama's JSON chunks, so that its caller reads Ollama's format
            (README.md). Nothing reaches Ollama until the first piece is asked for.

        Raises:
            Once a piece is asked for, these, as they are, where the course's wraps them in another, so that a model
            Ollama does not have is told apart (README.md):
            OllamaModelNotFound: Ollama does not have the model
            OllamaException: Ollama does not answer, or fails, before the Answer is done
        """
        return ChatReplyStream(self.chat_stream(**self._answer_request(messages, model)))

    def _answer_request(self, messages: list[dict[str, str]], model: str) -> dict[str, Any]:
        """
        The request that has a model write an Answer, the same for /ask and /stream but for streaming: free text, where the
        course's /ask asks for structured output, whose JSON a model may never close, so that it keeps writing until the
        client's timeout. Unlike the course's too, with the temperature and top_p among the options, where Ollama reads
        them, rather than beside them, where it ignores them, and in a context of the size the settings fix, which the
        course leaves to Ollama (README.md).
        """
        return {
            "model": model,
            "messages": messages,
            "options": {"temperature": 0.7, "top_p": 0.9, "num_ctx": self.num_ctx},
        }

    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()
