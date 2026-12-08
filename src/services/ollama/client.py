import logging
from typing import Any

import httpx
from src.config import Settings
from src.exceptions import OllamaConnectionError, OllamaException, OllamaModelNotFound, OllamaTimeoutError
from src.services.ollama.prompts import RAGPromptBuilder, ResponseParser

logger = logging.getLogger(__name__)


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
        self.response_parser = ResponseParser()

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

    async def generate_rag_answer(self, query: str, chunks: list[dict[str, Any]], model: str = "llama3.2") -> dict[str, Any]:
        """
        Generate a RAG answer using retrieved chunks, with Ollama's structured output feature.

        Args:
            query: User's question
            chunks: Retrieved document chunks with metadata
            model: Model to use for generation

        Returns:
            Dictionary with answer, sources, confidence, and citations
        """
        try:
            # Use structured output with Pydantic model
            prompt_data = self.prompt_builder.create_structured_prompt(query, chunks)

            # Generate with structured format. Unlike the course's, with the temperature and top_p among the options, where
            # Ollama reads them, rather than beside them, where it ignores them, and in a context of the size the settings
            # fix, which the course leaves to Ollama (README.md).
            response = await self.chat(
                model=model,
                messages=prompt_data["messages"],
                format=prompt_data["format"],
                options={"temperature": 0.7, "top_p": 0.9, "num_ctx": self.num_ctx},
            )

            content = response.get("message", {}).get("content")
            if content:
                # Parse the LLM response
                logger.debug(f"Raw LLM response: {content[:500]}")
                parsed_response = self.response_parser.parse_structured_response(content)
                logger.debug(f"Parsed response: {parsed_response}")
                return parsed_response
            else:
                raise OllamaException("No response generated from Ollama")

        # As they are, where the course's wraps them in another, so that a model Ollama does not have is told apart
        # (README.md).
        except OllamaException:
            raise
        except Exception as e:
            logger.error(f"Error generating RAG answer: {e}")
            raise OllamaException(f"Failed to generate RAG answer: {e}") from e

    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()
