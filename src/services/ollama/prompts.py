import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from src.schemas.ollama import RAGResponse


class RAGPromptBuilder:
    """Builder class for creating RAG prompts."""

    def __init__(self) -> None:
        """Initialize the prompt builder."""
        self.prompts_dir = Path(__file__).parent / "prompts"
        self.system_prompt = self._load_system_prompt()
        # The repository's own, as the course rewrites no question (README.md).
        self.standalone_question_prompt = (self.prompts_dir / "standalone_question.txt").read_text().strip()

    def _load_system_prompt(self) -> str:
        """Load the system prompt from the text file.

        Returns:
            System prompt string
        """
        prompt_file = self.prompts_dir / "rag_system.txt"
        if not prompt_file.exists():
            # Fallback to default prompt if file doesn't exist
            return (
                "You are an AI assistant specialized in answering questions about "
                "academic papers from arXiv. Base your answer STRICTLY on the provided "
                "paper excerpts."
            )
        return prompt_file.read_text().strip()

    def create_rag_prompt(self, query: str, chunks: list[dict[str, Any]]) -> str:
        """Create a RAG prompt with query and retrieved chunks.

        Unlike the course's, it leaves out the system prompt, which create_rag_messages sends as the system message, as
        the Answer is generated through Ollama's /api/chat rather than /api/generate (README.md).

        Args:
            query: User's question
            chunks: List of retrieved chunks with metadata from OpenSearch

        Returns:
            Formatted prompt string: the user message
        """
        prompt = "### Context from Papers:\n\n"

        for i, chunk in enumerate(chunks, 1):
            # Get the actual chunk text
            chunk_text = chunk.get("chunk_text", chunk.get("content", ""))
            arxiv_id = chunk.get("arxiv_id", "")

            # Only include minimal metadata - just arxiv_id for citation
            prompt += f"[{i}. arXiv:{arxiv_id}]\n"
            prompt += f"{chunk_text}\n\n"

        prompt += f"### Question:\n{query}\n\n"
        prompt += "### Answer (cite sources using [arXiv:id] format):\n"

        return prompt

    def create_rag_messages(
        self, query: str, chunks: list[dict[str, Any]], history: Sequence[dict[str, str]] = ()
    ) -> list[dict[str, str]]:
        """Create the messages of a RAG prompt for Ollama's /api/chat, which the course does not use (README.md): the
        system prompt as the system message, then the history, then the retrieved chunks and the query as the user message.

        Args:
            query: User's question
            chunks: List of retrieved chunks with metadata from OpenSearch
            history: The Conversation's earlier questions and Answers, as user and assistant messages, which the course
                does not have, as it answers each question on its own (README.md)

        Returns:
            The chat's messages, each a role and its content
        """
        return [
            {"role": "system", "content": self.system_prompt},
            *history,
            {"role": "user", "content": self.create_rag_prompt(query, chunks)},
        ]

    def create_standalone_question_messages(self, question: str, history: Sequence[dict[str, str]]) -> list[dict[str, str]]:
        """Create the messages that ask a model to rewrite a follow-up into a standalone question, which the Search uses.
        Not in the course, which answers each question on its own (README.md): the repository's own prompt as the system
        message, then the history, then the follow-up, as written, as the user message.

        Args:
            question: The follow-up, as written
            history: The Conversation's earlier questions and Answers, as user and assistant messages

        Returns:
            The chat's messages, each a role and its content
        """
        return [
            {"role": "system", "content": self.standalone_question_prompt},
            *history,
            {
                "role": "user",
                "content": (
                    f"Follow-up question: {question}\n\n"
                    "Rewrite the follow-up question as a standalone question. Reply with the standalone question only."
                ),
            },
        ]

    def create_structured_prompt(
        self, query: str, chunks: list[dict[str, Any]], history: Sequence[dict[str, str]] = ()
    ) -> dict[str, Any]:
        """Create a prompt for Ollama with structured output format.

        Args:
            query: User's question
            chunks: List of retrieved chunks
            history: The Conversation's earlier questions and Answers, as user and assistant messages, which the course
                does not have (README.md)

        Returns:
            Dictionary with the chat's messages and format schema for Ollama
        """
        # Return messages with Pydantic model schema for structured output
        return {
            "messages": self.create_rag_messages(query, chunks, history),
            "format": RAGResponse.model_json_schema(),
        }


class ResponseParser:
    """Parser for LLM responses."""

    @staticmethod
    def parse_structured_response(response: str) -> dict[str, Any]:
        """Parse a structured response from Ollama.

        Args:
            response: Raw LLM response string

        Returns:
            Dictionary with parsed response
        """
        try:
            # Try to parse as JSON and validate with Pydantic
            parsed_json = json.loads(response)
            validated_response = RAGResponse(**parsed_json)
            return validated_response.model_dump()
        except (json.JSONDecodeError, ValidationError):
            # Fallback: try to extract JSON from the response
            return ResponseParser._extract_json_fallback(response)

    @staticmethod
    def _extract_json_fallback(response: str) -> dict[str, Any]:
        """Extract JSON from response text as fallback.

        Args:
            response: Raw response text

        Returns:
            Dictionary with extracted content or fallback
        """
        # Try to find JSON in the response
        json_match = re.search(r"\{.*\}", response, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group())
                # Validate with Pydantic, using defaults for missing fields
                validated = RAGResponse(**parsed)
                return validated.model_dump()
            except (json.JSONDecodeError, ValidationError):
                pass

        # Final fallback: return response as plain text
        return {
            "answer": response,
            "sources": [],
            "confidence": "low",
            "citations": [],
        }
