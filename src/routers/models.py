import logging

from fastapi import APIRouter, HTTPException
from src.dependencies import OllamaDep, SettingsDep
from src.exceptions import OllamaException
from src.schemas.api.models import ModelsResponse
from src.services.ollama.client import named_as_ollama_lists

logger = logging.getLogger(__name__)

# Not in the course, whose Gradio app offers a fixed list of models, some of which Ollama may not have (README.md).
router = APIRouter(tags=["models"])


@router.get("/models", response_model=ModelsResponse)
async def list_models(settings: SettingsDep, ollama_client: OllamaDep) -> ModelsResponse:
    """
    The models a question can ask to write its Answer: those Ollama has whose capabilities include completion, so not an
    embedding-only one. The default is OLLAMA_MODEL, whether or not Ollama has it, named as Ollama lists it, so that a
    client finds it among them when Ollama has it, even when OLLAMA_MODEL leaves out its tag.
    """
    try:
        models = await ollama_client.list_completion_models()
    except OllamaException as e:
        # As /ask answers it, without the exception's text, which the log keeps.
        logger.error(f"Ollama error in models endpoint: {e}")
        raise HTTPException(status_code=503, detail="LLM service is currently unavailable") from e
    return ModelsResponse(default=named_as_ollama_lists(settings.ollama_model), models=models)
