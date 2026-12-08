import logging

from fastapi import APIRouter, HTTPException
from src.dependencies import OllamaDep, SettingsDep
from src.exceptions import OllamaException
from src.schemas.api.models import ModelsResponse

logger = logging.getLogger(__name__)

# Not in the course, whose Gradio app offers a fixed list of models, some of which Ollama may not have (README.md).
router = APIRouter(tags=["models"])


@router.get("/models", response_model=ModelsResponse)
async def list_models(settings: SettingsDep, ollama_client: OllamaDep) -> ModelsResponse:
    """
    The models a question can ask to write its Answer: those Ollama has that can complete, so not an embedding-only one.
    The default is OLLAMA_MODEL, whether or not Ollama has it.
    """
    try:
        models = await ollama_client.list_completion_models()
    except OllamaException as e:
        # As /ask answers it, without the exception's text, which the log keeps.
        logger.error(f"Ollama error in models endpoint: {e}")
        raise HTTPException(status_code=503, detail="LLM service is currently unavailable") from e
    return ModelsResponse(default=settings.ollama_model, models=models)
