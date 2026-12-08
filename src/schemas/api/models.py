from pydantic import BaseModel, Field


class ModelsResponse(BaseModel):
    """The models a question can ask to write its Answer, and the one it gets when it asks for none."""

    default: str = Field(
        ...,
        description=(
            "OLLAMA_MODEL, which a question gets when it asks for no model, named as Ollama lists it, with :latest when it "
            "has no tag, and listed only when Ollama has it"
        ),
        examples=["llama3.2:1b"],
    )
    models: list[str] = Field(
        ...,
        description="The models Ollama has whose capabilities include completion, in the order Ollama lists them",
        examples=[["llama3.2:1b", "qwen2.5:7b"]],
    )
