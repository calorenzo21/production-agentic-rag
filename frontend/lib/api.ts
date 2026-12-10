/** The API, reached through the interface's own server, which forwards /api/v1/* to it. */

export interface ModelList {
  /** OLLAMA_MODEL, which Ollama may not have. */
  default: string;
  /** The models Ollama has that can write an Answer. */
  models: string[];
}

export async function getModels(signal?: AbortSignal): Promise<ModelList> {
  const response = await fetch("/api/v1/models", { signal });
  if (!response.ok) {
    throw new Error(`The API answered ${response.status} for the models`);
  }
  return response.json();
}
