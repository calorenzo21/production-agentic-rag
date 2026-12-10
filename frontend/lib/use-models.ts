"use client";

import { useEffect, useState } from "react";
import { getModels } from "./api";

export type ModelChoice =
  | { status: "loading" }
  | { status: "unavailable" }
  | { status: "ready"; models: string[]; chosen: string };

/** The models a question can ask for, as the API lists them, with the one the next question will ask for. */
export function useModels() {
  const [choice, setChoice] = useState<ModelChoice>({ status: "loading" });

  useEffect(() => {
    const controller = new AbortController();
    getModels(controller.signal).then(
      ({ default: preferred, models }) =>
        setChoice(
          models.length === 0
            ? { status: "unavailable" }
            : {
                status: "ready",
                models,
                // Ollama may not have the default, as when OLLAMA_MODEL was never pulled.
                chosen: models.includes(preferred) ? preferred : models[0],
              },
        ),
      () => {
        if (!controller.signal.aborted) setChoice({ status: "unavailable" });
      },
    );
    return () => controller.abort();
  }, []);

  function choose(model: string) {
    setChoice((current) =>
      current.status === "ready" ? { ...current, chosen: model } : current,
    );
  }

  return { choice, choose };
}
