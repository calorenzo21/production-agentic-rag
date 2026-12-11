"use client";

import { type FormEvent, useState } from "react";
import type { Question } from "@/lib/api";
import { useModels } from "@/lib/use-models";
import { SendIcon, StopIcon } from "./icons";
import { ModelSelector } from "./model-selector";

/** Where the researcher writes a question and chooses how it is answered. */
export function Composer({
  writing,
  onAsk,
  onStop,
}: {
  /** Whether an Answer is being written, during which Stop takes Send's place, so that no other question is sent. */
  writing: boolean;
  onAsk: (question: Question) => void;
  onStop: () => void;
}) {
  const { choice, choose } = useModels();
  const [query, setQuery] = useState("");
  const canSend = query.trim() !== "";

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!canSend) return;
    onAsk({
      query: query.trim(),
      // When the API lists no model, it still answers with its default, or tells why it cannot.
      model: choice.status === "ready" ? choice.chosen : undefined,
    });
    setQuery("");
  }

  return (
    <form onSubmit={submit} className="glass rounded-[2rem] px-6 pt-5 pb-4">
      <label htmlFor="question" className="sr-only">
        Question
      </label>
      <textarea
        id="question"
        rows={2}
        // As long as the API takes a question.
        maxLength={1000}
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        placeholder="Ask a question about the Papers…"
        className="block w-full resize-none bg-transparent text-base leading-relaxed text-white/90 caret-[#9fe07a] outline-none placeholder:text-white/45"
      />
      <div className="mt-5 flex items-center justify-between gap-3">
        <ModelSelector choice={choice} onChoose={choose} />
        {writing ? (
          <button
            type="button"
            aria-label="Stop"
            onClick={onStop}
            className="grid size-14 shrink-0 place-items-center rounded-full border border-white/15 bg-black/50 text-white/90 transition-colors hover:border-white/30"
          >
            <StopIcon className="size-5" />
          </button>
        ) : (
          <button
            type="submit"
            aria-label="Send"
            disabled={!canSend}
            className="grid size-14 shrink-0 place-items-center rounded-full bg-linear-to-br from-sprout to-spring text-[#07140b] shadow-[0_0_28px_-6px_rgb(120_220_120/0.7)] transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-75 disabled:hover:brightness-100"
          >
            <SendIcon className="size-6" />
          </button>
        )}
      </div>
    </form>
  );
}
