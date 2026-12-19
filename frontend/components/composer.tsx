"use client";

import { type FormEvent, type Ref, useId, useState } from "react";
import type { Question } from "@/lib/api";
import { useModels } from "@/lib/use-models";
import { ChevronDownIcon, SendIcon, SettingsIcon, StopIcon } from "./icons";
import { ModelSelector } from "./model-selector";
import {
  SearchSettings,
  defaultSettings,
  questionFields,
} from "./search-settings";

/** Where the researcher writes a question and chooses how it is answered. */
export function Composer({
  query,
  onQueryChange,
  questionRef,
  writing,
  onAsk,
  onStop,
}: {
  /** The question as the researcher is writing it. */
  query: string;
  onQueryChange: (query: string) => void;
  questionRef: Ref<HTMLTextAreaElement>;
  /** Whether an Answer is being written, during which Stop takes Send's place, so that no other question is sent. */
  writing: boolean;
  /** Called with the question, and whether the agent answers it. */
  onAsk: (question: Question, withAgent: boolean) => void;
  onStop: () => void;
}) {
  const { choice, choose } = useModels();
  const [settings, setSettings] = useState(defaultSettings);
  // Closed at first, as Gradio's "Advanced Options" are. Closing them keeps what they hold.
  const [showSettings, setShowSettings] = useState(false);
  const settingsId = useId();
  const canSend = query.trim() !== "";

  function submit(event: FormEvent) {
    event.preventDefault();
    // Without Send, Enter in the Categories still submits the form, as its only text field.
    if (writing || !canSend) return;
    onAsk(
      {
        query: query.trim(),
        // When the API lists no model, it still answers with its default, or tells why it cannot.
        model: choice.status === "ready" ? choice.chosen : undefined,
        ...questionFields(settings),
      },
      settings.withAgent,
    );
    onQueryChange("");
  }

  return (
    <form onSubmit={submit} className="glass rounded-[2rem] px-6 pt-5 pb-4">
      <label htmlFor="question" className="sr-only">
        Question
      </label>
      <textarea
        ref={questionRef}
        id="question"
        rows={2}
        // As long as the API takes a question.
        maxLength={1000}
        value={query}
        onChange={(event) => onQueryChange(event.target.value)}
        placeholder="Ask a question about the Papers…"
        className="block w-full resize-none bg-transparent text-base leading-relaxed text-white/90 caret-[#9fe07a] outline-none placeholder:text-white/45"
      />
      <SearchSettings
        id={settingsId}
        hidden={!showSettings}
        settings={settings}
        onChange={setSettings}
      />
      <div className="mt-5 flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          <ModelSelector choice={choice} onChoose={choose} />
          <button
            type="button"
            aria-expanded={showSettings}
            aria-controls={settingsId}
            onClick={() => setShowSettings((shown) => !shown)}
            className="group flex h-14 shrink-0 cursor-pointer items-center gap-2.5 rounded-full border border-white/10 bg-black/35 px-4 text-sm text-white/85 transition-colors hover:border-white/20 aria-expanded:border-white/25"
          >
            <SettingsIcon className="size-5 text-ember" />
            Settings
            <ChevronDownIcon className="size-4 text-white/55 transition-transform group-aria-expanded:rotate-180" />
          </button>
        </div>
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
