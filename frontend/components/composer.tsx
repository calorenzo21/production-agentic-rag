"use client";

import { useModels } from "@/lib/use-models";
import { SendIcon } from "./icons";
import { ModelSelector } from "./model-selector";

/** Where the researcher writes a question and chooses how it is answered. */
export function Composer() {
  const { choice, choose } = useModels();

  return (
    <form className="glass rounded-[2rem] px-6 pt-5 pb-4">
      <label htmlFor="question" className="sr-only">
        Question
      </label>
      <textarea
        id="question"
        rows={2}
        placeholder="Ask a question about the Papers…"
        className="block w-full resize-none bg-transparent text-base leading-relaxed text-white/90 caret-[#9fe07a] outline-none placeholder:text-white/45"
      />
      <div className="mt-5 flex items-center justify-between gap-3">
        <ModelSelector choice={choice} onChoose={choose} />
        <button
          type="submit"
          aria-label="Send"
          disabled
          className="grid size-14 shrink-0 place-items-center rounded-full bg-linear-to-br from-sprout to-spring text-[#07140b] shadow-[0_0_28px_-6px_rgb(120_220_120/0.7)] transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-75 disabled:hover:brightness-100"
        >
          <SendIcon className="size-6" />
        </button>
      </div>
    </form>
  );
}
