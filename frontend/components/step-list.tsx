"use client";

import { useId, useState } from "react";
import type { ReasoningStep } from "@/lib/api";
import { ChevronDownIcon } from "./icons";

/**
 * The steps the agent took to the Answer, in order, in a compact list. For example: In scope (82) → Searched: 3 Chunks →
 * Not suitable → Rephrased: “…” → Searched again: 2 Chunks → Suitable.
 *
 * Open while the agent works, so that the researcher sees what it is doing, and collapsed once the Answer's text begins,
 * so that they do not push it out of view. The researcher can open or collapse them with a click, though once the text
 * begins they collapse, whatever was chosen before.
 */
export function StepList({
  steps,
  answerBegun,
}: {
  steps: ReasoningStep[];
  /** Whether the Answer's text has begun, as it has for an Answer of a reopened Conversation. */
  answerBegun: boolean;
}) {
  /** Whether the researcher opened or collapsed them, and whether the Answer's text had begun when they did. */
  const [researcherChoice, setResearcherChoice] = useState<{
    open: boolean;
    answerBegun: boolean;
  }>();
  const open =
    researcherChoice?.answerBegun === answerBegun
      ? researcherChoice.open
      : !answerBegun;
  const button = useId();
  const list = useId();

  return (
    <div className="mb-3">
      <button
        id={button}
        type="button"
        aria-expanded={open}
        aria-controls={list}
        onClick={() => setResearcherChoice({ open: !open, answerBegun })}
        className="group flex cursor-pointer items-center gap-1.5 pl-1 text-xs font-medium tracking-[0.14em] text-white/45 uppercase transition-colors hover:text-white/70"
      >
        Steps
        <ChevronDownIcon className="size-3.5 transition-transform group-aria-expanded:rotate-180" />
      </button>
      <ol
        id={list}
        aria-labelledby={button}
        hidden={!open}
        className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 pl-1 text-sm text-white/65"
      >
        {steps.map((step, index) => (
          <li
            // Steps never move, and two can read alike, as two judgements of the Chunks.
            key={index}
            // The judgement's reasoning, which would crowd the list.
            title={step.step === "grade" ? step.reasoning : undefined}
            className="not-first:before:mr-2 not-first:before:text-ember/70 not-first:before:content-['→']"
          >
            {described(step)}
          </li>
        ))}
      </ol>
    </div>
  );
}

/** The step, as the list shows it. */
function described(step: ReasoningStep) {
  switch (step.step) {
    case "standalone":
      return `Standalone question: “${step.question}”`;
    case "scope":
      return `${step.in_scope ? "In scope" : "Out of scope"} (${step.score})`;
    case "search":
      return `${step.attempt === 1 ? "Searched" : "Searched again"}: ${chunksFound(step.chunks)}`;
    case "grade":
      return step.relevant ? "Suitable" : "Not suitable";
    case "rephrase":
      return `Rephrased: “${step.question}”`;
  }
}

/** How many Chunks a Search found, as the list says it. */
function chunksFound(count: number) {
  if (count === 0) return "no Chunks";
  return count === 1 ? "1 Chunk" : `${count} Chunks`;
}
