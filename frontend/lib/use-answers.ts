"use client";

import { useEffect, useRef, useState } from "react";
import { ApiError, type Question, type Source, streamAnswer } from "./api";

/** An Answer in the Conversation, with the question it replies to, as the researcher sees it. */
export type Answer = {
  /** Which of the Answers the researcher asked for it is. */
  id: number;
  question: string;
  text: string;
  /** The Papers it was written from, best first, which come before its text. */
  sources: Source[];
} & (
  | { state: "writing" | "done" | "stopped" }
  /** Failed before it was complete, with the API's fixed message when the API told why. */
  | { state: "failed"; error: string }
);

/** What the researcher is shown when an Answer could not be completed and the API did not tell why. */
const incomplete = "The Answer could not be completed.";

/** The Answers the researcher has asked for, each written as /stream delivers it. */
export function useAnswers() {
  const [answers, setAnswers] = useState<Answer[]>([]);
  const request = useRef<AbortController>(null);
  const asked = useRef(0);

  useEffect(() => () => request.current?.abort(), []);

  async function ask(question: Question) {
    const id = asked.current++;
    const controller = new AbortController();
    request.current = controller;
    const update = (change: (answer: Answer) => Answer) =>
      setAnswers((all) =>
        all.map((answer) => (answer.id === id ? change(answer) : answer)),
      );

    setAnswers((all) => [
      ...all,
      { id, question: question.query, text: "", sources: [], state: "writing" },
    ]);
    try {
      for await (const event of streamAnswer(question, controller.signal)) {
        if ("chunk" in event) {
          update((answer) => ({ ...answer, text: answer.text + event.chunk }));
        } else if ("done" in event) {
          update((answer) => ({
            ...answer,
            text: event.answer,
            state: "done",
          }));
        } else if ("sources" in event) {
          update((answer) => ({ ...answer, sources: event.sources }));
        } else {
          update((answer) => ({
            ...answer,
            state: "failed",
            error: event.error,
          }));
        }
      }
      // A stream that ends with neither the whole Answer nor an error leaves it incomplete.
      update((answer) =>
        answer.state === "writing"
          ? { ...answer, state: "failed", error: incomplete }
          : answer,
      );
    } catch (error) {
      update((answer) =>
        controller.signal.aborted
          ? { ...answer, state: "stopped" }
          : {
              ...answer,
              state: "failed",
              // Otherwise the interface's server could not be reached, or the stream broke off.
              error: error instanceof ApiError ? error.message : incomplete,
            },
      );
    }
  }

  /** Cancel the Answer being written, which the API then neither finishes nor saves. */
  function stop() {
    request.current?.abort();
  }

  const writing = answers.some((answer) => answer.state === "writing");

  return { answers, writing, ask, stop };
}
