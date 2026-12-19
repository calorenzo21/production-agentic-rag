"use client";

import { useEffect, useRef, useState } from "react";
import {
  type Question,
  type ReasoningStep,
  type SavedAnswer,
  type SearchMode,
  type Source,
  getConversation,
  isConversationGone,
  messageOf,
  streamAnswer,
} from "./api";

/** An Answer in the Conversation, with the question it replies to, as the researcher sees it. */
export type Answer = {
  /** Which of the Answers shown it is, so that what arrives for it finds it. */
  id: number;
  question: string;
  /** The question the Search used, once the API reports it: for a follow-up, the standalone question it was rewritten into. */
  searchQuery?: string;
  text: string;
  /** The Papers it was written from, best first, which come before its text. */
  sources: Source[];
  /** How its Search ran, which comes with its Sources, or none when no Search ran, as for the agent's refusal. */
  search?: Search;
  /** The steps the agent took, as they arrive before its Sources, or none when it was written without the agent. */
  steps?: ReasoningStep[];
} & (
  | { state: "writing" | "done" | "stopped" }
  /** Failed before it was complete, with the API's fixed message when the API told why. */
  | { state: "failed"; error: string }
);

/** How an Answer's Search ran, and how many Chunks the Answer was written from. */
export interface Search {
  mode: SearchMode;
  /** Whether the question asked for a Search by words and meaning, so that `bm25` tells of a fallback to words alone. */
  useHybrid: boolean;
  /** None for an Answer saved before the API saved how many Chunks it used. */
  chunksUsed: number | null;
}

/** How the Answer's Search ran, as the API reports it, or none when no Search ran, whose mode the API reports as null. */
function searchOf(
  mode: SearchMode | null,
  useHybrid: boolean,
  chunksUsed: number | null,
): Search | undefined {
  return mode === null ? undefined : { mode, useHybrid, chunksUsed };
}

/** What the researcher is shown when an Answer could not be completed and the API did not tell why. */
const incomplete = "The Answer could not be completed.";

/**
 * The Conversation the researcher is in, with its Answers, each written as /stream delivers it, or /stream-agentic with
 * the agent's steps before it.
 *
 * @param onChange called when the Conversations the API holds have changed: once an Answer is complete, which the API
 *   saved before saying so, or once the Conversation turns out to have been deleted elsewhere
 */
export function useConversation(onChange: () => void) {
  /** Until its first Answer is complete, none: the next question starts a Conversation. */
  const [conversationId, setConversationId] = useState<string>();
  /** The same, for what is done once the API answers, by when the researcher may be in another. */
  const current = useRef<string>(undefined);
  const [answers, setAnswers] = useState<Answer[]>([]);
  /** Why the Conversation the researcher chose could not be opened or continued, when it could not. */
  const [conversationError, setConversationError] = useState<string>();
  /** The Answer being written. */
  const request = useRef<AbortController>(null);
  /** The Conversation being opened. */
  const opening = useRef<AbortController>(null);
  /** How many Answers have been shown, which numbers the next. */
  const numbered = useRef(0);

  useEffect(
    () => () => {
      request.current?.abort();
      opening.current?.abort();
    },
    [],
  );

  function enter(id: string | undefined) {
    current.current = id;
    setConversationId(id);
  }

  /** Ask the question in the Conversation, answered by the agent or not. */
  async function ask(question: Question, withAgent: boolean) {
    const id = numbered.current++;
    const controller = new AbortController();
    request.current = controller;
    const update = (change: (answer: Answer) => Answer) =>
      setAnswers((all) =>
        all.map((answer) => (answer.id === id ? change(answer) : answer)),
      );

    setConversationError(undefined);
    setAnswers((all) => [
      ...all,
      { id, question: question.query, text: "", sources: [], state: "writing" },
    ]);
    // The Conversation the question continues or starts, which the next continues once the Answer is complete.
    let placedIn = conversationId;
    try {
      for await (const event of streamAnswer(
        { ...question, conversation_id: conversationId },
        withAgent,
        controller.signal,
      )) {
        // An event read before the request was cancelled, as when the researcher left the Conversation, is not shown.
        controller.signal.throwIfAborted();
        if ("conversation_id" in event) {
          placedIn = event.conversation_id;
          update((answer) => ({ ...answer, searchQuery: event.search_query }));
        }
        if ("step" in event) {
          update((answer) => ({
            ...answer,
            steps: [...(answer.steps ?? []), event],
          }));
        } else if ("chunk" in event) {
          update((answer) => ({ ...answer, text: answer.text + event.chunk }));
        } else if ("done" in event) {
          update((answer) => ({
            ...answer,
            text: event.answer,
            state: "done",
          }));
          enter(placedIn);
          onChange();
        } else if ("sources" in event) {
          update((answer) => ({
            ...answer,
            sources: event.sources,
            search: searchOf(
              event.search_mode,
              question.use_hybrid,
              event.chunks_used,
            ),
          }));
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
      if (!controller.signal.aborted && isConversationGone(error)) {
        leaveGone(error);
        return;
      }
      update((answer) =>
        controller.signal.aborted
          ? { ...answer, state: "stopped" }
          : {
              ...answer,
              state: "failed",
              // Otherwise the interface's server could not be reached, or the stream broke off.
              error: messageOf(error, incomplete),
            },
      );
    }
  }

  /** Cancel the Answer being written, which the API then neither finishes nor saves. */
  function stop() {
    request.current?.abort();
  }

  /**
   * Leave the Conversation for another, or for a new one. An Answer being written is cancelled, as when the researcher
   * leaves the page.
   */
  function leaveFor(id: string | undefined) {
    request.current?.abort();
    opening.current?.abort();
    enter(id);
    setAnswers([]);
    setConversationError(undefined);
  }

  /** Show the Conversation's Answers as they were shown, for the next question to continue it. */
  async function open(id: string) {
    // The researcher is in it already, maybe while an Answer is being written.
    if (id === current.current) return;
    leaveFor(id);
    const controller = new AbortController();
    opening.current = controller;
    let saved: SavedAnswer[];
    try {
      saved = await getConversation(id, controller.signal);
    } catch (error) {
      if (controller.signal.aborted) return;
      if (isConversationGone(error)) {
        leaveGone(error);
        return;
      }
      // The next question starts a new one.
      enter(undefined);
      setConversationError(
        messageOf(error, "The Conversation could not be opened."),
      );
      return;
    }
    const shown: Answer[] = saved.map((answer) => ({
      id: numbered.current++,
      question: answer.question,
      searchQuery: answer.search_query,
      text: answer.text,
      sources: answer.sources,
      search: searchOf(
        answer.search_mode,
        answer.use_hybrid,
        answer.chunks_used,
      ),
      steps: answer.reasoning_steps ?? undefined,
      state: "done",
    }));
    // Before any the researcher asked for while it opened.
    setAnswers((since) => [...shown, ...since]);
  }

  /**
   * Leave the Conversation the API no longer holds, as one deleted elsewhere, for a new one, telling the researcher why.
   * The list no longer shows it.
   */
  function leaveGone(error: unknown) {
    leaveFor(undefined);
    setConversationError(messageOf(error, "Conversation not found"));
    onChange();
  }

  /** Leave the Conversation for a new one, which the next question starts. */
  function startNew() {
    leaveFor(undefined);
  }

  /** The Conversation was deleted: the researcher, when in it, is left in a new one, as it can no longer be continued. */
  function forget(id: string) {
    if (id === current.current) startNew();
  }

  const writing = answers.some((answer) => answer.state === "writing");

  return {
    conversationId,
    answers,
    conversationError,
    writing,
    ask,
    stop,
    open,
    startNew,
    forget,
  };
}
