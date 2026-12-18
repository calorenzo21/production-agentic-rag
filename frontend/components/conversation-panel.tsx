"use client";

import { type Ref, type UIEvent, useRef, useState } from "react";
import type { Question } from "@/lib/api";
import type { Answer } from "@/lib/use-conversation";
import { AnswerView } from "./answer-view";
import { Composer } from "./composer";
import { CuratorAvatar } from "./curator-avatar";
import { ExampleQuestions } from "./example-questions";
import { Glow } from "./glow";

/** The Conversation the researcher is in, with where they ask its next question. */
export function ConversationPanel({
  answers,
  isNew,
  conversationError,
  writing,
  pane,
  onScroll,
  onAsk,
  onStop,
}: {
  answers: Answer[];
  /** Whether the Conversation is a new one, which its first question starts. */
  isNew: boolean;
  /** Why the Conversation the researcher chose could not be opened or continued, when it could not. */
  conversationError?: string;
  /** Whether an Answer is being written, during which no other question is sent. */
  writing: boolean;
  /** The pane the Answers scroll in. */
  pane: Ref<HTMLElement>;
  onScroll: (event: UIEvent<HTMLElement>) => void;
  /** Called with the question, and whether the agent answers it. */
  onAsk: (question: Question, withAgent: boolean) => void;
  onStop: () => void;
}) {
  const [query, setQuery] = useState("");
  const questionBox = useRef<HTMLTextAreaElement>(null);

  return (
    <main className="glass flex min-w-0 flex-1 flex-col overflow-hidden rounded-[2.25rem]">
      <Glow className="-top-44 -left-40 size-[30rem] bg-[#87a855]/45 blur-[100px]" />
      <Glow className="-bottom-60 left-[12%] h-[22rem] w-[36rem] bg-[#5b6f2c]/25 blur-[120px]" />
      <header className="px-9 pt-8 pb-4">
        <h1 className="text-[1.65rem] font-medium tracking-tight">
          arXiv Paper Curator
        </h1>
      </header>
      <section
        ref={pane}
        aria-label="Answers"
        onScroll={onScroll}
        className="flex flex-1 flex-col gap-7 overflow-y-auto px-9 py-6"
      >
        <div className="flex items-start gap-4">
          <CuratorAvatar />
          <p className="rounded-3xl rounded-tl-md bg-bubble px-6 py-4 leading-relaxed text-white/85">
            What would you like to know about the Papers?
          </p>
        </div>
        {conversationError && (
          <div className="flex items-start gap-4">
            <CuratorAvatar />
            <p
              role="alert"
              className="rounded-3xl rounded-tl-md bg-bubble px-6 py-4 text-sm leading-relaxed text-[#f4b39b]"
            >
              {conversationError}
            </p>
          </div>
        )}
        {isNew && answers.length === 0 && (
          <ExampleQuestions
            onChoose={(example) => {
              setQuery(example);
              questionBox.current?.focus();
            }}
          />
        )}
        {answers.map((answer) => (
          <AnswerView key={answer.id} answer={answer} />
        ))}
      </section>
      <div className="p-3">
        <Composer
          query={query}
          onQueryChange={setQuery}
          questionRef={questionBox}
          writing={writing}
          onAsk={onAsk}
          onStop={onStop}
        />
      </div>
    </main>
  );
}
