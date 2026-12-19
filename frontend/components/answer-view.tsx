import type { Answer } from "@/lib/use-conversation";
import { AnswerText } from "./answer-text";
import { CopyButton } from "./copy-button";
import { CuratorAvatar } from "./curator-avatar";
import { ResearcherAvatar } from "./researcher-avatar";
import { SearchNote } from "./search-note";
import { SourceList } from "./source-list";
import { StepList } from "./step-list";

/** An Answer under the question it replies to, with the agent's steps above it, and its Sources. */
export function AnswerView({ answer }: { answer: Answer }) {
  return (
    <>
      <div className="flex items-end justify-end gap-4">
        <p className="max-w-[min(42rem,80%)] rounded-3xl rounded-br-md bg-linear-to-br from-[#3b5a3d] to-[#5d6f34] px-6 py-4 leading-relaxed wrap-break-word whitespace-pre-wrap text-white/95 shadow-[0_18px_40px_-24px_rgb(0_0_0/0.9)]">
          {answer.question}
        </p>
        <ResearcherAvatar />
      </div>
      {/* Why a follow-up found these Sources: it was searched as a question of its own. */}
      {answer.searchQuery !== undefined &&
        answer.searchQuery !== answer.question && (
          <p className="-mt-4 mr-16 ml-auto max-w-[min(42rem,80%)] text-right text-xs leading-relaxed text-white/45">
            Searched as: {answer.searchQuery}
          </p>
        )}
      <article
        aria-label="Answer"
        aria-busy={answer.state === "writing"}
        className="flex items-start gap-4"
      >
        <CuratorAvatar />
        <div className="max-w-[46rem] min-w-0 flex-1">
          {answer.steps && answer.steps.length > 0 && (
            <StepList steps={answer.steps} answerBegun={answer.text !== ""} />
          )}
          <div className="w-fit max-w-full space-y-3 rounded-3xl rounded-tl-md bg-bubble px-6 py-4 leading-relaxed text-white/85">
            {answer.text ? (
              <AnswerText text={answer.text} sources={answer.sources} />
            ) : (
              answer.state === "writing" && <Writing />
            )}
            {answer.state === "stopped" && (
              <p className="text-sm text-white/45">Stopped</p>
            )}
            {answer.state === "failed" && (
              <p role="alert" className="text-sm text-[#f4b39b]">
                {answer.error}
              </p>
            )}
          </div>
          {answer.search && <SearchNote search={answer.search} />}
          {answer.sources.length > 0 && <SourceList sources={answer.sources} />}
          {answer.state === "done" && (
            <div className="mt-3">
              <CopyButton text={answer.text} />
            </div>
          )}
        </div>
      </article>
    </>
  );
}

/** That the curator is writing, until the Answer's first piece of text arrives. */
function Writing() {
  return (
    <span aria-hidden className="flex gap-1.5 py-2">
      {[0, 200, 400].map((delay) => (
        <span
          key={delay}
          className="size-2 animate-pulse rounded-full bg-ember/80"
          style={{ animationDelay: `${delay}ms` }}
        />
      ))}
    </span>
  );
}
