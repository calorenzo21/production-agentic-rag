import { Composer } from "./composer";
import { CuratorAvatar } from "./curator-avatar";
import { Glow } from "./glow";

/** The Conversation the researcher is in, with where they ask its next question. */
export function ConversationPanel() {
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
        aria-label="Answers"
        className="flex-1 overflow-y-auto px-9 py-6"
      >
        <div className="flex items-start gap-4">
          <CuratorAvatar />
          <p className="rounded-3xl rounded-tl-md bg-bubble px-6 py-4 leading-relaxed text-white/85">
            What would you like to know about the Papers?
          </p>
        </div>
      </section>
      <div className="p-3">
        <Composer />
      </div>
    </main>
  );
}
