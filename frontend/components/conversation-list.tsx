import { Glow } from "./glow";
import { ConversationIcon, PlusIcon } from "./icons";

/** The researcher's Conversations, to reopen one or start another. */
export function ConversationList() {
  return (
    <aside
      aria-labelledby="conversations-heading"
      className="glass hidden w-[23rem] shrink-0 flex-col overflow-hidden rounded-[2.25rem] md:flex xl:w-[25rem]"
    >
      <Glow className="inset-x-0 -top-28 h-96 bg-[radial-gradient(ellipse_at_center,rgb(122_168_104/0.5),transparent_68%)]" />
      <header className="flex items-center justify-between gap-3 px-7 pt-8">
        <h2
          id="conversations-heading"
          className="text-[1.65rem] font-medium tracking-tight"
        >
          Conversations
        </h2>
        <button
          type="button"
          aria-label="New Conversation"
          disabled
          className="flex h-12 items-center gap-2 rounded-full border border-white/10 bg-black/85 pr-5 pl-4 text-sm font-medium transition-colors hover:border-white/25 disabled:cursor-not-allowed disabled:text-white/60 disabled:hover:border-white/10"
        >
          <PlusIcon className="size-5" />
          New
        </button>
      </header>
      <div className="flex flex-1 flex-col items-center justify-center px-10 pb-16 text-center">
        <div className="grid size-14 place-items-center rounded-full border border-white/10 bg-black/40">
          <ConversationIcon className="size-6 text-white/80" />
        </div>
        <p className="mt-5 text-white/85">No Conversations yet</p>
        <p className="mt-1.5 text-sm leading-relaxed text-white/45">
          Ask a question to start one. It stays here to reopen.
        </p>
      </div>
    </aside>
  );
}
