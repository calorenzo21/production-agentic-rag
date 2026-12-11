import type { ConversationListing } from "@/lib/use-conversation-list";
import { Glow } from "./glow";
import { ConversationIcon, PlusIcon, TrashIcon } from "./icons";

/** The researcher's Conversations, to reopen one or start another. */
export function ConversationList({
  listing: { conversations, listedAt = 0, error },
  openId,
  onOpen,
  onStartNew,
  onDelete,
}: {
  listing: ConversationListing;
  /** The Conversation the researcher is in, unless it is new. */
  openId?: string;
  onOpen: (id: string) => void;
  onStartNew: () => void;
  onDelete: (id: string) => void;
}) {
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
          onClick={onStartNew}
          className="flex h-12 cursor-pointer items-center gap-2 rounded-full border border-white/10 bg-black/85 pr-5 pl-4 text-sm font-medium transition-colors hover:border-white/25"
        >
          <PlusIcon className="size-5" />
          New
        </button>
      </header>
      {error && (
        <p role="alert" className="mx-7 mt-5 text-sm text-[#f4b39b]">
          {error}
        </p>
      )}
      {conversations && conversations.length > 0 && (
        <ul className="mt-6 flex-1 space-y-1 overflow-y-auto px-4 pb-6">
          {conversations.map((conversation) => (
            <li key={conversation.id} className="group relative">
              <button
                type="button"
                aria-current={conversation.id === openId}
                onClick={() => onOpen(conversation.id)}
                className="block w-full cursor-pointer rounded-2xl py-3 pr-12 pb-8 pl-4 text-left transition-colors hover:bg-white/5 aria-[current=true]:glass"
              >
                <span className="line-clamp-2 text-sm leading-snug text-white/90">
                  {conversation.name}
                </span>
              </button>
              {/* Outside the button, whose name is the Conversation's alone. A click on it reaches the button. */}
              <time
                dateTime={conversation.last_answer_saved_at}
                className="pointer-events-none absolute bottom-3 left-4 text-xs text-white/45"
              >
                {ago(conversation.last_answer_saved_at, listedAt)}
              </time>
              {/* Shown on hover or focus, deleting at once, as a deleted Conversation can be asked again. */}
              <button
                type="button"
                aria-label={`Delete “${conversation.name}”`}
                onClick={() => onDelete(conversation.id)}
                className="absolute top-2.5 right-2.5 grid size-9 cursor-pointer place-items-center rounded-full text-white/55 opacity-0 transition group-hover:opacity-100 hover:bg-white/10 hover:text-[#f4b39b] focus-visible:opacity-100"
              >
                <TrashIcon className="size-4.5" />
              </button>
            </li>
          ))}
        </ul>
      )}
      {conversations?.length === 0 && (
        <div className="flex flex-1 flex-col items-center justify-center px-10 pb-16 text-center">
          <div className="grid size-14 place-items-center rounded-full border border-white/10 bg-black/40">
            <ConversationIcon className="size-6 text-white/80" />
          </div>
          <p className="mt-5 text-white/85">No Conversations yet</p>
          <p className="mt-1.5 text-sm leading-relaxed text-white/45">
            Ask a question to start one. It stays here to reopen.
          </p>
        </div>
      )}
    </aside>
  );
}

const relative = new Intl.RelativeTimeFormat("en", { numeric: "auto" });

/** The units a time ago is told in, each with its length in seconds, the longest first. */
const units: [Intl.RelativeTimeFormatUnit, number][] = [
  ["year", 365 * 24 * 60 * 60],
  ["month", 30 * 24 * 60 * 60],
  ["week", 7 * 24 * 60 * 60],
  ["day", 24 * 60 * 60],
  ["hour", 60 * 60],
  ["minute", 60],
];

/** How long before now the moment was, in whole units, as "5 minutes ago" or "yesterday". */
function ago(moment: string, now: number) {
  const seconds = (Date.parse(moment) - now) / 1000;
  for (const [unit, length] of units) {
    if (-seconds >= length) {
      return relative.format(Math.trunc(seconds / length), unit);
    }
  }
  return "just now";
}
