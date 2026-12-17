"use client";

import { useConversation } from "@/lib/use-conversation";
import { useConversationList } from "@/lib/use-conversation-list";
import { useFollow } from "@/lib/use-follow";
import { ConversationList } from "./conversation-list";
import { ConversationPanel } from "./conversation-panel";

/** The researcher's Conversations, beside the one they are in. */
export function Conversations() {
  const { listing, refresh, remove } = useConversationList();
  // The list shows the Conversation once its first Answer is saved, the most recently active first, and no longer once
  // it turns out to have been deleted elsewhere.
  const conversation = useConversation(refresh);
  // The newest text stays in view as it arrives, until the researcher scrolls up to read, and again once they ask or
  // come to another Conversation.
  const { pane, onScroll, follow } = useFollow<HTMLElement>(
    conversation.answers,
  );

  return (
    <>
      <ConversationList
        listing={listing}
        openId={conversation.conversationId}
        onOpen={(id) => {
          follow();
          conversation.open(id);
        }}
        onStartNew={() => {
          follow();
          conversation.startNew();
        }}
        onDelete={async (id) => {
          if (await remove(id)) conversation.forget(id);
        }}
      />
      <ConversationPanel
        answers={conversation.answers}
        isNew={conversation.conversationId === undefined}
        conversationError={conversation.conversationError}
        writing={conversation.writing}
        pane={pane}
        onScroll={onScroll}
        onAsk={(question, withAgent) => {
          follow();
          conversation.ask(question, withAgent);
        }}
        onStop={conversation.stop}
      />
    </>
  );
}
