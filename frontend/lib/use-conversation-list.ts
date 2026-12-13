"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  type ConversationSummary,
  deleteConversation,
  listConversations,
  messageOf,
} from "./api";

export interface ConversationListing {
  /** Until the API first lists them, none. */
  conversations?: ConversationSummary[];
  /** When they were last listed, from which their times are told. */
  listedAt?: number;
  /** Why the API could not list them, or delete one, when it could not. */
  error?: string;
}

/** The researcher's Conversations, as the API lists them, the most recently active first. */
export function useConversationList() {
  const [listing, setListing] = useState<ConversationListing>({});
  const request = useRef<AbortController>(null);

  /** List them again, as once an Answer is saved. */
  const refresh = useCallback(async () => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    try {
      const conversations = await listConversations(controller.signal);
      setListing({ conversations, listedAt: Date.now() });
    } catch (error) {
      if (controller.signal.aborted) return;
      // Those listed before stay, as they were.
      setListing((listing) => ({
        ...listing,
        error: messageOf(error, "The Conversations could not be listed."),
      }));
    }
  }, []);

  useEffect(() => {
    refresh();
    return () => request.current?.abort();
  }, [refresh]);

  /**
   * Delete the Conversation, which leaves the list once the API has deleted it.
   *
   * @returns whether the API deleted it, or no longer held it
   */
  async function remove(id: string) {
    try {
      await deleteConversation(id);
    } catch (error) {
      setListing((listing) => ({
        ...listing,
        error: messageOf(error, "The Conversation could not be deleted."),
      }));
      return false;
    }
    setListing((listing) => ({
      ...listing,
      conversations: listing.conversations?.filter(
        (conversation) => conversation.id !== id,
      ),
      error: undefined,
    }));
    // In place of a listing already asked for, which may still hold it.
    refresh();
    return true;
  }

  return { listing, refresh, remove };
}
