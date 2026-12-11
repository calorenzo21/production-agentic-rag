"use client";

import { type UIEvent, useEffect, useRef } from "react";

/**
 * A scrolling pane that keeps its newest content in view as the content grows: until the reader scrolls up to read, and
 * again once told to follow.
 */
export function useFollow<Pane extends HTMLElement>(content: unknown) {
  const pane = useRef<Pane>(null);
  const following = useRef(true);

  useEffect(() => {
    if (pane.current && following.current) {
      pane.current.scrollTop = pane.current.scrollHeight;
    }
  }, [content]);

  function onScroll(event: UIEvent<Pane>) {
    const { scrollHeight, scrollTop, clientHeight } = event.currentTarget;
    following.current = scrollHeight - scrollTop - clientHeight < 48;
  }

  function follow() {
    following.current = true;
  }

  return { pane, onScroll, follow };
}
