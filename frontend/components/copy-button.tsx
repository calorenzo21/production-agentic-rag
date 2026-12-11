"use client";

import { useEffect, useState } from "react";
import { CheckIcon, CopyIcon } from "./icons";

/** Copies an Answer's text, as Markdown, and shows that it did for a moment. */
export function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 2000);
    return () => clearTimeout(timer);
  }, [copied]);

  return (
    <button
      type="button"
      aria-label="Copy"
      title={copied ? "Copied" : "Copy"}
      onClick={() =>
        navigator.clipboard.writeText(text).then(() => setCopied(true))
      }
      className="glass grid size-10 place-items-center rounded-full text-white/70 transition-colors hover:text-white"
    >
      {copied ? (
        <CheckIcon className="size-4.5 text-ember" />
      ) : (
        <CopyIcon className="size-4.5" />
      )}
    </button>
  );
}
