import { useId } from "react";
import type { Source } from "@/lib/api";
import { PaperIcon } from "./icons";

/** The Papers an Answer was written from, best first, each linked to the PDF of the Version the curator holds. */
export function SourceList({ sources }: { sources: Source[] }) {
  const heading = useId();

  return (
    <div className="mt-4">
      <h3
        id={heading}
        className="mb-2.5 pl-1 text-xs font-medium tracking-[0.14em] text-white/45 uppercase"
      >
        Sources
      </h3>
      <ul aria-labelledby={heading} className="grid gap-2.5 sm:grid-cols-2">
        {sources.map((source) => (
          <li
            key={source.arxiv_id}
            className="glass flex items-start gap-3 rounded-2xl px-4 py-3.5"
          >
            <PaperIcon className="mt-0.5 size-4.5 shrink-0 text-ember" />
            <div className="min-w-0">
              <a
                href={source.pdf_url}
                target="_blank"
                rel="noreferrer"
                className="line-clamp-2 text-sm leading-snug font-medium text-white/90 transition-colors hover:text-sprout"
              >
                {source.title}
              </a>
              <p className="mt-1 text-xs text-white/45">
                arXiv:{source.arxiv_id}
              </p>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
