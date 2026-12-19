import type { Search } from "@/lib/use-conversation";

/**
 * How the Answer's Search matched, and how many Chunks the Answer was written from, as Gradio's "Search Info" says. For
 * example: Searched by words and meaning · 3 Chunks used. A Search by words and meaning that fell back to words alone,
 * as when Jina fails, stands out, so that its Answer does not look like any other. An Answer saved before the API saved
 * how many Chunks it used shows how its Search matched alone.
 */
export function SearchNote({ search }: { search: Search }) {
  const fellBack = search.useHybrid && search.mode === "bm25";

  return (
    <p
      role="note"
      aria-label="Search"
      className="mt-3 pl-1 text-xs text-white/45"
    >
      {fellBack ? (
        <span
          title="The Search by words and meaning failed, so the Answer was written from a Search by words alone."
          className="text-[#f4b39b]"
        >
          Fell back to words alone
        </span>
      ) : (
        `Searched by ${search.mode === "hybrid" ? "words and meaning" : "words alone"}`
      )}
      {search.chunksUsed !== null && ` · ${chunksUsed(search.chunksUsed)}`}
    </p>
  );
}

/** How many Chunks the Answer was written from, as the note says it. */
function chunksUsed(count: number) {
  return count === 1 ? "1 Chunk used" : `${count} Chunks used`;
}
