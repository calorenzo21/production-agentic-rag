import type { Element, ElementContent, Root } from "hast";
import Markdown, { type Options } from "react-markdown";
import type { Source } from "@/lib/api";

/**
 * An [arXiv:id], as the model is asked to cite a Paper, or an [i. arXiv:id], as the prompt numbers the Chunks, which the
 * model often copies instead.
 */
const arxivId = /\[(?:\d+\. )?arXiv:([^\]\s]+)\]/g;

/**
 * An Answer's text, rendered as Markdown, with each [arXiv:id] of its Sources linked to its PDF. Raw HTML in it is shown
 * as the text the model wrote, never as markup, as react-markdown does.
 */
export function AnswerText({
  text,
  sources,
}: {
  text: string;
  sources: Source[];
}) {
  const pdfs = new Map(
    sources.map((source) => [source.arxiv_id, source.pdf_url]),
  );
  const options: Options = {
    rehypePlugins: [
      () => (tree: Root) => {
        for (const child of tree.children) {
          if (child.type === "element") linkSources(child, pdfs);
        }
      },
    ],
    components: {
      // A PDF, or any page the Answer links to, opens beside the Conversation, which goes on.
      a: ({ href, children }) => (
        <a href={href} target="_blank" rel="noreferrer">
          {children}
        </a>
      ),
    },
  };

  return (
    <div className="space-y-3 wrap-break-word [&_:is(h1,h2,h3,h4)]:font-semibold [&_:is(h1,h2,h3,h4)]:text-white [&_a]:text-sprout [&_a]:underline [&_a]:decoration-sprout/40 [&_a]:underline-offset-3 [&_a:hover]:decoration-sprout [&_blockquote]:border-l-2 [&_blockquote]:border-white/20 [&_blockquote]:pl-4 [&_blockquote]:text-white/65 [&_code]:rounded-md [&_code]:bg-black/40 [&_code]:px-1.5 [&_code]:py-0.5 [&_code]:text-[0.9em] [&_li]:mt-1.5 [&_li]:pl-1 [&_ol]:list-decimal [&_ol]:pl-5 [&_pre]:overflow-x-auto [&_pre]:rounded-xl [&_pre]:bg-black/40 [&_pre]:p-4 [&_pre_code]:bg-transparent [&_pre_code]:p-0 [&_strong]:font-semibold [&_strong]:text-white [&_ul]:list-disc [&_ul]:pl-5">
      <Markdown {...options}>{text}</Markdown>
    </div>
  );
}

/**
 * Within the element, each [arXiv:id] of a Source linked to its PDF. Code is left as written, and so are the Answer's own
 * links, which cannot hold another.
 */
function linkSources(element: Element, pdfs: Map<string, string>) {
  if (["a", "code", "pre"].includes(element.tagName)) return;
  element.children = element.children.flatMap((child) => {
    if (child.type === "text") return linked(child.value, pdfs);
    if (child.type === "element") linkSources(child, pdfs);
    return [child];
  });
}

/**
 * The text, with each [arXiv:id] of a Source linked to its PDF. An ID that is not among the Sources, as one the model
 * made up, stays plain text, so that it does not look like a Source.
 */
function linked(text: string, pdfs: Map<string, string>): ElementContent[] {
  const pieces: ElementContent[] = [];
  let from = 0;
  for (const match of text.matchAll(arxivId)) {
    const pdf = pdfs.get(match[1]);
    if (pdf === undefined) continue;
    pieces.push(
      { type: "text", value: text.slice(from, match.index) },
      {
        type: "element",
        tagName: "a",
        properties: { href: pdf },
        children: [{ type: "text", value: match[0] }],
      },
    );
    from = match.index + match[0].length;
  }
  pieces.push({ type: "text", value: text.slice(from) });
  return pieces;
}
