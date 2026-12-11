/** The course's example questions, which Gradio's app offers to start from. */
const examples = [
  "What are transformers in machine learning?",
  "How do convolutional neural networks work?",
  "What is attention mechanism in deep learning?",
  "Explain reinforcement learning algorithms",
  "What are the latest developments in NLP?",
];

/**
 * Questions the researcher can start from. Choosing one writes it as the question, for them to change or send as it
 * is, as Gradio's examples fill its question.
 */
export function ExampleQuestions({
  onChoose,
}: {
  onChoose: (question: string) => void;
}) {
  return (
    <ul aria-label="Example questions" className="flex flex-wrap gap-2.5 pl-16">
      {examples.map((example) => (
        <li key={example}>
          <button
            type="button"
            onClick={() => onChoose(example)}
            className="cursor-pointer rounded-full border border-white/10 bg-black/35 px-4 py-2 text-left text-sm text-white/75 transition-colors hover:border-white/25 hover:text-white/95"
          >
            {example}
          </button>
        </li>
      ))}
    </ul>
  );
}
