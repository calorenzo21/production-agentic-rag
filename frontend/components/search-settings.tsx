import type { Question } from "@/lib/api";

/** How a question is answered: whether by the agent, and the controls of Gradio's app beside the model. */
export interface Settings {
  /** Whether the agent answers the question, through /stream-agentic, rather than /stream. */
  withAgent: boolean;
  /** How many Chunks the Answer is written from. */
  chunkCount: number;
  /** Whether the Search is by words and meaning, rather than by words alone. */
  byWordsAndMeaning: boolean;
  /** The Categories, as the researcher wrote them: comma-separated, or blank for every Category. */
  categories: string;
}

export const defaultSettings: Settings = {
  withAgent: true,
  chunkCount: 3,
  byWordsAndMeaning: true,
  categories: "",
};

/** The settings as a question carries them to the API. */
export function questionFields(
  settings: Settings,
): Pick<Question, "top_k" | "use_hybrid" | "categories"> {
  const categories = settings.categories
    .split(",")
    .map((category) => category.trim())
    .filter((category) => category !== "");
  return {
    top_k: settings.chunkCount,
    use_hybrid: settings.byWordsAndMeaning,
    // None, rather than an empty list, for the Chunks of every Category.
    categories: categories.length > 0 ? categories : undefined,
  };
}

/** The controls of how the next question is answered. */
export function SearchSettings({
  id,
  hidden,
  settings,
  onChange,
}: {
  id: string;
  hidden: boolean;
  settings: Settings;
  onChange: (settings: Settings) => void;
}) {
  const change = (change: Partial<Settings>) =>
    onChange({ ...settings, ...change });

  return (
    <fieldset
      id={id}
      hidden={hidden}
      className="mt-4 flex flex-wrap items-center gap-3"
    >
      <legend className="sr-only">Settings</legend>
      <Switch
        id="with-agent"
        label="Agent"
        checked={settings.withAgent}
        onChange={(withAgent) => change({ withAgent })}
      />
      <div className={pill}>
        <label htmlFor="chunks" className="text-sm text-white/70">
          Chunks
        </label>
        <input
          id="chunks"
          type="range"
          // As many as the API takes.
          min={1}
          max={10}
          step={1}
          value={settings.chunkCount}
          onChange={(event) =>
            change({ chunkCount: Number(event.target.value) })
          }
          className="w-28 cursor-pointer accent-ember"
        />
        <output
          htmlFor="chunks"
          className="w-5 text-right text-sm text-white/90 tabular-nums"
        >
          {settings.chunkCount}
        </output>
      </div>
      <Switch
        id="by-words-and-meaning"
        label="Search by words and meaning"
        checked={settings.byWordsAndMeaning}
        onChange={(byWordsAndMeaning) => change({ byWordsAndMeaning })}
      />
      <div className={`${pill} min-w-60 flex-1`}>
        <label htmlFor="categories" className="text-sm text-white/70">
          Categories
        </label>
        <input
          id="categories"
          type="text"
          value={settings.categories}
          onChange={(event) => change({ categories: event.target.value })}
          placeholder="All, or cs.AI, cs.LG"
          className="min-w-0 flex-1 bg-transparent text-sm text-white/90 outline-none placeholder:text-white/40"
        />
      </div>
    </fieldset>
  );
}

/** A control that is on or off, named by its label. */
function Switch({
  id,
  label,
  checked,
  onChange,
}: {
  id: string;
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <div className={pill}>
      <span id={id} className="text-sm text-white/70">
        {label}
      </span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-labelledby={id}
        onClick={() => onChange(!checked)}
        className="group relative h-6 w-11 shrink-0 cursor-pointer rounded-full bg-white/15 transition-colors aria-checked:bg-ember/80"
      >
        <span className="absolute top-0.5 left-0.5 size-5 rounded-full bg-white/90 shadow transition-transform group-aria-checked:translate-x-5" />
      </button>
    </div>
  );
}

const pill =
  "flex h-14 items-center gap-3 rounded-full border border-white/10 bg-black/35 px-5 transition-colors focus-within:border-white/25 hover:border-white/20";
