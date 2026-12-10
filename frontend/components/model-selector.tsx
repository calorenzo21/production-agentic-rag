import type { ModelChoice } from "@/lib/use-models";
import { ChevronDownIcon, ModelIcon } from "./icons";

export function ModelSelector({
  choice,
  onChoose,
}: {
  choice: ModelChoice;
  onChoose: (model: string) => void;
}) {
  return (
    <div className="relative flex h-14 items-center gap-2.5 rounded-full border border-white/10 bg-black/35 pr-10 pl-4 transition-colors focus-within:border-white/25 hover:border-white/20">
      <ModelIcon className="size-5 shrink-0 text-ember" />
      <label htmlFor="model" className="sr-only">
        Model
      </label>
      <select
        id="model"
        value={choice.status === "ready" ? choice.chosen : ""}
        onChange={(event) => onChoose(event.target.value)}
        disabled={choice.status !== "ready"}
        className="max-w-48 cursor-pointer appearance-none truncate bg-transparent text-sm text-white/85 outline-none disabled:cursor-default disabled:text-white/45 [&_option]:bg-[#0d1410]"
      >
        {choice.status === "ready" ? (
          choice.models.map((model) => <option key={model}>{model}</option>)
        ) : (
          <option value="">
            {choice.status === "loading"
              ? "Loading models…"
              : "No model available"}
          </option>
        )}
      </select>
      <ChevronDownIcon className="pointer-events-none absolute right-4 size-4 text-white/55" />
    </div>
  );
}
