import { PersonIcon } from "./icons";

/** The researcher's mark: anyone's, as the interface has no users. */
export function ResearcherAvatar() {
  return (
    <div
      aria-hidden
      className="glass grid size-12 shrink-0 place-items-center rounded-full"
    >
      <PersonIcon className="size-5 text-white/75" />
    </div>
  );
}
