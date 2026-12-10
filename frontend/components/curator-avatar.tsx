/** The curator's mark: a ring of green light in a dark disc. */
export function CuratorAvatar() {
  return (
    <div
      aria-hidden
      className="grid size-12 shrink-0 place-items-center rounded-full border border-white/10 bg-[radial-gradient(circle,#123a1c,#06100a_70%)] shadow-[0_0_26px_-6px_rgb(88_224_124/0.55)]"
    >
      <div className="grid size-7 place-items-center rounded-full border-[2.5px] border-ember shadow-[0_0_12px_rgb(88_224_124/0.75),inset_0_0_8px_rgb(88_224_124/0.55)]">
        <div className="size-3 rounded-full border-2 border-[#2f9a4c] bg-[#0a2311]" />
      </div>
    </div>
  );
}
