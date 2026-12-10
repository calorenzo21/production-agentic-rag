/** A soft green light behind the glass, placed, sized and coloured by its className. */
export function Glow({ className }: { className: string }) {
  return (
    <div
      aria-hidden
      className={`pointer-events-none absolute -z-10 rounded-full ${className}`}
    />
  );
}
