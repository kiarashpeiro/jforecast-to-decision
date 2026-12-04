/** Stacked bar of the cost mix (holding / ordering / shortage) — pure CSS. */

const PARTS = [
  { key: "holding", label: "Holding", color: "#38bdf8" },
  { key: "ordering", label: "Ordering", color: "#a78bfa" },
  { key: "shortage", label: "Shortage", color: "#f87171" },
] as const;

export default function CostShareBar({
  holding,
  ordering,
  shortage,
}: {
  holding: number | null;
  ordering: number | null;
  shortage: number | null;
}) {
  const shares = { holding, ordering, shortage };
  const total = PARTS.reduce((sum, p) => sum + (shares[p.key] ?? 0), 0);
  if (!(total > 0)) return <span className="text-[#8fa3bf]">—</span>;
  return (
    <div className="flex items-center gap-3">
      <div className="flex h-2.5 w-40 overflow-hidden rounded-full bg-[#0b1120]">
        {PARTS.map((part) => {
          const width = ((shares[part.key] ?? 0) / total) * 100;
          return width > 0 ? (
            <div key={part.key} style={{ width: `${width}%`, background: part.color }} />
          ) : null;
        })}
      </div>
      <span className="text-xs tabular-nums text-[#8fa3bf]">
        {PARTS.map((p) => `${p.label} ${(((shares[p.key] ?? 0) / total) * 100).toFixed(0)}%`).join(
          " · ",
        )}
      </span>
    </div>
  );
}
