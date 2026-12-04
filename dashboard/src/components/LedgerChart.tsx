"use client";

import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { POLICY_COLOR, POLICY_ORDER, type PolicySet } from "@/lib/format";
import { TOOLTIP_STYLE } from "@/components/WrmsseChart";

export type LedgerEntry = {
  policySet: string;
  onHand: (number | null)[];
  pipeline: (number | null)[];
  order: (number | null)[];
  lost: (number | null)[];
};

type Row = Record<string, number | string>;

function LedgerTooltip({
  active,
  payload,
  sets,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ payload: Row }>;
  sets: PolicySet[];
}) {
  const row = payload?.[0]?.payload;
  if (!active || !row) return null;
  return (
    <div className="space-y-1 p-2" style={TOOLTIP_STYLE}>
      <div className="font-semibold">{String(row.fullDate)}</div>
      <div>Demand {Number(row.Demand).toFixed(0)}</div>
      {sets.map((set) => (
        <div key={set} style={{ color: POLICY_COLOR[set] }}>
          {set}: on hand {Number(row[`onHand_${set}`]).toFixed(1)} · lost{" "}
          {Number(row[`lost_${set}`]).toFixed(1)} · ordered {Number(row[`order_${set}`]).toFixed(1)}
        </div>
      ))}
    </div>
  );
}

/** On-hand stock over the scored window under each policy set, behind the demand. */
export default function LedgerChart({
  dates,
  actual,
  ledger,
}: {
  dates: string[];
  actual: (number | null)[];
  ledger: LedgerEntry[];
}) {
  const sets = POLICY_ORDER.filter((set) => ledger.some((l) => l.policySet === set));
  const data: Row[] = dates.map((date, i) => {
    const row: Row = { fullDate: date, date: date.slice(5), Demand: actual[i] ?? 0 };
    for (const set of sets) {
      const entry = ledger.find((l) => l.policySet === set);
      row[`onHand_${set}`] = entry?.onHand[i] ?? 0;
      row[`lost_${set}`] = entry?.lost[i] ?? 0;
      row[`order_${set}`] = entry?.order[i] ?? 0;
    }
    return row;
  });
  return (
    <ResponsiveContainer width="100%" height={340}>
      <ComposedChart data={data} margin={{ left: -16, right: 16 }}>
        <CartesianGrid stroke="#1f2b45" strokeDasharray="3 3" />
        <XAxis dataKey="date" stroke="#8fa3bf" fontSize={11} interval={3} />
        <YAxis stroke="#8fa3bf" fontSize={12} />
        <Tooltip content={<LedgerTooltip sets={sets} />} />
        <Legend />
        <Bar dataKey="Demand" fill="#334155" name="Demand" isAnimationActive={false} />
        {sets.map((set) => (
          <Line
            key={set}
            type="stepAfter"
            dataKey={`onHand_${set}`}
            name={`${set} · on hand`}
            stroke={POLICY_COLOR[set]}
            strokeWidth={2}
            dot={false}
          />
        ))}
      </ComposedChart>
    </ResponsiveContainer>
  );
}
