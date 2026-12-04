"use client";

import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { TOOLTIP_STYLE } from "@/components/WrmsseChart";

export type CurvePoint = {
  uniqueId: string;
  sbClass: string;
  policy: string;
  safetyMultiplier: number;
  shipped: boolean;
  trigger: number;
  batch: number;
  costDay: number;
  holdingDay: number;
  orderingDay: number;
  shortageDay: number;
  fillRate: number | null;
  cycleServiceLevel: number | null;
  avgOnHand: number;
};

/** In-sample expected cost per day by safety-stock multiplier, with the fill rate. */
export default function CostCurveChart({ points }: { points: CurvePoint[] }) {
  const data = points.map((p) => ({
    m: String(p.safetyMultiplier),
    trigger: p.trigger,
    Holding: p.holdingDay,
    Ordering: p.orderingDay,
    Shortage: p.shortageDay,
    "Fill rate %": p.fillRate == null ? null : p.fillRate * 100,
    "Cycle service %": p.cycleServiceLevel == null ? null : p.cycleServiceLevel * 100,
    "Avg on hand": p.avgOnHand,
  }));
  const shipped = points.find((p) => p.shipped);
  return (
    <ResponsiveContainer width="100%" height={380}>
      <ComposedChart data={data} margin={{ left: -8, right: -8 }}>
        <CartesianGrid stroke="#1f2b45" strokeDasharray="3 3" />
        <XAxis
          dataKey="m" stroke="#8fa3bf" fontSize={12}
          label={{ value: "safety-stock multiplier m  (trigger = lead-time demand + m × safety stock)", position: "insideBottom", offset: -4, fill: "#8fa3bf", fontSize: 11 }}
        />
        <YAxis
          yAxisId="cost" stroke="#8fa3bf" fontSize={12} tickFormatter={(v: number) => v.toFixed(2)}
        />
        <YAxis
          yAxisId="service" orientation="right" stroke="#fbbf24" fontSize={12} domain={[0, 100]}
          tickFormatter={(v: number) => `${v}%`}
        />
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          formatter={(v, name) =>
            typeof v === "number"
              ? [String(v).includes("%") || name === "Fill rate %" ? `${v.toFixed(1)}%` : v.toFixed(4), name]
              : [v, name]
          }
        />
        {shipped ? (
          <ReferenceLine
            x={String(shipped.safetyMultiplier)} stroke="#34d399" strokeWidth={2}
            label={{ value: "shipped", fill: "#34d399", fontSize: 11, position: "insideTopRight" }}
          />
        ) : null}
        <Bar yAxisId="cost" dataKey="Holding" stackId="cost" fill="#38bdf8" isAnimationActive={false} />
        <Bar yAxisId="cost" dataKey="Ordering" stackId="cost" fill="#a78bfa" isAnimationActive={false} />
        <Bar yAxisId="cost" dataKey="Shortage" stackId="cost" fill="#f87171" isAnimationActive={false} radius={[3, 3, 0, 0]} />
        <Line
          yAxisId="service" type="monotone" dataKey="Fill rate %" stroke="#fbbf24" strokeWidth={2}
          dot={{ r: 3 }} connectNulls
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
