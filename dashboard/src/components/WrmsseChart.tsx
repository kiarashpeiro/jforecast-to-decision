"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export type ScoreRow = { model: string; wrmsse: number };

export const TOOLTIP_STYLE = {
  background: "#111a2e",
  border: "1px solid #1f2b45",
  borderRadius: 8,
  fontSize: 12,
};

/** Horizontal WRMSSE bars; the featured point forecast is highlighted. */
export default function WrmsseChart({ rows, featured }: { rows: ScoreRow[]; featured: string }) {
  const data = rows.map((r) => ({ ...r, label: r.model }));
  return (
    <ResponsiveContainer width="100%" height={Math.max(220, rows.length * 30)}>
      <BarChart data={data} layout="vertical" margin={{ left: 8, right: 48 }}>
        <CartesianGrid stroke="#1f2b45" strokeDasharray="3 3" horizontal={false} />
        <XAxis type="number" stroke="#8fa3bf" fontSize={12} domain={[0, "dataMax"]} />
        <YAxis
          type="category"
          dataKey="label"
          stroke="#8fa3bf"
          fontSize={12}
          width={118}
          tickFormatter={(v: string) => (v === featured ? `★ ${v}` : v)}
        />
        <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v: number) => v.toFixed(4)} />
        <Bar dataKey="wrmsse" radius={[0, 6, 6, 0]} isAnimationActive={false}>
          {data.map((d) => (
            <Cell key={d.model} fill={d.model === featured ? "#fbbf24" : "#38bdf8"} />
          ))}
          <LabelList
            dataKey="wrmsse"
            position="right"
            formatter={(v: number) => v.toFixed(3)}
            fill="#e2e8f0"
            fontSize={12}
          />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
