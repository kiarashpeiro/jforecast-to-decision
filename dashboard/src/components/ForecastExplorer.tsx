"use client";

import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { MODEL_COLOR, pct } from "@/lib/format";
import { TOOLTIP_STYLE } from "@/components/WrmsseChart";

type Snapshot = {
  uniqueId: string;
  deptId: string;
  catId: string;
  storeId: string;
  stateId: string;
  sbClass: string;
  horizonUnits: number;
  modelWape: string;
  historyDates: string;
  history: string;
  dates: string;
  actual: string;
  models: string;
  pointColumn: string;
};

const ACCENT = "#38bdf8";
const MUTED = "#64748b";

export default function ForecastExplorer({
  snapshots,
  pointColumn,
}: {
  snapshots: Snapshot[];
  pointColumn: string;
}) {
  const [selected, setSelected] = useState(snapshots[0]?.uniqueId ?? "");
  const [hidden, setHidden] = useState<string[]>([]);
  const current = snapshots.find((s) => s.uniqueId === selected) ?? snapshots[0];

  const parsed = useMemo(() => {
    if (!current) return null;
    const history: number[] = JSON.parse(current.history);
    const historyDates: string[] = JSON.parse(current.historyDates);
    const dates: string[] = JSON.parse(current.dates);
    const actual: number[] = JSON.parse(current.actual);
    const models: Record<string, number[]> = JSON.parse(current.models);
    const wape: Record<string, number | null> = JSON.parse(current.modelWape);
    const rows = [
      ...history.map((units, i) => ({
        date: historyDates[i],
        history: units,
        actual: null as number | null,
        ...Object.fromEntries(Object.keys(models).map((m) => [m, null])),
      })),
      ...dates.map((date, i) => ({
        date,
        history: null as number | null,
        actual: actual[i],
        ...Object.fromEntries(Object.entries(models).map(([m, values]) => [m, values[i] ?? null])),
      })),
    ];
    return { rows, models, wape, dates };
  }, [current]);

  if (!current || !parsed) {
    return <div className="panel text-sm text-[#8fa3bf]">No series snapshots seeded.</div>;
  }

  const modelNames = Object.keys(parsed.models);
  const scored = parsed.rows.filter((r) => r.actual != null);
  const bias =
    scored.length > 0 && parsed.models[pointColumn]
      ? scored.reduce((s, r, i) => s + (parsed.models[pointColumn][i] - (r.actual ?? 0)), 0) /
        scored.reduce((s, r) => s + (r.actual ?? 0), 0)
      : null;

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Forecast vs actual — validation round</h1>
      <p className="max-w-4xl text-sm leading-6 text-[#8fa3bf]">
        The last {parsed.rows.length - scored.length} training days and the 28 scored days of one
        series, with every model&apos;s point forecast (★ {pointColumn} is the forecast the
        decision layer consumes). Forecasts are shown exactly as produced — negative values are
        legitimate under the squared-error loss and are not clipped. Accuracy is WAPE
        (Σ|y − ŷ| / Σ y), never MAPE.
      </p>

      <div className="panel">
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <label className="text-sm text-[#8fa3bf]" htmlFor="series">
            Series
          </label>
          <select
            id="series"
            className="min-w-72"
            value={current.uniqueId}
            onChange={(e) => setSelected(e.target.value)}
          >
            {snapshots.map((s) => (
              <option key={s.uniqueId} value={s.uniqueId}>
                {s.uniqueId} · {s.sbClass}
              </option>
            ))}
          </select>
          <span className="rounded-full border border-[#1f2b45] px-3 py-1 text-xs">
            {current.deptId} · {current.storeId} · {current.stateId}
          </span>
        </div>
        <div className="mb-3 flex flex-wrap gap-2">
          {modelNames.map((name, i) => {
            const isOn = !hidden.includes(name);
            return (
              <button
                key={name}
                type="button"
                onClick={() =>
                  setHidden((h) => (isOn ? [...h, name] : h.filter((m) => m !== name)))
                }
                className="rounded-full border px-3 py-1 text-xs"
                style={{
                  borderColor: isOn ? (name === pointColumn ? "#fbbf24" : MODEL_COLOR(i)) : "#1f2b45",
                  color: isOn ? (name === pointColumn ? "#fbbf24" : MODEL_COLOR(i)) : "#64748b",
                  background: isOn ? "color-mix(in srgb, currentColor 10%, transparent)" : "transparent",
                }}
              >
                {name === pointColumn ? "★ " : ""}
                {name}
              </button>
            );
          })}
        </div>
        <ResponsiveContainer width="100%" height={440}>
          <LineChart data={parsed.rows} margin={{ left: -16, right: 16 }}>
            <CartesianGrid stroke="#1f2b45" strokeDasharray="3 3" />
            <XAxis
              dataKey="date"
              stroke="#8fa3bf"
              fontSize={11}
              interval={13}
              tickFormatter={(v: string) => v.slice(5)}
            />
            <YAxis stroke="#8fa3bf" fontSize={12} />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              labelFormatter={(v) => String(v)}
              formatter={(v, name) => [v == null ? "—" : Number(v).toFixed(3), name]}
            />
            <ReferenceLine
              x={scored[0]?.date}
              stroke="#fbbf24"
              strokeDasharray="4 4"
              label={{ value: "forecast start", fill: "#fbbf24", fontSize: 11, position: "insideTopLeft" }}
            />
            <Line
              type="monotone" dataKey="history" name="History (training)" stroke={MUTED}
              dot={false} strokeWidth={1.5} connectNulls={false}
            />
            <Line
              type="monotone" dataKey="actual" name="Actual (scored)" stroke={ACCENT}
              dot={{ r: 2 }} strokeWidth={2}
            />
            {modelNames.map((name, i) =>
              hidden.includes(name) ? null : (
                <Line
                  key={name}
                  type="monotone"
                  dataKey={name}
                  name={name === pointColumn ? `★ ${name}` : name}
                  stroke={name === pointColumn ? "#fbbf24" : MODEL_COLOR(i)}
                  strokeDasharray={name === pointColumn ? undefined : "4 3"}
                  dot={false}
                  strokeWidth={name === pointColumn ? 2.5 : 1.25}
                  connectNulls
                />
              ),
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="panel">
        <h2 className="mb-3 text-lg font-semibold">
          Accuracy on this series{" "}
          <span className="text-xs font-normal text-[#8fa3bf]">
            {scored.length} scored days · {current.horizonUnits.toLocaleString()} units
            {bias == null ? "" : ` · ★ total bias ${(bias * 100).toFixed(1)}% of volume`}
          </span>
        </h2>
        <table className="data">
          <thead>
            <tr>
              <th>Model</th>
              <th>WAPE</th>
              <th>Units forecast</th>
              <th>Units actual</th>
            </tr>
          </thead>
          <tbody>
            {modelNames
              .map((name) => ({
                name,
                wape: parsed.wape[name] ?? null,
                units: parsed.models[name].reduce((a, b) => a + b, 0),
              }))
              .sort((a, b) => (a.wape ?? Infinity) - (b.wape ?? Infinity))
              .map((row) => (
                <tr key={row.name} className={row.name === pointColumn ? "text-[#fbbf24]" : ""}>
                  <td>{row.name === pointColumn ? "★ " : ""}{row.name}</td>
                  <td>{pct(row.wape)}</td>
                  <td>{row.units.toFixed(1)}</td>
                  <td>{current.horizonUnits.toLocaleString()}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
