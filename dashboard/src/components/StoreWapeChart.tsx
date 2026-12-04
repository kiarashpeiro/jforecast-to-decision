"use client";

import { useMemo, useState } from "react";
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
import { MODEL_COLOR, pct } from "@/lib/format";
import { TOOLTIP_STYLE } from "@/components/WrmsseChart";

export type StoreRow = {
  storeId: string;
  model: string;
  wape: number;
  horizonUnits: number;
};

/** Per-store WAPE for one forecast at a time, with every model underneath. */
export default function StoreWapeChart({
  rows,
  defaultModel,
}: {
  rows: StoreRow[];
  defaultModel: string;
}) {
  const models = useMemo(() => Array.from(new Set(rows.map((r) => r.model))), [rows]);
  const [model, setModel] = useState(models.includes(defaultModel) ? defaultModel : models[0]);

  const data = useMemo(
    () =>
      rows
        .filter((r) => r.model === model)
        .map((r) => ({
          store: r.storeId,
          wape: +(r.wape * 100).toFixed(2),
          units: r.horizonUnits,
        })),
    [rows, model],
  );
  const total = data.reduce((s, d) => s + d.units, 0);
  const fleet = data.reduce((s, d) => s + d.wape * d.units, 0) / Math.max(total, 1);

  const table = useMemo(
    () =>
      Array.from(new Set(rows.map((r) => r.storeId)))
        .sort()
        .map((store) => ({
          store,
          cells: Object.fromEntries(
            rows.filter((r) => r.storeId === store).map((r) => [r.model, r.wape]),
          ),
          units: rows.find((r) => r.storeId === store)?.horizonUnits ?? 0,
        })),
    [rows],
  );

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Per-store WAPE</h1>
      <p className="max-w-4xl text-sm leading-6 text-[#8fa3bf]">
        WAPE = Σ|y − ŷ| / Σ y over every bottom-level series of a store and the 28 scored days.
        It weights errors by volume, so a miss on a fast mover counts more than a miss on a
        slow one — unlike MAPE, series with tiny volumes cannot dominate.
      </p>

      <div className="panel">
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <label className="text-sm text-[#8fa3bf]" htmlFor="model">
            Forecast
          </label>
          <select id="model" value={model} onChange={(e) => setModel(e.target.value)}>
            {models.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
          <span className="rounded-full border border-[#1f2b45] px-3 py-1 text-xs">
            fleet WAPE (volume-weighted) {fleet.toFixed(1)}% · {total.toLocaleString()} units
          </span>
        </div>
        <ResponsiveContainer width="100%" height={Math.max(280, data.length * 38)}>
          <BarChart data={data} layout="vertical" margin={{ left: 8, right: 56 }}>
            <CartesianGrid stroke="#1f2b45" strokeDasharray="3 3" horizontal={false} />
            <XAxis type="number" stroke="#8fa3bf" fontSize={12} unit="%" domain={[0, "dataMax"]} />
            <YAxis type="category" dataKey="store" stroke="#8fa3bf" fontSize={12} width={64} />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              formatter={(v: number, name) =>
                name === "units" ? [v.toLocaleString(), "units"] : [`${v}%`, "WAPE"]}
            />
            <Bar dataKey="wape" radius={[0, 6, 6, 0]} isAnimationActive={false}>
              {data.map((d) => (
                <Cell key={d.store} fill={d.wape > fleet ? "#fbbf24" : "#38bdf8"} />
              ))}
              <LabelList
                dataKey="wape" position="right" formatter={(v: number) => `${v.toFixed(1)}%`}
                fill="#e2e8f0" fontSize={12}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <p className="mt-3 text-xs text-[#8fa3bf]">
          Amber bars sit above the fleet average of the selected forecast.
        </p>
      </div>

      <div className="panel">
        <h2 className="mb-3 text-lg font-semibold">
          Every forecast, every store{" "}
          <span className="text-xs font-normal text-[#8fa3bf]">WAPE · best per row in green</span>
        </h2>
        <div className="overflow-x-auto">
          <table className="data">
            <thead>
              <tr>
                <th>Store</th>
                <th>Units</th>
                {models.map((m) => (
                  <th key={m} style={{ color: m === model ? "#e2e8f0" : undefined }}>
                    {m}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {table.map((row) => {
                const best = Math.min(
                  ...models.map((m) => row.cells[m]).filter((v): v is number => v != null),
                );
                return (
                  <tr key={row.store}>
                    <td>{row.store}</td>
                    <td>{row.units.toLocaleString()}</td>
                    {models.map((m, i) => (
                      <td
                        key={m}
                        className={row.cells[m] === best ? "text-[#34d399]" : undefined}
                        style={m === model ? { color: MODEL_COLOR(i) } : undefined}
                      >
                        {pct(row.cells[m])}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
