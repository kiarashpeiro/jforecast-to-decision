"use client";

import { useMemo, useState } from "react";
import type { BacktestByClass, PolicyRow, PolicySummary } from "@prisma/client";
import CostCurveChart, { type CurvePoint } from "@/components/CostCurveChart";
import LedgerChart, { type LedgerEntry } from "@/components/LedgerChart";
import {
  CLASS_ORDER,
  POLICY_COLOR,
  POLICY_LABEL,
  POLICY_ORDER,
  num,
  pct,
  signed,
  type PolicySet,
} from "@/lib/format";

type SnapshotLite = {
  uniqueId: string;
  deptId: string;
  storeId: string;
  sbClass: string;
  dates: string;
  actual: string;
  ledger: string | null;
};

type Backtest = Record<
  string,
  {
    totalCost: number;
    fillRate: number | null;
    unitsLost: number;
    cycleServiceLevel: number | null;
    nOrders: number;
  }
>;

function assumptionFacts(a: Record<string, string>): [string, string][] {
  const n = (key: string) => (a[key] == null ? null : Number(a[key]));
  let window: { start?: string; end?: string; days?: number } | null = null;
  try {
    window = JSON.parse(a.scoredWindow ?? "null");
  } catch {
    window = null;
  }
  return [
    [
      "Lead time",
      a.leadTimeStochastic === "true"
        ? `${n("leadTimeDays")} days, {L−1, L, L+1} with {¼, ½, ¼}`
        : `${n("leadTimeDays")} days, fixed`,
    ],
    ["Review", `every ${n("reviewPeriodDays")} day(s), end of day · lost sales`],
    ["Holding cost", `${pct(n("annualHoldingRate") ?? 0, 0)} of the unit price per year`],
    ["Stockout cost", `${pct(n("lostMarginRate") ?? 0, 0)} of the unit price per unit short`],
    ["Order cost", `${num(n("orderingCostFixed"), 2)} per order placed`],
    ["Analytical policy", `α = ${n("alpha")} cycle service level`],
    ["History window", `${n("historyDays")} days (σ, scenarios, demand class)`],
    [
      "Scored window",
      window?.start ? `${window.start} → ${window.end} · ${window.days} days` : "—",
    ],
    ["Series", num(n("nSeries"))],
    ["Decision forecast", a.pointColumn ?? "Ensemble"],
  ];
}

export default function PolicyExplorer({
  policies,
  curves,
  summary,
  byClass,
  snapshots,
  assumptions,
}: {
  policies: PolicyRow[];
  curves: CurvePoint[];
  summary: PolicySummary[];
  byClass: BacktestByClass[];
  snapshots: SnapshotLite[];
  assumptions: Record<string, string>;
}) {
  const [curveId, setCurveId] = useState(curves[0]?.uniqueId ?? "");
  const [ledgerId, setLedgerId] = useState(snapshots.find((s) => s.ledger)?.uniqueId ?? "");
  const [classFilter, setClassFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState<"scoredGain" | "inSampleGain" | "mu" | "id">("scoredGain");

  const classes = useMemo(() => {
    const present = new Set(byClass.map((r) => r.sbClass));
    return [
      ...CLASS_ORDER.filter((c) => present.has(c)),
      ...Array.from(present).filter((c) => !CLASS_ORDER.includes(c)).sort(),
    ];
  }, [byClass]);

  const curveIds = useMemo(() => Array.from(new Set(curves.map((c) => c.uniqueId))), [curves]);
  const curve = useMemo(
    () => curves.filter((c) => c.uniqueId === curveId).sort((a, b) => a.safetyMultiplier - b.safetyMultiplier),
    [curves, curveId],
  );
  const shipped = curve.find((c) => c.shipped);
  const noSafety = curve.find((c) => c.safetyMultiplier === 0);
  const analytical = curve.find((c) => c.safetyMultiplier === 1);

  const ledgerSnapshot = snapshots.find((s) => s.uniqueId === ledgerId);
  const ledger: LedgerEntry[] = useMemo(
    () => (ledgerSnapshot?.ledger ? (JSON.parse(ledgerSnapshot.ledger) as LedgerEntry[]) : []),
    [ledgerSnapshot],
  );

  const rows = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const filtered = policies.filter(
      (p) =>
        (classFilter === "all" || p.sbClass === classFilter) &&
        (needle === "" ||
          p.uniqueId.toLowerCase().includes(needle) ||
          p.storeId.toLowerCase().includes(needle) ||
          p.deptId.toLowerCase().includes(needle)),
    );
    const parsed = filtered.map((p) => {
      const bt = JSON.parse(p.backtest) as Backtest;
      const reference = bt.analytical?.totalCost;
      return {
        p,
        bt,
        // relative cost change of the optimised policy on the scored window
        scoredGain:
          reference != null && reference > 0 ? 1 - (bt.optimized?.totalCost ?? reference) / reference : 0,
      };
    });
    const direction = sortKey === "id" ? 1 : -1;
    return parsed.sort((a, b) => {
      if (sortKey === "id") return a.p.uniqueId.localeCompare(b.p.uniqueId);
      if (sortKey === "mu") return direction * (a.p.muForecast - b.p.muForecast);
      if (sortKey === "inSampleGain")
        return direction * (a.p.inSampleImprovement - b.p.inSampleImprovement);
      return direction * (a.scoredGain - b.scoredGain);
    });
  }, [policies, classFilter, query, sortKey]);

  if (policies.length === 0) {
    return <div className="panel text-sm text-[#8fa3bf]">No policy rows seeded.</div>;
  }

  return (
    <div className="space-y-6">
      <section>
        <h1 className="text-2xl font-bold">Policies &amp; cost curves</h1>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-[#8fa3bf]">
          (Q,R) for dense demand, (s,S) for intermittent and lumpy demand (Syntetos–Boylan
          classes from the warehouse). Each series is parameterised twice — analytically at a
          fixed service level, and by minimising its simulated cost — and a third, forecast-only
          heuristic (no safety stock, order a week of supply) is the baseline. Costs are explicit
          assumptions: M5 publishes none.
        </p>
        <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-2 text-xs sm:grid-cols-3 lg:grid-cols-5">
          {assumptionFacts(assumptions).map(([key, value]) => (
            <div key={key} className="rounded-lg border border-[#1f2b45] p-2">
              <dt className="kpi-label">{key}</dt>
              <dd className="mt-1 text-[#e2e8f0]">{value}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section className="panel">
        <h2 className="mb-1 text-lg font-semibold">Scored window by demand class</h2>
        <p className="mb-3 max-w-4xl text-xs leading-5 text-[#8fa3bf]">
          Cost and service of the three policy sets on the 28 held-out days. Negative is better.
        </p>
        <div className="overflow-x-auto">
          <table className="data">
            <thead>
              <tr>
                <th>Class</th>
                <th>Series</th>
                {POLICY_ORDER.map((set) => (
                  <th key={set} style={{ color: POLICY_COLOR[set] }}>
                    {set} · cost
                  </th>
                ))}
                <th>Optimised vs analytical</th>
                {POLICY_ORDER.map((set) => (
                  <th key={set} style={{ color: POLICY_COLOR[set] }}>
                    {set} · fill rate
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {classes.map((sbClass) => {
                const cell = (set: PolicySet) =>
                  byClass.find((r) => r.sbClass === sbClass && r.policySet === set);
                const a = cell("analytical");
                const o = cell("optimized");
                return (
                  <tr key={sbClass}>
                    <td>{sbClass}</td>
                    <td>{a ? num(a.nSeries) : "—"}</td>
                    {POLICY_ORDER.map((set) => (
                      <td key={set}>{num(cell(set)?.totalCost)}</td>
                    ))}
                    <td>
                      {a && o ? signed((o.totalCost - a.totalCost) / a.totalCost) : "—"}
                    </td>
                    {POLICY_ORDER.map((set) => (
                      <td key={set}>{pct(cell(set)?.fillRate)}</td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel">
        <h2 className="mb-1 text-lg font-semibold">
          What the optimiser changed{" "}
          <span className="text-xs font-normal text-[#8fa3bf]">
            in-sample scenarios (training year, scaled to the forecast level)
          </span>
        </h2>
        <p className="mb-3 max-w-4xl text-xs leading-5 text-[#8fa3bf]">
          The trigger is lead-time demand plus m × the analytical safety stock. A series switches
          away from the analytical policy only when a candidate beats it in-sample by more than
          the margin; “at grid top” counts series whose best candidate is the largest m offered.
        </p>
        <table className="data">
          <thead>
            <tr>
              <th>Class</th>
              <th>Policy</th>
              <th>Series</th>
              <th>Switched</th>
              <th>At grid top</th>
              <th>Mean m (switched)</th>
              <th>Mean batch × (switched)</th>
              <th>In-sample cost reduction</th>
              <th>Fill rate (analytical → optimised)</th>
            </tr>
          </thead>
          <tbody>
            {summary.map((s) => (
              <tr key={`${s.sbClass}-${s.policy}`}>
                <td>{s.sbClass}</td>
                <td>{s.policy}</td>
                <td>{num(s.nSeries)}</td>
                <td>{pct(s.nSwitched / Math.max(s.nSeries, 1))}</td>
                <td>{num(s.nAtUpperBound)}</td>
                <td>{s.meanSafetyMultiplier == null ? "—" : s.meanSafetyMultiplier.toFixed(2)}</td>
                <td>{s.meanBatchMultiplier == null ? "—" : s.meanBatchMultiplier.toFixed(2)}</td>
                <td>{pct(s.inSampleImprovement)}</td>
                <td>
                  {pct(s.meanFillRateAnalytical)} → {pct(s.meanFillRateOptimized)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="panel">
        <h2 className="mb-1 text-lg font-semibold">Cost curve — safety stock vs cost and service</h2>
        <p className="mb-3 max-w-4xl text-xs leading-5 text-[#8fa3bf]">
          Expected cost per day (holding + ordering + shortage) of the shipped batch at each
          safety-stock multiplier, simulated on the series&apos; own training scenarios with
          common random numbers. The green line marks the shipped point.
        </p>
        <div className="mb-3 flex flex-wrap items-center gap-3">
          <label className="text-sm text-[#8fa3bf]" htmlFor="curve-series">
            Series
          </label>
          <select
            id="curve-series"
            className="min-w-72"
            value={curveId}
            onChange={(e) => setCurveId(e.target.value)}
          >
            {curveIds.map((id) => {
              const first = curves.find((c) => c.uniqueId === id);
              return (
                <option key={id} value={id}>
                  {id} · {first?.sbClass ?? ""} · {first?.policy ?? ""}
                </option>
              );
            })}
          </select>
          {shipped ? (
            <span className="rounded-full border border-[#34d399] px-3 py-1 text-xs text-[#34d399]">
              shipped: m = {shipped.safetyMultiplier} · trigger {shipped.trigger.toFixed(2)} · batch{" "}
              {shipped.batch.toFixed(2)}
            </span>
          ) : null}
        </div>
        <CostCurveChart points={curve} />
        <div className="mt-3 grid gap-3 text-xs sm:grid-cols-3">
          {(
            [
              { label: "Without safety stock (m = 0)", point: noSafety },
              { label: "Analytical (m = 1)", point: analytical },
              { label: "Shipped", point: shipped },
            ] as { label: string; point: CurvePoint | undefined }[]
          ).map(({ label, point }) => (
            <div key={label} className="rounded-lg border border-[#1f2b45] p-2">
              <div className="kpi-label">{label}</div>
              {point ? (
                <div className="mt-1 grid grid-cols-2 gap-x-3 tabular-nums">
                  <span>cost / day</span>
                  <span className="text-right">{point.costDay.toFixed(4)}</span>
                  <span>holding</span>
                  <span className="text-right">{point.holdingDay.toFixed(4)}</span>
                  <span>ordering</span>
                  <span className="text-right">{point.orderingDay.toFixed(4)}</span>
                  <span>shortage</span>
                  <span className="text-right">{point.shortageDay.toFixed(4)}</span>
                  <span>fill rate</span>
                  <span className="text-right">{pct(point.fillRate)}</span>
                  <span>avg on hand</span>
                  <span className="text-right">{point.avgOnHand.toFixed(2)}</span>
                </div>
              ) : (
                <div className="mt-1 text-[#8fa3bf]">not on this curve</div>
              )}
            </div>
          ))}
        </div>
      </section>

      <section className="panel">
        <h2 className="mb-1 text-lg font-semibold">
          Inventory trajectory on the scored window{" "}
          <span className="text-xs font-normal text-[#8fa3bf]">
            end-of-day on-hand stock, same demand and lead-time draws
          </span>
        </h2>
        <div className="mb-3 flex flex-wrap items-center gap-3">
          <label className="text-sm text-[#8fa3bf]" htmlFor="ledger-series">
            Series
          </label>
          <select
            id="ledger-series"
            className="min-w-72"
            value={ledgerId}
            onChange={(e) => setLedgerId(e.target.value)}
          >
            {snapshots
              .filter((s) => s.ledger)
              .map((s) => (
                <option key={s.uniqueId} value={s.uniqueId}>
                  {s.uniqueId} · {s.sbClass}
                </option>
              ))}
          </select>
        </div>
        {ledgerSnapshot && ledger.length > 0 ? (
          <LedgerChart
            dates={JSON.parse(ledgerSnapshot.dates) as string[]}
            actual={JSON.parse(ledgerSnapshot.actual) as (number | null)[]}
            ledger={ledger}
          />
        ) : (
          <p className="text-xs text-[#8fa3bf]">No ledger exported for these series.</p>
        )}
      </section>

      <section className="panel">
        <h2 className="mb-1 text-lg font-semibold">
          Policy explorer{" "}
          <span className="text-xs font-normal text-[#8fa3bf]">
            a class-stratified sample of {policies.length.toLocaleString()} of{" "}
            {num(assumptions.nSeries == null ? null : Number(assumptions.nSeries))} series
          </span>
        </h2>
        <div className="mb-3 flex flex-wrap items-center gap-3">
          <label className="text-sm text-[#8fa3bf]" htmlFor="class">
            Class
          </label>
          <select
            id="class"
            value={classFilter}
            onChange={(e) => setClassFilter(e.target.value)}
          >
            <option value="all">all</option>
            {Array.from(new Set(policies.map((p) => p.sbClass))).map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
          <input
            id="search"
            aria-label="Search series"
            placeholder="search series / store / dept"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <label className="text-sm text-[#8fa3bf]" htmlFor="sort">
            Sort
          </label>
          <select id="sort" value={sortKey} onChange={(e) => setSortKey(e.target.value as typeof sortKey)}>
            <option value="scoredGain">scored-window gain (optimised vs analytical)</option>
            <option value="inSampleGain">in-sample gain</option>
            <option value="mu">demand rate μ̂</option>
            <option value="id">series id</option>
          </select>
          <span className="ml-auto text-xs text-[#8fa3bf]">{rows.length.toLocaleString()} rows</span>
        </div>
        <div className="max-h-[560px] overflow-auto">
          <table className="data">
            <thead className="sticky top-0 bg-[#111a2e]">
              <tr>
                <th>Series</th>
                <th>Class</th>
                <th>Policy</th>
                <th>μ̂ / day</th>
                <th>Price</th>
                <th>Trigger (s / R)</th>
                <th>Batch (Q)</th>
                <th>In-sample cost / day</th>
                <th>Scored-window cost</th>
                <th>Fill rate</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ p, bt }) => (
                <tr key={p.uniqueId}>
                  <td className="font-mono text-xs">{p.uniqueId}</td>
                  <td>{p.sbClass}</td>
                  <td>{p.policy}</td>
                  <td>{p.muForecast.toFixed(3)}</td>
                  <td>{p.priceImputed ? `${p.unitPrice.toFixed(2)}*` : p.unitPrice.toFixed(2)}</td>
                  <td>
                    {p.analyticalTrigger.toFixed(2)}
                    {p.switched ? <span className="text-[#34d399]"> → {p.trigger.toFixed(2)}</span> : null}
                  </td>
                  <td>
                    {p.analyticalBatch.toFixed(2)}
                    {p.switched ? <span className="text-[#34d399]"> → {p.batch.toFixed(2)}</span> : null}
                  </td>
                  <td>
                    {p.costDayAnalytical.toFixed(4)}
                    <span className={p.inSampleImprovement > 0 ? "text-[#34d399]" : "text-[#8fa3bf]"}>
                      {" "}
                      → {p.costDayOptimized.toFixed(4)}
                    </span>
                  </td>
                  <td className="tabular-nums">
                    {POLICY_ORDER.map((set) => (
                      <span key={set} style={{ color: POLICY_COLOR[set] }} className="mr-2">
                        {bt[set]?.totalCost != null ? bt[set].totalCost.toFixed(2) : "—"}
                      </span>
                    ))}
                  </td>
                  <td className="tabular-nums">
                    {POLICY_ORDER.map((set) => (
                      <span key={set} style={{ color: POLICY_COLOR[set] }} className="mr-2">
                        {pct(bt[set]?.fillRate, 0)}
                      </span>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs leading-5 text-[#8fa3bf]">
          In-sample cost / day: analytical → optimised on the training scenarios. Scored-window
          cost and fill rate: {POLICY_ORDER.join(" / ")} on the 28 held-out days. A price with an
          asterisk was imputed from the department median (never priced before the boundary).
        </p>
      </section>
    </div>
  );
}
