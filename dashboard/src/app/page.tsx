import CostShareBar from "@/components/CostShareBar";
import WrmsseChart from "@/components/WrmsseChart";
import { prisma } from "@/lib/db";
import { POLICY_LABEL, POLICY_ORDER, num, pct, signed } from "@/lib/format";

export const dynamic = "force-dynamic";

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="panel">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      {sub ? <div className="mt-1 text-xs text-[#8fa3bf]">{sub}</div> : null}
    </div>
  );
}

export default async function Overview() {
  const [scores, backtest, comparisons, metaRows] = await Promise.all([
    prisma.wrmsseRow.findMany({ orderBy: { wrmsse: "asc" } }),
    prisma.backtestSummary.findMany(),
    prisma.backtestComparison.findMany(),
    prisma.meta.findMany(),
  ]);
  const meta = Object.fromEntries(metaRows.map((m) => [m.key, m.value]));
  const pointColumn = meta.pointColumn ?? "Ensemble";
  const point = scores.find((r) => r.model === pointColumn) ?? scores[0];
  if (!point) {
    return (
      <div className="panel text-sm text-[#8fa3bf]">
        Nothing seeded yet. Run <code>jforecast export</code>, then <code>npm run db:seed</code>.
      </div>
    );
  }
  const best = scores[0];
  const snaive = scores.find((r) => r.model === "SeasonalNaive");
  const summary = Object.fromEntries(backtest.map((b) => [b.policySet, b]));
  const bySet = POLICY_ORDER.filter((s) => summary[s]).map((s) => summary[s]);
  const optimised = summary.optimized;
  const vsAnalytical = comparisons.find(
    (c) => c.candidate === "optimized" && c.reference === "analytical",
  );

  const levelsOf = (model?: { levels: string }) =>
    model ? (JSON.parse(model.levels) as number[]) : [];

  return (
    <div className="space-y-8">
      <section>
        <h1 className="text-2xl font-bold">Forecast-to-Decision, closed loop</h1>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-[#8fa3bf]">
          A 10-model StatsForecast ensemble forecasts every M5 series; per-series (Q,R)/(s,S)
          policies turn the forecast into replenishment decisions under lead times, holding and
          stockout costs; a closed-loop backtest replays those policies against the real scored
          window and reports <span className="text-[#e2e8f0]">cost and service level — never
          MAPE</span>. Forecast accuracy is scored with the official WRMSSE protocol on the
          validation round (train d₁–d₁₉₁₃, score d₁₉₁₄–d₁₉₄₁, weights recomputed from the data).
        </p>
      </section>

      <section className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Kpi
          label={`${pointColumn} WRMSSE`}
          value={point ? point.wrmsse.toFixed(4) : "—"}
          sub={
            best && best.model !== point?.model
              ? `best single model: ${best.model} ${best.wrmsse.toFixed(4)}`
              : "official 12-level protocol"
          }
        />
        <Kpi
          label="WRMSSE vs SeasonalNaive"
          value={point && snaive ? signed((point.wrmsse - snaive.wrmsse) / snaive.wrmsse) : "—"}
          sub={snaive ? `SeasonalNaive ${snaive.wrmsse.toFixed(4)}` : "—"}
        />
        <Kpi
          label="Closed-loop cost · optimised"
          value={optimised ? num(optimised.totalCost) : "—"}
          sub={
            vsAnalytical
              ? `vs analytical ${signed(vsAnalytical.relativeDifference)} (95% CI ${signed(
                  vsAnalytical.relativeCiLow,
                )} … ${signed(vsAnalytical.relativeCiHigh)})`
              : "scored window, all series"
          }
        />
        <Kpi
          label="Fill rate · optimised"
          value={optimised ? pct(optimised.fillRate) : "—"}
          sub={optimised ? `cycle service level ${pct(optimised.cycleServiceLevel)}` : "—"}
        />
      </section>

      <section className="panel">
        <h2 className="mb-1 text-lg font-semibold">Closed-loop backtest</h2>
        <p className="mb-3 max-w-4xl text-xs leading-5 text-[#8fa3bf]">
          Each policy set replays {meta.historyDays ?? 365} training days (warm-up) and the 28
          scored days under identical demand, identical lead-time draws and its own per-series
          economics; only the scored days are measured. Negative differences are better.
        </p>
        <div className="overflow-x-auto">
          <table className="data">
            <thead>
              <tr>
                <th>Policy set</th>
                <th>Cost</th>
                <th>Δ vs analytical</th>
                <th>Fill rate</th>
                <th>Cycle service</th>
                <th>Cost / unit filled</th>
                <th>Cost mix</th>
              </tr>
            </thead>
            <tbody>
              {bySet.map((b) => {
                const pair = comparisons.find(
                  (c) => c.candidate === b.policySet && c.reference === "analytical",
                );
                return (
                  <tr key={b.policySet}>
                    <td>{POLICY_LABEL[b.policySet as keyof typeof POLICY_LABEL] ?? b.policySet}</td>
                    <td>{num(b.totalCost)}</td>
                    <td>{pair ? signed(pair.relativeDifference) : "reference"}</td>
                    <td>{pct(b.fillRate)}</td>
                    <td>{pct(b.cycleServiceLevel)}</td>
                    <td>{b.costPerUnitFilled?.toFixed(4) ?? "—"}</td>
                    <td>
                      <CostShareBar
                        holding={b.holdingCost}
                        ordering={b.orderingCost}
                        shortage={b.shortageCost}
                      />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel">
        <h2 className="mb-3 text-lg font-semibold">
          Paired cost differences{" "}
          <span className="text-xs font-normal text-[#8fa3bf]">
            bootstrap 95% CI over series · common random numbers
          </span>
        </h2>
        <table className="data">
          <thead>
            <tr>
              <th>Candidate vs reference</th>
              <th>Relative cost difference</th>
              <th>95% CI</th>
              <th>Series where candidate is cheaper</th>
              <th>Fill rate (candidate → reference)</th>
            </tr>
          </thead>
          <tbody>
            {comparisons.map((c) => (
              <tr key={c.id}>
                <td>
                  {c.candidate} <span className="text-[#8fa3bf]">vs</span> {c.reference}
                </td>
                <td className={c.relativeDifference < 0 ? "text-[#34d399]" : "text-[#f87171]"}>
                  {signed(c.relativeDifference)}
                </td>
                <td>
                  {signed(c.relativeCiLow)} … {signed(c.relativeCiHigh)}
                </td>
                <td>{pct(c.shareSeriesCheaper)}</td>
                <td>
                  {pct(c.fillRateCandidate)} → {pct(c.fillRateReference)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="grid gap-4 lg:grid-cols-2">
        <div className="panel">
          <h2 className="mb-3 text-lg font-semibold">
            WRMSSE scoreboard{" "}
            <span className="text-xs font-normal text-[#8fa3bf]">validation round</span>
          </h2>
          <WrmsseChart rows={scores} featured={pointColumn} />
          <table className="data mt-2">
            <thead>
              <tr>
                <th>Model</th>
                <th>WRMSSE</th>
                <th>WAPE</th>
                <th>Δ vs {pointColumn}</th>
              </tr>
            </thead>
            <tbody>
              {scores.map((r) => (
                <tr key={r.model} className={r.model === pointColumn ? "text-[#fbbf24]" : ""}>
                  <td>{r.model}</td>
                  <td>{r.wrmsse.toFixed(4)}</td>
                  <td>{r.wape.toFixed(4)}</td>
                  <td>{point ? signed((r.wrmsse - point.wrmsse) / point.wrmsse) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="panel">
          <h2 className="mb-3 text-lg font-semibold">
            Where the point forecast wins or loses{" "}
            <span className="text-xs font-normal text-[#8fa3bf]">
              per-level WRMSSE sums · Level 12 = single series
            </span>
          </h2>
          <table className="data">
            <thead>
              <tr>
                <th>Level</th>
                <th>{pointColumn}</th>
                <th>{best.model}</th>
                {snaive ? <th>SeasonalNaive</th> : null}
              </tr>
            </thead>
            <tbody>
              {levelsOf(point).map((value, i) => {
                const other = levelsOf(best)[i];
                const naive = levelsOf(snaive)[i];
                const winner = Math.min(value, other, naive ?? Infinity);
                return (
                  <tr key={i}>
                    <td>{i + 1}</td>
                    <td className={value === winner ? "text-[#34d399]" : ""}>
                      {value.toFixed(3)}
                    </td>
                    <td className={other === winner ? "text-[#34d399]" : ""}>{other.toFixed(3)}</td>
                    {snaive ? (
                      <td className={naive === winner ? "text-[#34d399]" : ""}>
                        {naive.toFixed(3)}
                      </td>
                    ) : null}
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="mt-3 text-xs leading-5 text-[#8fa3bf]">
            Lower is better. The M5 WRMSSE averages the weighted RMSSE of the twelve aggregation
            levels; the bottom level is where the policy layer actually consumes the forecast.
          </p>
        </div>
      </section>
    </div>
  );
}
