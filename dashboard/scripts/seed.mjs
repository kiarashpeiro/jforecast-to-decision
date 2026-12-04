// Deterministic seed: reads dashboard/seed/*.json (written by
// `jforecast export`) into the Prisma SQLite store.
//
// Every JSON key is already the Prisma field name, so most tables are loaded
// as they are; nested values are stored as JSON strings.
import { PrismaClient } from "@prisma/client";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const prisma = new PrismaClient();
const seedDir = join(dirname(fileURLToPath(import.meta.url)), "..", "seed");

function readJson(name) {
  const path = join(seedDir, name);
  if (!existsSync(path)) {
    console.warn(`seed: missing ${name} — run \`jforecast export\` first; skipping`);
    return null;
  }
  return JSON.parse(readFileSync(path, "utf-8"));
}

const identity = (row) => row;

const BACKTEST_FIELDS = [
  "nSeries", "totalCost", "holdingCost", "orderingCost", "shortageCost",
  "unitsDemanded", "unitsFilled", "unitsLost", "nOrders", "nCycles",
  "nStockoutCycles", "avgOnHand", "terminalOnHand", "terminalPipeline",
  "fillRate", "cycleServiceLevel", "costPerUnitFilled",
  "holdingShare", "orderingShare", "shortageShare",
];

function pick(row, fields) {
  return Object.fromEntries(fields.map((field) => [field, row[field] ?? null]));
}

const SEEDS = [
  {
    file: "wrmsse.json", table: "wrmsseRow",
    map: (r) => ({ ...r, levels: JSON.stringify(r.levels) }),
  },
  { file: "store_wape.json", table: "storeMetric", map: identity },
  {
    file: "backtest_summary.json", table: "backtestSummary",
    map: (r) => ({ policySet: r.policySet, ...pick(r, BACKTEST_FIELDS) }),
  },
  {
    file: "backtest_comparison.json", table: "backtestComparison",
    map: (r) => pick(r, [
      "candidate", "reference", "costCandidate", "costReference", "costDifference",
      "relativeDifference", "relativeCiLow", "relativeCiHigh", "shareSeriesCheaper",
      "shareSeriesEqual", "fillRateCandidate", "fillRateReference",
    ]),
  },
  {
    file: "backtest_by_class.json", table: "backtestByClass",
    map: (r) => ({ sbClass: r.sbClass, policySet: r.policySet, ...pick(r, BACKTEST_FIELDS) }),
  },
  { file: "policy_summary.json", table: "policySummary", map: identity },
  {
    file: "policies.json", table: "policyRow",
    map: (r) => ({ ...r, backtest: JSON.stringify(r.backtest) }),
  },
  { file: "cost_curves.json", table: "costCurvePoint", map: identity },
  {
    file: "series_snapshots.json", table: "seriesSnapshot",
    map: (r) => ({
      ...r,
      modelWape: JSON.stringify(r.modelWape),
      historyDates: JSON.stringify(r.historyDates),
      history: JSON.stringify(r.history),
      dates: JSON.stringify(r.dates),
      actual: JSON.stringify(r.actual),
      models: JSON.stringify(r.models),
      ledger: r.ledger ? JSON.stringify(r.ledger) : null,
    }),
  },
];

async function main() {
  for (const { file, table, map } of SEEDS) {
    const rows = readJson(file);
    if (!rows) continue;
    await prisma[table].deleteMany();
    await prisma[table].createMany({ data: rows.map(map) });
    console.log(`seed: ${rows.length.toLocaleString()} → ${table}`);
  }

  const assumptions = readJson("assumptions.json");
  if (assumptions) {
    await prisma.meta.deleteMany();
    await prisma.meta.createMany({
      data: Object.entries(assumptions).map(([key, value]) => ({
        key,
        value: typeof value === "object" ? JSON.stringify(value) : String(value),
      })),
    });
    console.log(`seed: ${Object.keys(assumptions).length} → meta`);
  }
}

main()
  .then(() => console.log("seed: done"))
  .catch((error) => {
    console.error(error);
    process.exit(1);
  })
  .finally(() => prisma.$disconnect());
