import ForecastExplorer from "@/components/ForecastExplorer";
import { prisma } from "@/lib/db";

export const dynamic = "force-dynamic";

export default async function ForecastPage() {
  const [snapshots, metaRows] = await Promise.all([
    prisma.seriesSnapshot.findMany({ orderBy: { horizonUnits: "desc" } }),
    prisma.meta.findMany(),
  ]);
  const meta = Object.fromEntries(metaRows.map((m) => [m.key, m.value]));
  return <ForecastExplorer snapshots={snapshots} pointColumn={meta.pointColumn ?? "Ensemble"} />;
}
