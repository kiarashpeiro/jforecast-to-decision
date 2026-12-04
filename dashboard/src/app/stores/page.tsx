import StoreWapeChart from "@/components/StoreWapeChart";
import { prisma } from "@/lib/db";

export const dynamic = "force-dynamic";

export default async function StoresPage() {
  const [rows, metaRows] = await Promise.all([
    prisma.storeMetric.findMany({ orderBy: { storeId: "asc" } }),
    prisma.meta.findMany(),
  ]);
  const meta = Object.fromEntries(metaRows.map((m) => [m.key, m.value]));
  return <StoreWapeChart rows={rows} defaultModel={meta.pointColumn ?? "Ensemble"} />;
}
