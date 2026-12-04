import PolicyExplorer from "@/components/PolicyExplorer";
import { prisma } from "@/lib/db";

export const dynamic = "force-dynamic";

export default async function PoliciesPage() {
  const [policies, curves, summary, byClass, snapshots, metaRows] = await Promise.all([
    prisma.policyRow.findMany({ orderBy: { uniqueId: "asc" } }),
    prisma.costCurvePoint.findMany({ orderBy: [{ uniqueId: "asc" }, { safetyMultiplier: "asc" }] }),
    prisma.policySummary.findMany({ orderBy: [{ sbClass: "asc" }, { policy: "asc" }] }),
    prisma.backtestByClass.findMany({ orderBy: [{ sbClass: "asc" }, { policySet: "asc" }] }),
    prisma.seriesSnapshot.findMany({ orderBy: { horizonUnits: "desc" } }),
    prisma.meta.findMany(),
  ]);
  const meta = Object.fromEntries(metaRows.map((m) => [m.key, m.value]));
  return (
    <PolicyExplorer
      policies={policies}
      curves={curves}
      summary={summary}
      byClass={byClass}
      snapshots={snapshots.map((s) => ({
        uniqueId: s.uniqueId,
        deptId: s.deptId,
        storeId: s.storeId,
        sbClass: s.sbClass,
        dates: s.dates,
        actual: s.actual,
        ledger: s.ledger,
      }))}
      assumptions={meta}
    />
  );
}
