/** Shared number formatting: one convention for the whole dashboard. */

export const pct = (value: number | null | undefined, digits = 1): string =>
  value == null ? "—" : `${(value * 100).toFixed(digits)}%`;

export const num = (value: number | null | undefined, digits = 0): string =>
  value == null
    ? "—"
    : value.toLocaleString("en-US", { maximumFractionDigits: digits });

/** Signed relative difference in percent; negative is "lower than the reference". */
export const signed = (value: number | null | undefined, digits = 1): string =>
  value == null ? "—" : `${value > 0 ? "+" : ""}${(value * 100).toFixed(digits)}%`;

export const POLICY_ORDER = ["analytical", "optimized", "heuristic"] as const;

export type PolicySet = (typeof POLICY_ORDER)[number];

export const POLICY_LABEL: Record<PolicySet, string> = {
  analytical: "Analytical (α = 0.95)",
  optimized: "Optimised (cost-minimised)",
  heuristic: "Heuristic (no safety stock)",
};

export const POLICY_COLOR: Record<PolicySet, string> = {
  analytical: "#38bdf8",
  optimized: "#34d399",
  heuristic: "#f87171",
};

export const CLASS_ORDER = ["smooth", "erratic", "intermittent", "lumpy", "dead"];

export const MODEL_COLOR = (index: number): string =>
  ["#fbbf24", "#a78bfa", "#34d399", "#fb923c", "#22d3ee", "#f472b6", "#bef264", "#c4b5fd", "#fda4af", "#5eead4"][
    index % 10
  ];
