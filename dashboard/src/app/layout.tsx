import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "JForecast — Forecast-to-Decision Inventory Platform",
  description:
    "M5 → StatsForecast ensemble → (s,S)/(Q,R) policies → closed-loop backtest. Cost and service level, never MAPE.",
};

const NAV = [
  { href: "/", label: "Overview" },
  { href: "/forecast", label: "Forecast vs Actual" },
  { href: "/stores", label: "Per-Store WAPE" },
  { href: "/policies", label: "Policies & Cost Curves" },
];

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="border-b border-[#1f2b45] px-6 py-4">
          <div className="mx-auto flex max-w-7xl items-center gap-8">
            <Link href="/" className="text-lg font-bold tracking-tight">
              J<span className="text-[#38bdf8]">Forecast</span>
            </Link>
            <nav className="flex gap-5 text-sm text-[#8fa3bf]">
              {NAV.map((n) => (
                <Link key={n.href} href={n.href} className="hover:text-[#e2e8f0]">
                  {n.label}
                </Link>
              ))}
            </nav>
            <span className="ml-auto hidden rounded-full border border-[#1f2b45] px-3 py-1 text-xs text-[#8fa3bf] sm:inline">
              M5 validation round · d₁₉₁₄–d₁₉₄₁ · official WRMSSE weights
            </span>
          </div>
        </header>
        <main className="mx-auto max-w-7xl px-6 py-8">{children}</main>
        <footer className="border-t border-[#1f2b45] px-6 py-4 text-center text-xs text-[#8fa3bf]">
          Data made available by Walmart through the M5 competition on Kaggle · the dashboard
          only reads pipeline artifacts, it never recomputes
        </footer>
      </body>
    </html>
  );
}
