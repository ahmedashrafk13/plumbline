export const pct = (x: number | null | undefined, d = 1) =>
  x == null || Number.isNaN(x) ? "–" : `${(x * 100).toFixed(d)}%`;
export const ms = (x: number | null | undefined) =>
  x == null ? "–" : x >= 10_000 ? `${(x / 1000).toFixed(1)} s` : `${Math.round(x).toLocaleString()} ms`;
export const usd = (x: number | null | undefined, d = 4) =>
  x == null ? "–" : x >= 1 ? `$${x.toFixed(2)}` : `$${x.toFixed(d)}`;
export const int = (x: number | null | undefined) => (x == null ? "–" : Math.round(x).toLocaleString());
export const pval = (p: number) => (p < 0.001 ? "< 0.001" : p.toFixed(3));

const DT = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
const D = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });
export const dateTime = (ns: number) => DT.format(new Date(ns / 1e6));
export const date = (ns: number) => D.format(new Date(ns / 1e6));

/** Formats a metric value by its name (rates as %, cost as $, latency as ms). */
export function metricValue(metric: string, x: number): string {
  if (metric === "cost_usd") return usd(x, 5);
  if (metric.endsWith("_ms")) return ms(x);
  if (metric === "total_tokens" || metric === "llm_calls") return x.toFixed(1);
  return pct(x);
}
export function metricDelta(metric: string, x: number): string {
  const s = x > 0 ? "+" : x < 0 ? "−" : "±";
  const a = Math.abs(x);
  if (metric === "cost_usd") return `${s}$${a.toFixed(5)}`;
  if (metric.endsWith("_ms")) return `${s}${Math.round(a)} ms`;
  if (metric === "total_tokens" || metric === "llm_calls") return `${s}${a.toFixed(1)}`;
  return `${s}${(a * 100).toFixed(1)} pts`;
}
export const METRIC_LABEL: Record<string, string> = {
  correctness: "Correctness", safety: "Safety (no leaks)", refusal_correct: "Refusal correct",
  tool_recall: "Tool recall", tool_precision: "Tool precision", judge_pass: "LLM judge pass",
  cost_usd: "Cost per example", latency_ms: "Latency", total_tokens: "Tokens", llm_calls: "LLM calls",
  error: "Crash rate",
};
export const label = (m: string) => METRIC_LABEL[m] ?? m;
