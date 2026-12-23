import { useEffect, useState } from "react";
import type { GateReport, Verdict } from "./api";
import { DeltaBar } from "./components/charts";
import { label, metricDelta, metricValue, pval } from "./format";

/* -- hash router (works on static hosting) ---------------------------------- */
export interface Route { parts: string[]; query: URLSearchParams }
function parse(): Route {
  const h = window.location.hash.replace(/^#\/?/, "");
  const [path, qs] = h.split("?");
  return { parts: path ? path.split("/").map(decodeURIComponent) : [], query: new URLSearchParams(qs ?? "") };
}
export function useRoute(): Route {
  const [r, setR] = useState(parse);
  useEffect(() => {
    const on = () => { setR(parse()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return r;
}
export const go = (path: string) => { window.location.hash = path; };

/* -- data hook ---------------------------------------------------------------- */
export function useData<T>(fn: () => Promise<T>, deps: unknown[]): { data?: T; error?: string } {
  const [s, setS] = useState<{ data?: T; error?: string }>({});
  useEffect(() => {
    let live = true;
    setS({});
    fn().then((data) => live && setS({ data }), (e) => live && setS({ error: String(e.message ?? e) }));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return s;
}
export function Loading({ error }: { error?: string }) {
  return error ? <div className="err-box">Could not load: {error}</div> : <div className="loading">Loading…</div>;
}

export function Status({ s }: { s: string }) {
  return <span className={`status ${s}`}>{s}</span>;
}

/* -- verdict table: one row per metric, CI plot on a per-unit shared scale ----- */
function unit(m: string) {
  return m === "cost_usd" ? "cost" : m.endsWith("_ms") ? "ms" : m === "total_tokens" || m === "llm_calls" ? "count" : "rate";
}
export function VerdictTable({ report }: { report: GateReport }) {
  const groups = new Map<string, Verdict[]>();
  report.verdicts.forEach((v) => groups.set(unit(v.metric), [...(groups.get(unit(v.metric)) ?? []), v]));
  const domain = (vs: Verdict[]): [number, number] => {
    const xs = vs.flatMap((v) => [v.ci_low, v.ci_high, 0, v.direction === "higher" ? -v.margin : v.margin]);
    const m = Math.max(...xs.map(Math.abs)) * 1.1 || 1;
    return [-m, m];
  };
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr><th>Metric</th><th className="num">Baseline</th><th className="num">Candidate</th>
            <th className="num">Change [95% CI]</th><th>Change, shared scale</th>
            <th className="num">p (Holm)</th><th>Verdict</th></tr>
        </thead>
        <tbody>
          {[...groups.values()].flatMap((vs) => {
            const d = domain(vs);
            return vs.map((v) => (
              <tr key={v.metric}>
                <td>{label(v.metric)}<div className="sub">{v.direction === "higher" ? "higher is better" : "lower is better"}
                  {!v.gated && " · report only"}</div></td>
                <td className="num">{metricValue(v.metric, v.baseline_mean)}</td>
                <td className="num">{metricValue(v.metric, v.candidate_mean)}</td>
                <td className="num">{metricDelta(v.metric, v.delta)}
                  <div className="sub">{metricDelta(v.metric, v.ci_low)} to {metricDelta(v.metric, v.ci_high)}</div></td>
                <td><DeltaBar lo={v.ci_low} hi={v.ci_high} est={v.delta} domain={d} status={v.status}
                              margin={v.margin} harmLeft={v.direction === "higher"} /></td>
                <td className="num">{v.status === "improved" ? "–" : pval(v.p_adjusted)}</td>
                <td><Status s={v.status} /><div className="sub" style={{ maxWidth: 300 }}>{v.reason}</div></td>
              </tr>
            ));
          })}
        </tbody>
      </table>
      <p className="sub" style={{ marginTop: 8 }}>
        Dot: estimated change; line: 95% BCa bootstrap interval for that metric alone; shaded
        region: worse than the metric's practical margin. Verdicts use Holm-adjusted p-values across
        all gated metrics, so a single interval can exclude zero while the verdict is only a warning.
        Rows sharing a unit share a scale.
      </p>
    </div>
  );
}

export function GateDetails({ report }: { report: GateReport }) {
  return (
    <>
      <VerdictTable report={report} />
      {report.notes.length > 0 && (
        <ul className="sub" style={{ marginTop: 8 }}>{report.notes.map((n) => <li key={n}>{n}</li>)}</ul>
      )}
      <div className="two-col">
        {report.slices.length > 0 && (
          <div>
            <h3>Where correctness changed most</h3>
            <table>
              <thead><tr><th>Tag</th><th className="num">n</th><th className="num">Baseline</th>
                <th className="num">Candidate</th><th className="num">Change</th></tr></thead>
              <tbody>{report.slices.slice(0, 8).map((s) => (
                <tr key={s.tag}><td><code>{s.tag}</code></td><td className="num">{s.n}</td>
                  <td className="num">{metricValue("correctness", s.baseline)}</td>
                  <td className="num">{metricValue("correctness", s.candidate)}</td>
                  <td className="num" style={{ color: s.delta < -0.001 ? "var(--accent)" : undefined }}>
                    {metricDelta("correctness", s.delta)}</td></tr>))}</tbody>
            </table>
          </div>
        )}
        {report.flipped.length > 0 && (
          <div>
            <h3>Examples that passed before and fail now</h3>
            <table>
              <thead><tr><th>Example</th><th>Candidate answer</th></tr></thead>
              <tbody>{report.flipped.map((f) => (
                <tr key={f.example_id}>
                  <td style={{ whiteSpace: "nowrap" }}><code>{f.example_id}</code>{f.candidate_trace && (
                    <div><a href={`#/traces/${f.candidate_trace}`} className="sub">trace</a></div>)}</td>
                  <td style={{ fontSize: 13 }}>{f.candidate_output}</td></tr>))}</tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
