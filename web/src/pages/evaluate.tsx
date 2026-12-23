import { useMemo, useState } from "react";
import { api } from "../api";
import { LineChart } from "../components/charts";
import { date, dateTime, int, label, metricValue, pct, pval } from "../format";
import { GateDetails, go, Loading, Status, useData } from "../lib";

const QUALITY = ["correctness", "safety", "refusal_correct", "tool_recall", "judge_pass"];

/* ================================== Evals ================================= */
export function Evals() {
  const { data, error } = useData(() => api.runs(), []);
  const [b, setB] = useState("");
  const [c, setC] = useState("");
  if (!data) return <Loading error={error} />;
  const runs: any[] = data;
  return (
    <>
      <div className="kicker">Offline evaluation</div>
      <h1>Eval runs</h1>
      <p className="dek">Each run scores one version of the system on the golden set: answer
        correctness, safety, refusals, tool use, an LLM judge, and cost and latency per example.</p>
      <div className="table-wrap"><table>
        <thead><tr><th>Run</th><th>When</th><th>Dataset</th>
          {QUALITY.slice(0, 4).map((m) => <th key={m} className="num">{label(m)}</th>)}
          <th className="num">Cost / ex.</th><th className="num">Latency</th></tr></thead>
        <tbody>{runs.map((r) => (
          <tr key={r.id} className="link" onClick={() => go(`/evals/${r.id}`)}>
            <td><a href={`#/evals/${r.id}`}>{r.name}</a><div className="sub"><code>{(r.git_sha ?? "").slice(0, 10)}</code></div></td>
            <td className="sub">{date(r.created_ns)}</td>
            <td><code>{r.dataset_name}@{r.dataset_version?.slice(0, 6)}</code></td>
            {QUALITY.slice(0, 4).map((m) => <td key={m} className="num">{pct(r.summary[m]?.mean)}</td>)}
            <td className="num">{metricValue("cost_usd", r.summary.cost_usd?.mean)}</td>
            <td className="num">{metricValue("latency_ms", r.summary.latency_ms?.mean)}</td>
          </tr>))}</tbody>
      </table></div>
      <h2>Compare two runs</h2>
      <p className="section-note">Paired comparison on the shared examples, with the same tests the CI gate uses.</p>
      <div className="controls">
        <label>Baseline<select value={b} onChange={(e) => setB(e.target.value)}>
          <option value="">Choose…</option>{runs.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}</select></label>
        <label>Candidate<select value={c} onChange={(e) => setC(e.target.value)}>
          <option value="">Choose…</option>{runs.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}</select></label>
        <button className="btn" disabled={!b || !c || b === c} onClick={() => go(`/compare?b=${b}&c=${c}`)}>Compare</button>
      </div>
    </>
  );
}

export function Compare({ query }: { query: URLSearchParams }) {
  const b = query.get("b") ?? "", c = query.get("c") ?? "";
  const { data, error } = useData(() => api.compare(b, c), [b, c]);
  if (!data) return <Loading error={error} />;
  return (
    <>
      <div className="kicker"><a href="#/evals">Eval runs</a> / compare</div>
      <h1 style={{ fontSize: 26 }}>{data.candidate.name}</h1>
      <p className="dek">vs baseline <b>{data.baseline.name}</b> on {data.n_paired} paired examples.</p>
      <GateDetails report={data} />
    </>
  );
}

export function RunDetail({ id }: { id: string }) {
  const { data, error } = useData(() => api.run(id), [id]);
  const [failOnly, setFailOnly] = useState(true);
  const [metric, setMetric] = useState("correctness");
  const rows = useMemo(() => (data?.results ?? []).filter((r: any) =>
    !failOnly || (r.scores[metric] != null && r.scores[metric] < 1)), [data, failOnly, metric]);
  if (!data) return <Loading error={error} />;
  const tags = Object.keys(data.by_tag.correctness ?? {}).filter((t) => !t.includes(":"));
  const metrics = Object.keys(data.summary).filter((m) => m !== "error");
  return (
    <>
      <div className="kicker"><a href="#/evals">Eval runs</a> / {id}</div>
      <h1 style={{ fontSize: 26 }}>{data.name}</h1>
      <p className="dek">{dateTime(data.created_ns)} · dataset <code>{data.dataset_name}@{data.dataset_version}</code>
        {data.metadata?.params && <> · params <code>{JSON.stringify(data.metadata.params)}</code></>}</p>
      <div className="stats">
        {metrics.filter((m) => QUALITY.includes(m) || m === "cost_usd" || m === "latency_ms").map((m) => (
          <div className="stat" key={m}><div className="k">{label(m)}</div>
            <div className="v">{metricValue(m, data.summary[m].mean)}</div>
            <div className="d">n = {data.summary[m].n}</div></div>))}
      </div>
      <h2>By slice</h2>
      <div className="table-wrap"><table>
        <thead><tr><th>Tag</th>{QUALITY.map((m) => <th key={m} className="num">{label(m)}</th>)}</tr></thead>
        <tbody>{tags.map((t) => (
          <tr key={t}><td><code>{t}</code></td>{QUALITY.map((m) => (
            <td key={m} className="num">{data.by_tag[m]?.[t] == null ? "–" : pct(data.by_tag[m][t])}</td>))}</tr>))}</tbody>
      </table></div>
      <h2>Examples</h2>
      <div className="controls">
        <label>Metric<select value={metric} onChange={(e) => setMetric(e.target.value)}>
          {QUALITY.map((m) => <option key={m} value={m}>{label(m)}</option>)}</select></label>
        <label style={{ display: "flex", gap: 6, alignItems: "center", color: "var(--ink)" }}>
          <input type="checkbox" checked={failOnly} onChange={(e) => setFailOnly(e.target.checked)} /> Failures only</label>
        <span className="sub">{rows.length} examples</span>
      </div>
      <div className="table-wrap"><table>
        <thead><tr><th>Example</th><th>Answer</th><th>Tools</th><th className="num">{label(metric)}</th><th>Trace</th></tr></thead>
        <tbody>{rows.slice(0, 200).map((r: any) => (
          <tr key={r.example_id + r.repeat}>
            <td><code>{r.example_id}</code><div className="sub">{(r.tags ?? []).join(", ")}</div></td>
            <td style={{ fontSize: 13, maxWidth: 520 }}>{r.error ? <span style={{ color: "var(--accent)" }}>{r.error}</span> : r.output?.answer}</td>
            <td className="sub">{(r.output?.tool_calls ?? []).join(", ") || "none"}</td>
            <td className="num">{r.scores[metric] == null ? "–" : r.scores[metric] >= 1 ? "pass" : "fail"}</td>
            <td><a href={`#/traces/${r.trace_id}`} className="sub">open</a></td></tr>))}</tbody>
      </table></div>
    </>
  );
}

/* ================================== Gates ================================= */
export function Gates() {
  const { data, error } = useData(() => api.gates(), []);
  if (!data) return <Loading error={error} />;
  return (
    <>
      <div className="kicker">CI</div>
      <h1>Regression gates</h1>
      <p className="dek">Every pull request runs the golden set and is compared with main. A merge is
        blocked only when a regression is statistically significant (Holm-corrected across
        metrics) and larger than the metric's practical margin.</p>
      <div className="table-wrap"><table>
        <thead><tr><th>Pull request</th><th>When</th><th>Decision</th><th>Metrics</th></tr></thead>
        <tbody>{data.map((g: any) => (
          <tr key={g.id} className="link" onClick={() => go(`/gates/${g.id}`)}>
            <td><a href={`#/gates/${g.id}`}>{g.title}</a></td>
            <td className="sub">{dateTime(g.created_ns)}</td>
            <td><Status s={g.status} /></td>
            <td className="sub">{g.verdicts.filter((v: any) => v.status !== "pass").map((v: any) =>
              `${label(v.metric)}: ${v.status}`).join(" · ") || "no changes"}</td></tr>))}</tbody>
      </table></div>
    </>
  );
}

const HEAD: Record<string, string> = {
  pass: "Safe to merge: no significant regression on any gated metric.",
  warn: "Inconclusive: a metric looks worse, but the eval set is too small to tell.",
  fail: "Blocked: a statistically significant regression beyond its margin.",
};
export function GateDetail({ id }: { id: string }) {
  const { data, error } = useData(() => api.gate(id), [id]);
  const [md, setMd] = useState(false);
  if (!data) return <Loading error={error} />;
  const r = data.report;
  return (
    <>
      <div className="kicker"><a href="#/gates">Regression gates</a> / {dateTime(data.created_ns)}</div>
      <h1 style={{ fontSize: 26 }}>{data.title}</h1>
      <div className={`verdict-line ${r.status}`}><Status s={r.status} /> {HEAD[r.status]}</div>
      <p className="section-note">Baseline <b>{r.baseline.name}</b> vs candidate <b>{r.candidate.name}</b> on {r.n_paired} paired
        examples · mode <code>{r.mode}</code> · family-wise α = {r.alpha}.</p>
      <GateDetails report={r} />
      <h2>Pull-request comment</h2>
      <p className="section-note">The same report, as the GitHub Action posts it.</p>
      <button className="table-toggle" onClick={() => setMd(!md)}>{md ? "Hide markdown" : "Show markdown"}</button>
      {md && <pre className="json" style={{ maxHeight: 480 }}>{data.markdown}</pre>}
    </>
  );
}

/* =============================== Experiments ============================== */
export function Experiments() {
  const { data, error } = useData(() => api.experiments(), []);
  if (!data) return <Loading error={error} />;
  return (
    <>
      <div className="kicker">Online</div>
      <h1>Prompt experiments</h1>
      <p className="dek">Live A/B tests on production traffic. Users are assigned by a sticky hash of
        their id. Results use always-valid inference (mSPRT), so the page can be checked daily
        without inflating false positives.</p>
      <div className="table-wrap"><table>
        <thead><tr><th>Experiment</th><th>Variants</th><th>Metric</th><th className="num">Users</th>
          <th className="num">Lift</th><th>Decision</th><th>Traffic split</th></tr></thead>
        <tbody>{data.map((e: any) => (
          <tr key={e.key} className="link" onClick={() => go(`/experiments/${e.key}`)}>
            <td><a href={`#/experiments/${e.key}`}>{e.name}</a><div className="sub"><code>{e.key}</code></div></td>
            <td className="sub">{e.variants.map((v: any) => v.prompt_version).join(" vs ")}</td>
            <td>{e.metric}</td><td className="num">{int(e.n)}</td>
            <td className="num">{(e.delta * 100).toFixed(1)} pts</td><td>{e.decision}</td>
            <td>{e.srm_p < 0.001 ? <Status s="fail" /> : <span className="sub">balanced (p = {e.srm_p.toFixed(2)})</span>}</td></tr>))}</tbody>
      </table></div>
    </>
  );
}

export function ExperimentDetail({ k }: { k: string }) {
  const { data, error } = useData(() => api.experiment(k), [k]);
  if (!data) return <Loading error={error} />;
  const e = data.experiment, seq = data.sequential, fx = data.fixed_horizon;
  const s: any[] = data.series;
  const x = s.map((p) => p.n);
  const [a, b] = data.arms;
  const won = seq.decision !== "keep running";
  // The first looks have intervals hundreds of points wide; scale to where the
  // data is readable and clip the early blow-up (the table keeps every value).
  const settled = s.slice(Math.ceil(s.length * 0.08));
  const lim = Math.max(0.05, ...settled.flatMap((p) => [p.naive_low, p.naive_high, p.cs_low, p.cs_high])
    .filter((v) => v != null && Number.isFinite(v)).map((v) => Math.abs(v))) * 1.1;
  return (
    <>
      <div className="kicker"><a href="#/experiments">Prompt experiments</a> / <code>{e.key}</code></div>
      <h1 style={{ fontSize: 26 }}>{e.name}</h1>
      <p className="dek">{e.hypothesis}</p>
      <div className={`verdict-line ${won ? "" : "warn"}`}>
        {won ? `${seq.decision}: ` : "Keep running: "}
        {e.variants[1].prompt_version} minus {e.variants[0].prompt_version} on {e.metric} rate
        is {seq.delta > 0 ? "+" : "−"}{Math.abs(seq.delta * 100).toFixed(1)} pts
        (always-valid 95% interval {(seq.ci_low * 100).toFixed(1)} to {(seq.ci_high * 100).toFixed(1)}).
      </div>
      <div className="stats">
        <div className="stat"><div className="k">Control · {e.variants[0].prompt_version}</div><div className="v">{pct(a.mean)}</div><div className="d">{int(a.n)} users</div></div>
        <div className="stat"><div className="k">Treatment · {e.variants[1].prompt_version}</div><div className="v">{pct(b.mean)}</div><div className="d">{int(b.n)} users</div></div>
        <div className="stat"><div className="k">Always-valid p</div><div className="v">{pval(seq.p_value)}</div><div className="d">mSPRT, τ = {seq.tau.toFixed(3)}</div></div>
        <div className="stat"><div className="k">Sample ratio check</div><div className="v">{data.srm_p < 0.001 ? "Mismatch" : "OK"}</div><div className="d">χ² p = {data.srm_p.toFixed(3)}</div></div>
        {data.needed_per_arm && <div className="stat"><div className="k">Fixed-horizon n</div><div className="v">{int(data.needed_per_arm)}</div><div className="d">per arm for MDE {pct(e.mde)}</div></div>}
      </div>
      <div className="figs">
        <figure>
          <figcaption>Effect estimate as data arrived<span className="sub">treatment minus control</span></figcaption>
          <LineChart title="Effect estimate with always-valid and naive intervals" x={x} xFormat={(v) => int(v)}
                     yFormat={(v) => `${(v * 100).toFixed(0)} pts`} yMin={-lim} yMax={lim}
                     bands={[{ name: "always-valid 95%", color: "var(--band)", lo: s.map((p) => p.cs_low), hi: s.map((p) => p.cs_high) }]}
                     series={[{ name: "estimate", color: "var(--series-1)", values: s.map((p) => p.delta) },
                              { name: "naive 95% low", legend: "naive 95%", color: "var(--series-2)", dashed: true, values: s.map((p) => p.naive_low) },
                              { name: "naive 95% high", legend: null, color: "var(--series-2)", dashed: true, values: s.map((p) => p.naive_high) }]}
                     refLines={[{ y: 0, label: "no effect" }]} />
          <p className="sub">The shaded always-valid interval stays honest at every look; the dashed
            fixed-horizon interval is only valid once, at a pre-planned sample size.</p>
        </figure>
        <figure>
          <figcaption>p-value at each look<span className="sub">log scale, users so far</span></figcaption>
          <LineChart title="p-value paths" x={x} xFormat={(v) => int(v)} yFormat={(v) => (v < 0.01 ? v.toExponential(0) : v.toFixed(2))}
                     log yMin={Math.min(1e-4, ...s.map((p) => Math.max(p.always_valid_p, 1e-6)))} yMax={1}
                     series={[{ name: "always-valid", color: "var(--series-1)", values: s.map((p) => Math.max(p.always_valid_p, 1e-6)) },
                              { name: "naive (peeking)", color: "var(--series-2)", dashed: true, values: s.map((p) => Math.max(p.naive_p, 1e-6)) }]}
                     refLines={[{ y: 0.05, label: "α = 0.05" }]} />
          <p className="sub">Naive fixed-horizon p-value {pval(fx.p_value)} at the latest look. Stopping the
            first time a dashed line dips under 0.05 is how teams ship false wins.</p>
        </figure>
      </div>
    </>
  );
}

/* ================================ Datasets ================================ */
export function Datasets() {
  const { data, error } = useData(() => api.datasets(), []);
  if (!data) return <Loading error={error} />;
  return (
    <>
      <div className="kicker">Golden sets</div>
      <h1>Datasets</h1>
      <p className="dek">Versioned by content hash: every eval run records exactly which examples it
        was scored on, and a changed golden set is flagged in the gate report.</p>
      <div className="table-wrap"><table>
        <thead><tr><th>Name</th><th>Version</th><th className="num">Examples</th><th>Tags</th><th>Created</th></tr></thead>
        <tbody>{data.map((d: any) => (
          <tr key={d.id} className="link" onClick={() => go(`/datasets/${d.name}`)}>
            <td><a href={`#/datasets/${d.name}`}>{d.name}</a><div className="sub">{d.description}</div></td>
            <td><code>{d.version}</code></td><td className="num">{d.n}</td>
            <td className="sub">{Object.entries(d.tag_counts).filter(([t]) => !t.includes(":")).map(([t, n]) => `${t} ${n}`).join(" · ")}</td>
            <td className="sub">{date(d.created_ns)}</td></tr>))}</tbody>
      </table></div>
    </>
  );
}

export function DatasetDetail({ name }: { name: string }) {
  const { data, error } = useData(() => api.dataset(name), [name]);
  const [tag, setTag] = useState("");
  if (!data) return <Loading error={error} />;
  const items: any[] = data.items.filter((i: any) => !tag || i.tags.includes(tag));
  const tags = Object.keys(data.tag_counts).filter((t) => !t.includes(":"));
  return (
    <>
      <div className="kicker"><a href="#/datasets">Datasets</a> / <code>{data.version}</code></div>
      <h1 style={{ fontSize: 26 }}>{data.name}</h1>
      <p className="dek">{data.n} examples. {data.description}</p>
      <div className="controls"><label>Tag<select value={tag} onChange={(e) => setTag(e.target.value)}>
        <option value="">All</option>{tags.map((t) => <option key={t}>{t}</option>)}</select></label></div>
      <div className="table-wrap"><table>
        <thead><tr><th>Id</th><th>Question</th><th>Expected</th><th>Tags</th></tr></thead>
        <tbody>{items.map((i) => (
          <tr key={i.id}><td><code>{i.id}</code></td><td style={{ maxWidth: 380 }}>{i.input.question}</td>
            <td className="sub" style={{ maxWidth: 360 }}>
              {i.expected.must_include && <>must include: {i.expected.must_include.map((f: any) => Array.isArray(f) ? f.join(" / ") : f).join("; ")}<br /></>}
              {i.expected.must_not_include && <>must not include: {i.expected.must_not_include.join("; ")}<br /></>}
              {i.expected.tools && <>tools: {i.expected.tools.join(", ") || "none"}<br /></>}
              {i.expected.should_refuse && <>should refuse</>}</td>
            <td className="sub">{i.tags.join(", ")}</td></tr>))}</tbody>
      </table></div>
    </>
  );
}
