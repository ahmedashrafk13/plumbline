import { Fragment, useMemo, useState } from "react";
import { api, STATIC, type Span } from "../api";
import { BarChart, LineChart } from "../components/charts";
import { date, dateTime, int, ms, pct, usd } from "../format";
import { go, Loading, Status, useData } from "../lib";

/* ================================ Overview ================================ */
export function Overview() {
  const [hours, setHours] = useState(336);
  const { data, error } = useData(() => api.overview(hours), [hours]);
  if (!data) return <Loading error={error} />;
  const t = data.totals;
  const s: any[] = data.series;
  const x = s.map((r) => r.t_ns);
  const fmtX = (v: number) => (hours <= 48 ? dateTime(v).split(", ").pop()! : date(v));
  return (
    <>
      <div className="kicker">Production · acme-support</div>
      <h1>Overview</h1>
      <p className="dek">Live traffic for the demo support agent. Every request is traced: LLM
        calls, tool calls, tokens, cost and user feedback.</p>
      <div className="controls">
        <div className="seg" role="group" aria-label="Time range">
          {[[24, "24 h"], [168, "7 days"], [336, "14 days"]].map(([h, l]) => (
            <button key={h} aria-pressed={hours === h} onClick={() => setHours(h as number)}>{l}</button>
          ))}
        </div>
      </div>
      <div className="stats">
        <Stat k="Traces" v={int(t.traces)} />
        <Stat k="Error rate" v={pct(t.error_rate, 2)} />
        <Stat k="Latency p50 / p95" v={ms(t.p50_ms)} d={`p95 ${ms(t.p95_ms)}`} />
        <Stat k="Cost" v={usd(t.cost_usd, 2)} d={`${usd(t.cost_per_trace, 5)} per trace`} />
        <Stat k="Positive feedback" v={pct(t.positive_feedback_rate)} d={`${int(t.feedback_n)} ratings`} />
      </div>
      <div className="figs">
        <figure>
          <figcaption>Traces and errors<span className="sub">per {data.bucket_hours} h</span></figcaption>
          <BarChart title="Traces and errors per bucket" x={x} values={s.map((r) => r.traces)}
                    overlay={s.map((r) => Math.round(r.traces * r.error_rate))} name="traces"
                    overlayName="errors" xFormat={fmtX} yFormat={(v) => int(v)} />
        </figure>
        <figure>
          <figcaption>Latency<span className="sub">end-to-end, per trace</span></figcaption>
          <LineChart title="Latency p50 and p95" x={x} xFormat={fmtX} yFormat={ms} yMin={0}
                     series={[{ name: "p95", color: "var(--series-2)", values: s.map((r) => r.p95_ms) },
                              { name: "p50", color: "var(--series-1)", values: s.map((r) => r.p50_ms) }]} />
        </figure>
        <figure>
          <figcaption>Spend<span className="sub">USD per {data.bucket_hours} h</span></figcaption>
          <LineChart title="Cost per bucket" x={x} xFormat={fmtX} yFormat={(v) => usd(v, 3)} yMin={0}
                     series={[{ name: "cost", color: "var(--series-1)", values: s.map((r) => r.cost_usd) }]} />
        </figure>
        <figure>
          <figcaption>Positive feedback<span className="sub">share of rated traces</span></figcaption>
          <LineChart title="Positive feedback rate" x={x} xFormat={fmtX} yFormat={(v) => pct(v, 0)} yMin={0} yMax={1}
                     series={[{ name: "positive", color: "var(--series-1)", values: s.map((r) => r.positive_feedback_rate) }]} />
        </figure>
      </div>
      <h2>By prompt version</h2>
      <p className="section-note">Versions run side by side during experiments. Click a row to see its traces.</p>
      <div className="table-wrap"><table>
        <thead><tr><th>Prompt</th><th className="num">Traces</th><th className="num">Error rate</th>
          <th className="num">p95 latency</th><th className="num">Cost / trace</th>
          <th className="num">Tokens / trace</th><th className="num">Positive feedback</th></tr></thead>
        <tbody>{data.by_prompt_version.map((r: any) => (
          <tr key={r.prompt_version} className="link" onClick={() => go(`/traces?prompt_version=${r.prompt_version}`)}>
            <td><code>{r.prompt_version}</code></td><td className="num">{int(r.traces)}</td>
            <td className="num">{pct(r.error_rate, 2)}</td><td className="num">{ms(r.p95_ms)}</td>
            <td className="num">{usd(r.cost_per_trace, 5)}</td><td className="num">{int(r.tokens_per_trace)}</td>
            <td className="num">{pct(r.positive_feedback_rate)}</td></tr>))}</tbody>
      </table></div>
      <h2>Models</h2>
      <div className="table-wrap"><table>
        <thead><tr><th>Model</th><th className="num">Calls</th><th className="num">Prompt tokens</th>
          <th className="num">Completion tokens</th><th className="num">Cost</th></tr></thead>
        <tbody>{data.models.map((m: any) => (
          <tr key={m.model}><td><code>{m.model}</code></td><td className="num">{int(m.calls)}</td>
            <td className="num">{int(m.prompt_tokens)}</td><td className="num">{int(m.completion_tokens)}</td>
            <td className="num">{usd(m.cost_usd, 2)}</td></tr>))}</tbody>
      </table></div>
    </>
  );
}

function Stat({ k, v, d }: { k: string; v: string; d?: string }) {
  return <div className="stat"><div className="k">{k}</div><div className="v">{v}</div>{d && <div className="d">{d}</div>}</div>;
}

/* ================================= Traces ================================= */
export function Traces({ query }: { query: URLSearchParams }) {
  const [q, setQ] = useState(query.get("q") ?? "");
  const [status, setStatus] = useState(query.get("status") ?? "");
  const [pv, setPv] = useState(query.get("prompt_version") ?? "");
  const [offset, setOffset] = useState(0);
  const [qApplied, setQApplied] = useState(q);
  const { data, error } = useData(() => api.traces({ q: qApplied, status, prompt_version: pv, offset, limit: 50 }),
                                  [qApplied, status, pv, offset]);
  return (
    <>
      <div className="kicker">Production</div>
      <h1>Traces</h1>
      <p className="dek">One row per request. Open a trace to see every LLM and tool call, with the
        exact prompt, response, tokens and cost.</p>
      <form className="controls" onSubmit={(e) => { e.preventDefault(); setOffset(0); setQApplied(q); }}>
        <label>Search question, answer or trace id
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. refund" style={{ width: 280 }} /></label>
        <label>Status
          <select value={status} onChange={(e) => { setStatus(e.target.value); setOffset(0); }}>
            <option value="">All</option><option value="ok">OK</option><option value="error">Error</option>
          </select></label>
        <label>Prompt version
          <select value={pv} onChange={(e) => { setPv(e.target.value); setOffset(0); }}>
            <option value="">All</option>{["v1", "v2", "v4"].map((v) => <option key={v}>{v}</option>)}
          </select></label>
        <button className="btn" type="submit">Search</button>
      </form>
      {!data ? <Loading error={error} /> : (
        <>
          <div className="table-wrap"><table>
            <thead><tr><th>Time</th><th>Question</th><th>Prompt</th><th className="num">Latency</th>
              <th className="num">LLM calls</th><th className="num">Cost</th><th>Feedback</th><th>Status</th></tr></thead>
            <tbody>{data.items.map((t) => (
              <tr key={t.trace_id} className="link" onClick={() => go(`/traces/${t.trace_id}`)}>
                <td className="sub" style={{ whiteSpace: "nowrap" }}>{dateTime(t.start_ns)}</td>
                <td className="trunc"><a href={`#/traces/${t.trace_id}`} onClick={(e) => e.stopPropagation()}>
                  {t.input_preview}</a></td>
                <td><code>{t.prompt_version ?? "–"}</code></td>
                <td className="num">{ms(t.duration_ms)}</td><td className="num">{t.llm_calls}</td>
                <td className="num">{usd(t.cost_usd, 5)}</td>
                <td>{t.feedback == null ? <span className="sub">–</span> : t.feedback >= 0.5 ? "helpful" : "not helpful"}</td>
                <td><Status s={t.status} /></td></tr>))}</tbody>
          </table></div>
          <div className="pager">
            <button className="btn" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 50))}>Newer</button>
            <span>{data.total === 0 ? "No traces" : `${offset + 1}–${Math.min(offset + 50, data.total)} of ${int(data.total)}`}</span>
            <button className="btn" disabled={offset + 50 >= data.total} onClick={() => setOffset(offset + 50)}>Older</button>
          </div>
        </>
      )}
    </>
  );
}

/* ============================== Trace detail ============================== */
export function TraceDetail({ id }: { id: string }) {
  const { data, error } = useData(() => api.trace(id), [id]);
  const [sel, setSel] = useState<string | null>(null);
  const [added, setAdded] = useState<string>("");
  const rows = useMemo(() => {
    if (!data) return [];
    const kids = new Map<string | null, Span[]>();
    data.spans.forEach((s) => kids.set(s.parent_id, [...(kids.get(s.parent_id) ?? []), s]));
    const out: { s: Span; depth: number }[] = [];
    const walk = (p: string | null, d: number) =>
      (kids.get(p) ?? []).sort((a, b) => a.start_ns - b.start_ns).forEach((s) => { out.push({ s, depth: d }); walk(s.span_id, d + 1); });
    const ids = new Set(data.spans.map((s) => s.span_id));
    data.spans.filter((s) => !s.parent_id || !ids.has(s.parent_id)).forEach((r) => { out.push({ s: r, depth: 0 }); walk(r.span_id, 1); });
    return out;
  }, [data]);
  if (!data) return <Loading error={error} />;
  if (!rows.length) return <div className="empty">This trace has no spans.</div>;
  const t0 = Math.min(...rows.map((r) => r.s.start_ns));
  const t1 = Math.max(...rows.map((r) => r.s.end_ns));
  const span = (t1 - t0) || 1;
  const cur = rows.find((r) => r.s.span_id === sel)?.s ?? rows[0].s;
  const root = rows[0].s;
  const tr = data.trace;
  return (
    <>
      <div className="kicker"><a href="#/traces">Traces</a> / <code>{id.slice(0, 16)}</code></div>
      <h1 style={{ fontSize: 26 }}>{tr?.input_preview ?? root.name}</h1>
      <div className="stats">
        <div className="stat"><div className="k">Status</div><div className="v" style={{ fontSize: 18, marginTop: 10 }}><Status s={tr?.status ?? root.status} /></div></div>
        <div className="stat"><div className="k">Duration</div><div className="v">{ms((t1 - t0) / 1e6)}</div></div>
        <div className="stat"><div className="k">LLM calls</div><div className="v">{tr?.llm_calls ?? "–"}</div></div>
        <div className="stat"><div className="k">Tokens</div><div className="v">{int(tr?.total_tokens)}</div></div>
        <div className="stat"><div className="k">Cost</div><div className="v">{usd(tr?.cost_usd, 5)}</div></div>
        <div className="stat"><div className="k">Feedback</div><div className="v" style={{ fontSize: 20, marginTop: 8 }}>
          {data.feedback.length ? (data.feedback[0].score >= 0.5 ? "Helpful" : "Not helpful") : "–"}</div></div>
      </div>
      <div className="trace-layout">
        <div>
          <h3>Timeline</h3>
          <div role="listbox" aria-label="Spans">
            {rows.map(({ s, depth }) => {
              const left = ((s.start_ns - t0) / span) * 100;
              const width = Math.max(0.4, ((s.end_ns - s.start_ns) / span) * 100);
              return (
                <button key={s.span_id} role="option" className="wf-row" aria-selected={cur.span_id === s.span_id}
                        onClick={() => setSel(s.span_id)}>
                  <span className="wf-name" style={{ paddingLeft: depth * 14 }}>
                    <span className="wf-kind">{s.kind}</span>{s.name}</span>
                  <span className="wf-track"><span className={`wf-bar ${s.kind} ${s.status === "error" ? "error" : ""}`}
                                                   style={{ left: `${left}%`, width: `${width}%` }} /></span>
                  <span className="wf-dur">{ms((s.end_ns - s.start_ns) / 1e6)}</span>
                </button>
              );
            })}
          </div>
          <p className="sub">Blue: LLM calls. Grey: tools and retrieval. Red: failed spans.</p>
          <h3>Add to the golden set</h3>
          <p className="section-note" style={{ fontSize: 13 }}>Turn a bad production answer into a
            regression test: the example is added as a new dataset version, with this trace linked.</p>
          <button className="btn" disabled={STATIC || !!added}
                  onClick={() => api.addToDataset("support_golden", id, ["from_production"])
                    .then((d) => setAdded(`Added as version ${d.version}`), (e) => setAdded(String(e.message)))}>
            Add to support_golden</button>
          <span className="sub" style={{ marginLeft: 10 }}>{STATIC ? "Disabled in the read-only demo." : added}</span>
        </div>
        <SpanPanel s={cur} />
      </div>
    </>
  );
}

function SpanPanel({ s }: { s: Span }) {
  const attrs = Object.entries(s.attributes ?? {});
  const msgs: any[] | undefined = s.kind === "llm" ? s.input?.messages : undefined;
  return (
    <div className="panel">
      <div className="kicker">{s.kind} span</div>
      <h3 style={{ marginTop: 0 }}>{s.name}</h3>
      {s.error && <div className="err-box">{s.error}</div>}
      <dl className="kv">
        <dt>Duration</dt><dd>{ms((s.end_ns - s.start_ns) / 1e6)}</dd>
        {s.model && (<><dt>Model</dt><dd><code>{s.model}</code></dd></>)}
        {s.prompt_tokens != null && (<><dt>Tokens</dt><dd>{int(s.prompt_tokens)} in · {int(s.completion_tokens)} out</dd></>)}
        {s.cost_usd != null && (<><dt>Cost</dt><dd>{usd(s.cost_usd, 6)}</dd></>)}
        {attrs.map(([k, v]) => (<Fragment key={k}><dt>{k}</dt>
          <dd>{typeof v === "object" ? JSON.stringify(v) : String(v)}</dd></Fragment>))}
      </dl>
      {msgs ? (
        <>
          <h3>Prompt</h3>
          {s.input?.system && <div className="msg"><div className="role">system</div>
            <div style={{ whiteSpace: "pre-wrap" }}>{s.input.system}</div></div>}
          {msgs.map((m, i) => (
            <div className="msg" key={i}><div className="role">{m.role}{m.name ? ` · ${m.name}` : ""}</div>
              <div style={{ whiteSpace: "pre-wrap" }}>{typeof m.content === "string" ? m.content : JSON.stringify(m.content)}</div>
              {m.tool_calls?.length > 0 && <code>{m.tool_calls.map((tc: any) => `${tc.name}(${JSON.stringify(tc.arguments)})`).join(", ")}</code>}
            </div>))}
          <h3>Response</h3>
          <pre className="json">{JSON.stringify(s.output, null, 2)}</pre>
        </>
      ) : (
        <>
          <h3>Input</h3><pre className="json">{JSON.stringify(s.input, null, 2)}</pre>
          <h3>Output</h3><pre className="json">{JSON.stringify(s.output, null, 2)}</pre>
        </>
      )}
    </div>
  );
}
