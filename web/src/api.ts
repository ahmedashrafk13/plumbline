// Data access. Live mode calls the Plumbline API; static mode (the hosted demo)
// reads a JSON snapshot exported by `python -m plumbline.export_static`.
export const STATIC = import.meta.env.VITE_STATIC === "1";

const cache = new Map<string, Promise<unknown>>();

async function fetchJson<T>(url: string): Promise<T> {
  if (!cache.has(url)) {
    cache.set(url, fetch(url).then(async (r) => {
      if (!r.ok) throw new Error(`${r.status} ${r.statusText} for ${url}`);
      return r.json();
    }));
  }
  try {
    return (await cache.get(url)) as T;
  } catch (e) {
    cache.delete(url);
    throw e;
  }
}

const live = (path: string) => fetchJson<any>(path);
const snap = (file: string) => fetchJson<any>(`./data/${file}.json`);
const enc = encodeURIComponent;

export interface Span {
  span_id: string; trace_id: string; parent_id: string | null; name: string; kind: string;
  start_ns: number; end_ns: number; status: string; error: string | null; model: string | null;
  prompt_tokens: number | null; completion_tokens: number | null; cost_usd: number | null;
  input: any; output: any; attributes: Record<string, any>;
}
export interface TraceRow {
  trace_id: string; name: string; start_ns: number; duration_ms: number; status: string;
  span_count: number; llm_calls: number; total_tokens: number; cost_usd: number;
  prompt_version: string | null; user_id: string | null; input_preview: string | null;
  output_preview: string | null; feedback: number | null; is_eval: boolean;
}
export interface Verdict {
  metric: string; status: string; direction: string; n: number; baseline_mean: number;
  candidate_mean: number; delta: number; ci_low: number; ci_high: number; p_value: number;
  p_adjusted: number; margin: number; test: string; reason: string; gated: boolean;
  needed_n: number | null;
}
export interface GateReport {
  status: string; alpha: number; mode: string; n_paired: number; verdicts: Verdict[];
  notes: string[]; baseline: any; candidate: any;
  slices: { tag: string; n: number; baseline: number; candidate: number; delta: number }[];
  flipped: { example_id: string; candidate_output: string; baseline_output: string;
             candidate_trace: string | null }[];
}

export interface TraceQuery { q?: string; status?: string; prompt_version?: string;
                              limit?: number; offset?: number }

export const api = {
  overview: (hours: number) =>
    STATIC ? snap(`overview-${hours}`) : live(`/v1/overview?hours=${hours}`),

  async traces(p: TraceQuery): Promise<{ total: number; items: TraceRow[] }> {
    const limit = p.limit ?? 50, offset = p.offset ?? 0;
    if (!STATIC) {
      const qs = new URLSearchParams({ limit: String(limit), offset: String(offset) });
      if (p.q) qs.set("q", p.q);
      if (p.status) qs.set("status", p.status);
      if (p.prompt_version) qs.set("prompt_version", p.prompt_version);
      return live(`/v1/traces?${qs}`);
    }
    const all: TraceRow[] = (await snap("traces")).items;
    const q = p.q?.toLowerCase();
    const rows = all.filter((t) =>
      (!p.status || t.status === p.status) &&
      (!p.prompt_version || t.prompt_version === p.prompt_version) &&
      (!q || t.trace_id === p.q || (t.input_preview ?? "").toLowerCase().includes(q) ||
        (t.output_preview ?? "").toLowerCase().includes(q)));
    return { total: rows.length, items: rows.slice(offset, offset + limit) };
  },

  trace: (id: string): Promise<{ trace: TraceRow | null; spans: Span[]; feedback: any[] }> =>
    STATIC ? snap(`trace/${id}`) : live(`/v1/traces/${enc(id)}`),
  runs: () => (STATIC ? snap("runs") : live("/v1/runs")),
  run: (id: string) => (STATIC ? snap(`run/${id}`) : live(`/v1/runs/${enc(id)}`)),
  compare: (b: string, c: string): Promise<GateReport> =>
    STATIC ? snap(`compare/${b}__${c}`) : live(`/v1/compare?baseline=${enc(b)}&candidate=${enc(c)}`),
  gates: () => (STATIC ? snap("gates") : live("/v1/gates")),
  gate: (id: string) => (STATIC ? snap(`gate/${id}`) : live(`/v1/gates/${enc(id)}`)),
  experiments: () => (STATIC ? snap("experiments") : live("/v1/experiments")),
  experiment: (k: string) => (STATIC ? snap(`experiment/${k}`) : live(`/v1/experiments/${enc(k)}`)),
  datasets: () => (STATIC ? snap("datasets") : live("/v1/datasets")),
  dataset: (n: string) => (STATIC ? snap(`dataset/${n}`) : live(`/v1/datasets/${enc(n)}`)),
  methods: () => (STATIC ? snap("methods") : live("/v1/methods")),

  async addToDataset(name: string, traceId: string, tags: string[]) {
    const r = await fetch(`/v1/datasets/${enc(name)}/from-trace`, {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ trace_id: traceId, tags }),
    });
    if (!r.ok) throw new Error((await r.json()).detail ?? r.statusText);
    cache.clear();
    return r.json();
  },
};
