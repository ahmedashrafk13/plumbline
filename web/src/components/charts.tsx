import { useId, useMemo, useRef, useState } from "react";

/* Hand-rolled SVG charts. Rules followed (dataviz skill): one y-axis per chart,
   2px lines, recessive grid, legend for >= 2 series plus direct end labels,
   crosshair + tooltip on hover, and a table view for every chart. */

export interface Series {
  name: string;
  color: string;
  values: (number | null)[];
  dashed?: boolean;
  /** legend entry to show instead of `name`; null hides it (e.g. the second bound of an interval) */
  legend?: string | null;
}
export interface Band { color: string; lo: (number | null)[]; hi: (number | null)[]; name: string }

interface LineProps {
  x: number[];
  series: Series[];
  bands?: Band[];
  xFormat: (v: number) => string;
  yFormat: (v: number) => string;
  height?: number;
  yMin?: number;
  yMax?: number;
  log?: boolean;
  refLines?: { y: number; label: string }[];
  title: string; // used for the accessible name and the table caption
}

const W = 640;
const M = { t: 12, r: 96, b: 26, l: 54 };

function niceTicks(lo: number, hi: number, n = 4): number[] {
  if (!(hi > lo)) return [lo];
  const step0 = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) ?? step0;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toPrecision(12));
  return out;
}

export function LineChart(p: LineProps) {
  const H = p.height ?? 200;
  const ref = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [table, setTable] = useState(false);
  const n = p.x.length;
  const clipId = "clip" + useId().replace(/:/g, "");

  const geom = useMemo(() => {
    const all: number[] = [];
    p.series.forEach((s) => s.values.forEach((v) => v != null && Number.isFinite(v) && all.push(v)));
    p.bands?.forEach((b) => [...b.lo, ...b.hi].forEach((v) => v != null && Number.isFinite(v) && all.push(v)));
    p.refLines?.forEach((r) => all.push(r.y));
    const tf = (v: number) => (p.log ? Math.log10(Math.max(v, 1e-6)) : v);
    let lo = p.yMin ?? (all.length ? Math.min(...all.map(tf)) : 0);
    let hi = p.yMax ?? (all.length ? Math.max(...all.map(tf)) : 1);
    if (p.yMin != null) lo = tf(p.yMin);
    if (p.yMax != null) hi = tf(p.yMax);
    if (hi === lo) { hi += 1; lo -= p.yMin != null ? 0 : 1; }
    const pad = (hi - lo) * 0.06;
    if (p.yMax == null) hi += pad;
    if (p.yMin == null) lo -= pad;
    const x0 = p.x[0] ?? 0, x1 = p.x[n - 1] ?? 1;
    const sx = (v: number) => M.l + ((v - x0) / (x1 - x0 || 1)) * (W - M.l - M.r);
    const sy = (v: number) => M.t + (1 - (tf(v) - lo) / (hi - lo)) * (H - M.t - M.b);
    const ticks = p.log
      ? niceTicks(lo, hi, 4).filter((t) => Number.isInteger(t)).map((t) => 10 ** t)
      : niceTicks(lo, hi, 4);
    const xt = niceTicks(x0, x1, 5);
    return { sx, sy, ticks, xt };
  }, [p.x, p.series, p.bands, p.refLines, p.yMin, p.yMax, p.log, H, n]);

  const path = (vals: (number | null)[]) => {
    let d = "", pen = false;
    vals.forEach((v, i) => {
      if (v == null || !Number.isFinite(v)) { pen = false; return; }
      d += `${pen ? "L" : "M"}${geom.sx(p.x[i]).toFixed(1)},${geom.sy(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  const bandPath = (b: Band) => {
    const idx = b.lo.map((v, i) => (v != null && b.hi[i] != null ? i : -1)).filter((i) => i >= 0);
    if (!idx.length) return "";
    const top = idx.map((i) => `${geom.sx(p.x[i]).toFixed(1)},${geom.sy(b.hi[i]!).toFixed(1)}`);
    const bot = idx.slice().reverse().map((i) => `${geom.sx(p.x[i]).toFixed(1)},${geom.sy(b.lo[i]!).toFixed(1)}`);
    return `M${top.join("L")}L${bot.join("L")}Z`;
  };

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const box = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
    const xs = ((e.clientX - box.left) / box.width) * W;
    let best = 0, bd = Infinity;
    p.x.forEach((v, i) => { const d = Math.abs(geom.sx(v) - xs); if (d < bd) { bd = d; best = i; } });
    setHover(best);
  };

  // direct labels at the last defined point, nudged apart
  const ends = p.series.filter((s) => s.legend !== null).map((s) => {
    let i = s.values.length - 1;
    while (i >= 0 && (s.values[i] == null || !Number.isFinite(s.values[i]!))) i--;
    return { s, i, y: i >= 0 ? geom.sy(s.values[i]!) : 0 };
  }).filter((e) => e.i >= 0).sort((a, b) => a.y - b.y);
  for (let k = 1; k < ends.length; k++) if (ends[k].y - ends[k - 1].y < 13) ends[k].y = ends[k - 1].y + 13;

  const hx = hover != null ? geom.sx(p.x[hover]) : 0;
  const box = ref.current?.getBoundingClientRect();
  const tipLeft = box ? (hx / W) * box.width : 0;

  return (
    <div className="chart" ref={ref}>
      {p.series.length >= 2 && (
        <div className="legend" aria-hidden="true">
          {p.series.filter((s) => s.legend !== null).map((s) => (
            <span key={s.name} style={{ color: s.color }}>
              {s.dashed ? <i className="dash" /> : <i className="swatch" style={{ background: s.color }} />}
              <span style={{ color: "var(--ink-2)" }}>{s.legend ?? s.name}</span>
            </span>
          ))}
          {p.bands?.map((b) => (
            <span key={b.name}><i className="swatch" style={{ background: b.color, height: 8 }} />{b.name}</span>
          ))}
        </div>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={p.title}>
        <g className="grid axis">
          {geom.ticks.map((t) => (
            <g key={t}>
              <line x1={M.l} x2={W - M.r} y1={geom.sy(t)} y2={geom.sy(t)} />
              <text x={M.l - 8} y={geom.sy(t) + 4} textAnchor="end">{p.yFormat(t)}</text>
            </g>
          ))}
          {geom.xt.map((t) => (
            <text key={t} x={geom.sx(t)} y={H - 6} textAnchor="middle">{p.xFormat(t)}</text>
          ))}
        </g>
        <clipPath id={clipId}><rect x={M.l} y={M.t} width={W - M.l - M.r} height={H - M.t - M.b} /></clipPath>
        <g clipPath={`url(#${clipId})`}>
        {p.bands?.map((b) => <path key={b.name} d={bandPath(b)} fill={b.color} stroke="none" />)}
        {p.refLines?.map((r) => (
          <g key={r.label}>
            <line x1={M.l} x2={W - M.r} y1={geom.sy(r.y)} y2={geom.sy(r.y)} stroke="var(--ink-2)" strokeDasharray="3 3" />
            <text className="lbl" x={M.l + 4} y={geom.sy(r.y) - 5}>{r.label}</text>
          </g>
        ))}
        {p.series.map((s) => (
          <path key={s.name} d={path(s.values)} fill="none" stroke={s.color} strokeWidth={2}
                strokeDasharray={s.dashed ? "5 4" : undefined} strokeLinejoin="round" strokeLinecap="round" />
        ))}
        </g>
        {ends.map((e) => (
          <text key={e.s.name} className="lbl" x={W - M.r + 8} y={e.y + 4}>{e.s.legend ?? e.s.name}</text>
        ))}
        {hover != null && (
          <g>
            <line x1={hx} x2={hx} y1={M.t} y2={H - M.b} stroke="var(--ink)" strokeWidth={1} />
            {p.series.map((s) => s.values[hover] != null && Number.isFinite(s.values[hover]!) && (
              <circle key={s.name} cx={hx} cy={geom.sy(s.values[hover]!)} r={4} fill={s.color}
                      stroke="var(--paper)" strokeWidth={2} />
            ))}
          </g>
        )}
        <rect x={M.l} y={M.t} width={W - M.l - M.r} height={H - M.t - M.b} fill="transparent"
              onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
      </svg>
      {hover != null && (
        <div className="tooltip" style={{ left: Math.min(tipLeft + 12, (box?.width ?? 400) - 190), top: 18 }}>
          <b>{p.xFormat(p.x[hover])}</b>
          {p.series.map((s) => (
            <div key={s.name}><i className="swatch" style={{ background: s.color }} />{s.name}: {
              s.values[hover] == null ? "–" : p.yFormat(s.values[hover]!)}</div>
          ))}
          {p.bands?.map((b) => b.lo[hover] != null && (
            <div key={b.name}>{b.name}: {p.yFormat(b.lo[hover]!)} to {p.yFormat(b.hi[hover]!)}</div>
          ))}
        </div>
      )}
      <button className="table-toggle" onClick={() => setTable(!table)} aria-expanded={table}>
        {table ? "Hide table" : "Show table"}
      </button>
      {table && (
        <div className="table-wrap" style={{ maxHeight: 260, overflow: "auto", marginTop: 6 }}>
          <table>
            <caption className="sub" style={{ textAlign: "left" }}>{p.title}</caption>
            <thead><tr><th>x</th>{p.series.map((s) => <th key={s.name} className="num">{s.name}</th>)}</tr></thead>
            <tbody>
              {p.x.map((xv, i) => (
                <tr key={i}><td>{p.xFormat(xv)}</td>{p.series.map((s) => (
                  <td key={s.name} className="num">{s.values[i] == null ? "–" : p.yFormat(s.values[i]!)}</td>))}</tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/* Single-series bars (counts per time bucket), with an optional overlaid count
   (e.g. errors) drawn in the accent on the same scale. */
export function BarChart(p: {
  x: number[]; values: number[]; overlay?: number[]; overlayName?: string; name: string;
  xFormat: (v: number) => string; yFormat: (v: number) => string; title: string; height?: number;
}) {
  const H = p.height ?? 180;
  const [hover, setHover] = useState<number | null>(null);
  const [table, setTable] = useState(false);
  const max = Math.max(1, ...p.values);
  const ticks = niceTicks(0, max * 1.05, 3);
  // niceTicks stops at the last step <= max; extend one step so every bar fits
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : max;
  while (ticks[ticks.length - 1] < max) ticks.push(+(ticks[ticks.length - 1] + step).toPrecision(12));
  const top = ticks[ticks.length - 1] || max;
  const n = p.values.length;
  const bw = (W - M.l - M.r) / Math.max(n, 1);
  const sy = (v: number) => M.t + (1 - v / top) * (H - M.t - M.b);
  const xt = niceTicks(0, n - 1, 5).map(Math.round);
  return (
    <div className="chart">
      {p.overlay && (
        <div className="legend" aria-hidden="true">
          <span><i className="swatch" style={{ background: "var(--ink-2)", height: 8 }} />{p.name}</span>
          <span><i className="swatch" style={{ background: "var(--accent)", height: 8 }} />{p.overlayName}</span>
        </div>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={p.title}>
        <g className="grid axis">
          {ticks.map((t) => (
            <g key={t}><line x1={M.l} x2={W - M.r} y1={sy(t)} y2={sy(t)} />
              <text x={M.l - 8} y={sy(t) + 4} textAnchor="end">{p.yFormat(t)}</text></g>
          ))}
          {xt.filter((i) => i >= 0 && i < n).map((i) => (
            <text key={i} x={M.l + (i + 0.5) * bw} y={H - 6} textAnchor="middle">{p.xFormat(p.x[i])}</text>
          ))}
        </g>
        {p.values.map((v, i) => {
          const x = M.l + i * bw + Math.min(1, bw * 0.1);
          const w = Math.max(1, bw - 2);
          const ov = p.overlay?.[i] ?? 0;
          return (
            <g key={i} opacity={hover == null || hover === i ? 1 : 0.55}>
              <rect x={x} y={sy(v)} width={w} height={Math.max(0, sy(0) - sy(v))} fill="var(--ink-2)" />
              {ov > 0 && <rect x={x} y={sy(ov)} width={w} height={Math.max(0, sy(0) - sy(ov))} fill="var(--accent)" />}
              <rect x={M.l + i * bw} y={M.t} width={bw} height={H - M.t - M.b} fill="transparent"
                    onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} />
            </g>
          );
        })}
      </svg>
      {hover != null && (
        <div className="tooltip" style={{ left: `min(calc(${((M.l + hover * bw) / W) * 100}% + 10px), calc(100% - 180px))`, top: 10 }}>
          <b>{p.xFormat(p.x[hover])}</b>
          <div>{p.name}: {p.yFormat(p.values[hover])}</div>
          {p.overlay && <div>{p.overlayName}: {p.yFormat(p.overlay[hover])}</div>}
        </div>
      )}
      <button className="table-toggle" onClick={() => setTable(!table)} aria-expanded={table}>
        {table ? "Hide table" : "Show table"}
      </button>
      {table && (
        <div className="table-wrap" style={{ maxHeight: 260, overflow: "auto", marginTop: 6 }}>
          <table><thead><tr><th>Bucket</th><th className="num">{p.name}</th>
            {p.overlay && <th className="num">{p.overlayName}</th>}</tr></thead>
            <tbody>{p.values.map((v, i) => (
              <tr key={i}><td>{p.xFormat(p.x[i])}</td><td className="num">{p.yFormat(v)}</td>
                {p.overlay && <td className="num">{p.yFormat(p.overlay[i])}</td>}</tr>))}</tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/* Confidence-interval dot plot for one metric delta, on a scale shared by its
   row group. Harm direction is shaded; zero and the margin are marked. */
export function DeltaBar(p: { lo: number; hi: number; est: number; domain: [number, number];
                               status: string; margin?: number; harmLeft: boolean }) {
  const w = 220, h = 22;
  const [a, b] = p.domain;
  const sx = (v: number) => 6 + ((v - a) / (b - a || 1)) * (w - 12);
  const color = p.status === "fail" ? "var(--accent)" : p.status === "improved" ? "var(--good)" : "var(--ink)";
  const m = p.margin ?? 0;
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true" style={{ display: "block" }}>
      {m > 0 && (
        <rect x={p.harmLeft ? sx(a) : sx(m)} y={2} height={h - 4}
              width={Math.max(0, p.harmLeft ? sx(-m) - sx(a) : sx(b) - sx(m))} fill="var(--band-2)" />
      )}
      <line x1={sx(0)} x2={sx(0)} y1={1} y2={h - 1} stroke="var(--ink-3)" />
      <line x1={sx(p.lo)} x2={sx(p.hi)} y1={h / 2} y2={h / 2} stroke={color} strokeWidth={2} strokeLinecap="round" />
      <circle cx={sx(p.est)} cy={h / 2} r={4.5} fill={color} stroke="var(--paper)" strokeWidth={2} />
    </svg>
  );
}
