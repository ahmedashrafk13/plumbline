import { api } from "../api";
import { LineChart } from "../components/charts";
import { Loading, useData } from "../lib";

const r = (d: { rate: number; ci95: number[] }) =>
  `${(d.rate * 100).toFixed(1)}%`;
const ci = (d: { ci95: number[] }) => `${(d.ci95[0] * 100).toFixed(1)}–${(d.ci95[1] * 100).toFixed(1)}%`;

export function Methods() {
  const { data, error } = useData(() => api.methods(), []);
  if (!data) return <Loading error={error} />;
  const g = data.gate_null, p = data.gate_power, c = data.ci_coverage, k = data.peeking, j = data.judge;
  const sizes: number[] = [...new Set<number>(p.cells.map((x: any) => x.n_examples))].sort((a, b) => a - b);
  const drops: number[] = [...new Set<number>(p.cells.map((x: any) => x.true_drop))].sort((a, b) => a - b);
  const colors = ["var(--ink-3)", "var(--series-1)", "var(--series-2)"];
  return (
    <div>
      <div className="kicker">Methods</div>
      <h1>Do the guarantees hold?</h1>
      <p className="dek">A Monte Carlo study runs every decision procedure the platform uses through
        the production code paths. Rates carry 95% intervals for simulation error.
        Seed {data.seed}, {data.quick ? "quick" : "full"} run, {data.generated}.</p>

      <h2>1. A no-op pull request should almost never be blocked</h2>
      <p className="section-note">{g.sims.toLocaleString()} simulated PRs that change nothing, gated on four
        metrics over {g.n_examples} examples. LLM outputs vary between runs, so naive gates fire constantly.</p>
      <table style={{ maxWidth: 760 }}>
        <thead><tr><th>Gate rule</th><th className="num">Blocks a no-op PR</th><th className="num">95% interval</th></tr></thead>
        <tbody>
          <tr><td><b>Plumbline</b>: significant after Holm and beyond margin</td><td className="num"><b>{r(g.plumbline_gate)}</b></td><td className="num sub">{ci(g.plumbline_gate)}</td></tr>
          <tr><td>Plumbline with all margins set to zero</td><td className="num">{r(g.plumbline_gate_no_margin)}</td><td className="num sub">{ci(g.plumbline_gate_no_margin)}</td></tr>
          <tr><td>Naive: block if any quality metric drops</td><td className="num" style={{ color: "var(--accent)" }}>{r(g.naive_any_drop)}</td><td className="num sub">{ci(g.naive_any_drop)}</td></tr>
          <tr><td>Naive: block if any metric drops by more than 2 pts</td><td className="num" style={{ color: "var(--accent)" }}>{r(g.naive_drop_over_2pts)}</td><td className="num sub">{ci(g.naive_drop_over_2pts)}</td></tr>
        </tbody>
      </table>

      <h2>2. How big a regression gets caught</h2>
      <p className="section-note">Chance the gate blocks a real drop in correctness (margin 2 pts). Small
        golden sets miss small regressions; <code>plumbline power</code> sizes the set for the drop you care about.</p>
      <div style={{ maxWidth: 640 }}>
        <LineChart title="Detection rate by true drop and eval-set size" x={drops} xFormat={(v) => `${(v * 100).toFixed(0)} pts`}
                   yFormat={(v) => `${(v * 100).toFixed(0)}%`} yMin={0} yMax={1}
                   series={sizes.map((n, i) => ({ name: `n = ${n}`, color: colors[i % 3],
                     values: drops.map((d) => p.cells.find((x: any) => x.n_examples === n && x.true_drop === d)?.detection_rate ?? null) }))} />
      </div>

      <h2>3. Confidence intervals that mean what they say</h2>
      <table style={{ maxWidth: 640 }}>
        <thead><tr><th>Examples</th><th className="num">BCa coverage</th><th className="num">Percentile coverage</th><th className="num">BCa width</th></tr></thead>
        <tbody>{c.cells.map((x: any) => (
          <tr key={x.n_examples}><td>{x.n_examples}</td><td className="num">{(x.bca.coverage * 100).toFixed(1)}%</td>
            <td className="num">{(x.percentile.coverage * 100).toFixed(1)}%</td>
            <td className="num">{(x.bca.mean_width * 100).toFixed(1)} pts</td></tr>))}</tbody>
      </table>
      <p className="sub">Nominal 95%. Both intervals under-cover at very small n with binary data; use at least ~100 examples.</p>

      <h2>4. Peeking at an A/B test</h2>
      <p className="section-note">A/A experiments checked {k.checks} times up to {k.max_n_per_arm.toLocaleString()} users per arm.</p>
      <table style={{ maxWidth: 760 }}>
        <thead><tr><th>Procedure</th><th className="num">False positive rate</th><th className="num">95% interval</th></tr></thead>
        <tbody>
          <tr><td>Fixed-horizon t-test, looked at once</td><td className="num">{r(k.false_positive.fixed_horizon_once)}</td><td className="num sub">{ci(k.false_positive.fixed_horizon_once)}</td></tr>
          <tr><td>Same test, stop at the first p &lt; 0.05</td><td className="num" style={{ color: "var(--accent)" }}>{r(k.false_positive.naive_peeking)}</td><td className="num sub">{ci(k.false_positive.naive_peeking)}</td></tr>
          <tr><td><b>Plumbline</b>: mSPRT always-valid p-value</td><td className="num"><b>{r(k.false_positive.msprt)}</b></td><td className="num sub">{ci(k.false_positive.msprt)}</td></tr>
        </tbody>
      </table>
      <p className="sub">With a true +{(k.mde * 100).toFixed(0)}-pt lift, mSPRT detected it in {(k.msprt_power_by_max_n.rate * 100).toFixed(0)}% of
        runs, at a median of {Math.round(k.msprt_median_stop_n).toLocaleString()} users per arm.</p>

      <h2>5. Trusting an LLM judge</h2>
      <p className="section-note">The judge passes {(j.judge_false_pass_rate * 100).toFixed(0)}% of wrong answers and fails {(j.judge_false_fail_rate * 100).toFixed(0)}% of
        right ones. {j.n_judge.toLocaleString()} judge labels, {j.n_human} human labels, true quality {(j.true_quality * 100).toFixed(0)}%.</p>
      <table style={{ maxWidth: 760 }}>
        <thead><tr><th>Estimator</th><th className="num">CI coverage</th><th className="num">CI width</th><th className="num">Bias</th></tr></thead>
        <tbody>{Object.entries(j.estimators).map(([name, e]: [string, any]) => (
          <tr key={name}><td>{name === "ppi++" ? <b>PPI++ (judge + humans)</b> : name}</td>
            <td className="num" style={{ color: e.coverage < 0.9 ? "var(--accent)" : undefined }}>{(e.coverage * 100).toFixed(1)}%</td>
            <td className="num">{(e.mean_ci_width * 100).toFixed(1)} pts</td>
            <td className="num">{(e.mean_bias * 100).toFixed(1)} pts</td></tr>))}</tbody>
      </table>
      <p className="sub">Judge-only numbers look precise and are wrong. Prediction-powered inference keeps
        the human labels' honesty with a narrower interval.</p>
    </div>
  );
}
