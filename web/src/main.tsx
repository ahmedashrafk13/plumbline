import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { STATIC } from "./api";
import { useRoute } from "./lib";
import { Compare, DatasetDetail, Datasets, Evals, ExperimentDetail, Experiments, GateDetail, Gates, RunDetail } from "./pages/evaluate";
import { Methods } from "./pages/methods";
import { Overview, TraceDetail, Traces } from "./pages/observe";
import "./styles.css";

const NAV: [string, string][] = [
  ["overview", "Overview"], ["traces", "Traces"], ["evals", "Evals"], ["gates", "Gates"],
  ["experiments", "Experiments"], ["datasets", "Datasets"], ["methods", "Methods"],
];

function App() {
  const { parts, query } = useRoute();
  const [section = "overview", id] = parts;
  const active = section === "compare" ? "evals" : section;
  let page;
  switch (section) {
    case "traces": page = id ? <TraceDetail id={id} /> : <Traces query={query} key={query.toString()} />; break;
    case "evals": page = id ? <RunDetail id={id} /> : <Evals />; break;
    case "compare": page = <Compare query={query} />; break;
    case "gates": page = id ? <GateDetail id={id} /> : <Gates />; break;
    case "experiments": page = id ? <ExperimentDetail k={id} /> : <Experiments />; break;
    case "datasets": page = id ? <DatasetDetail name={id} /> : <Datasets />; break;
    case "methods": page = <Methods />; break;
    default: page = <Overview />;
  }
  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header className="masthead">
        <div className="masthead-inner">
          <a className="wordmark" href="#/overview">Plumbline<span>eval &amp; observability for LLM systems</span></a>
          <nav className="primary" aria-label="Primary">
            {NAV.map(([k, l]) => (
              <a key={k} href={`#/${k}`} aria-current={active === k ? "page" : undefined}>{l}</a>
            ))}
          </nav>
          {STATIC && <span className="static-note">Read-only demo · simulated data</span>}
        </div>
      </header>
      <main id="main">{page}</main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
