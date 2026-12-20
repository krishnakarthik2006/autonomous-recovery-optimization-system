import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const initialGraph = {
  nodes: [
    { id: "gateway", capacity: 100, demand: 95, recovery_priority: 0.9 },
    { id: "auth", capacity: 80, demand: 56, recovery_priority: 0.7 },
    { id: "database", capacity: 120, demand: 108, recovery_priority: 0.95 },
    { id: "workers", capacity: 90, demand: 58, recovery_priority: 0.55 },
  ],
  edges: [
    { source: "gateway", target: "auth", capacity: 80, cost: 1 },
    { source: "gateway", target: "workers", capacity: 70, cost: 2 },
    { source: "auth", target: "database", capacity: 60, cost: 1 },
    { source: "database", target: "workers", capacity: 50, cost: 3 },
  ],
};

function App() {
  const [budget, setBudget] = useState(120);
  const [graph, setGraph] = useState(initialGraph);
  const [result, setResult] = useState(null);
  const [runs, setRuns] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeView, setActiveView] = useState("overview");

  const loadRuns = async () => {
    try {
      const response = await fetch("/api/runs");
      if (response.ok) setRuns(await response.json());
    } catch {
      setRuns([]);
    }
  };

  useEffect(() => {
    loadRuns();
  }, []);

  const analyze = async () => {
    setLoading(true);
    setError("");
    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ graph, budget }),
      });
      if (!response.ok) {
        const detail = await response.json();
        throw new Error(detail.detail || "Analysis request failed");
      }
      setResult(await response.json());
      await loadRuns();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const utilization = useMemo(
    () => graph.nodes.map((node) => ({
      name: node.id,
      value: node.capacity ? node.demand / node.capacity : 1,
    })),
    [graph],
  );

  const updateNode = (index, field, value) => {
    setGraph((current) => ({
      ...current,
      nodes: current.nodes.map((node, nodeIndex) =>
        nodeIndex === index ? { ...node, [field]: field === "id" ? value : Number(value) } : node,
      ),
    }));
  };

  const openRun = async (runId) => {
    try {
      const response = await fetch(`/api/runs/${runId}`);
      if (!response.ok) throw new Error("Could not load saved analysis");
      const run = await response.json();
      setResult(run.result);
      setActiveView("overview");
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <main>
      <aside className="sidebar">
        <div className="brand"><span className="brand-mark">R</span><strong>RecoverAI</strong></div>
        <nav>
          <button className={activeView === "overview" ? "active" : ""} onClick={() => setActiveView("overview")}>Overview</button>
          <button className={activeView === "topology" ? "active" : ""} onClick={() => setActiveView("topology")}>Topology</button>
          <button className={activeView === "history" ? "active" : ""} onClick={() => setActiveView("history")}>History</button>
        </nav>
        <div className="status"><span /> Systems operational</div>
      </aside>

      <div className="workspace">
        <header>
          <div>
            <p className="eyebrow">System resilience</p>
            <h1>{activeView === "topology" ? "Network topology" : activeView === "history" ? "Analysis history" : "Recovery operations"}</h1>
          </div>
          <button className="primary" onClick={analyze} disabled={loading}>
            {loading ? "Analyzing..." : "Run recovery analysis"}
          </button>
        </header>

        {error && <p className="error">{error}</p>}

        {activeView === "overview" && (
          <>
            <section className="metrics">
              <article><span>Average risk</span><strong>{result ? `${Math.round(result.risk_score * 100)}%` : "—"}</strong></article>
              <article><span>Critical nodes</span><strong>{result ? result.critical_nodes.length : "—"}</strong></article>
              <article><span>Recovery budget</span><strong>{budget}</strong></article>
              <article><span>Network nodes</span><strong>{graph.nodes.length}</strong></article>
            </section>

            <section className="grid">
              <article className="panel">
                <div className="panel-heading"><div><p className="eyebrow">System state</p><h2>Capacity utilization</h2></div></div>
                <div className="bar-chart" aria-label="Capacity utilization chart">
                  {utilization.map((item) => (
                    <div className="bar-row" key={item.name}>
                      <span>{item.name}</span>
                      <div className="bar-track"><div className={item.value > 0.85 ? "bar-fill high" : "bar-fill"} style={{ width: `${Math.min(item.value * 100, 100)}%` }} /></div>
                      <strong>{Math.round(item.value * 100)}%</strong>
                    </div>
                  ))}
                </div>
              </article>

              <article className="panel">
                <div className="panel-heading"><div><p className="eyebrow">Topology</p><h2>Risk map</h2></div></div>
                {result ? (
                  <div className="risk-map" aria-label="Network risk map">
                    {result.network.nodes.map((node) => (
                      <div className={node.risk > 0.7 ? "risk-node high" : "risk-node"} key={node.id} style={{ "--node-size": `${48 + node.risk * 32}px` }}>
                        <strong>{node.id}</strong><span>{Math.round(node.risk * 100)}%</span>
                      </div>
                    ))}
                  </div>
                ) : <div className="empty">Run an analysis to map network risk.</div>}
              </article>
            </section>

            <section className="panel actions">
              <div className="panel-heading">
                <div><p className="eyebrow">Autonomous plan</p><h2>Recovery recommendations</h2></div>
                <label>Budget<input type="number" min="0" value={budget} onChange={(event) => setBudget(Number(event.target.value))} /></label>
              </div>
              {result ? (
                <table><thead><tr><th>Node</th><th>Risk</th><th>Action</th><th>Cost</th></tr></thead><tbody>
                  {result.recovery_plan.map((item) => (
                    <tr key={item.node}>
                      <td>{item.node}</td>
                      <td><span className={item.risk > 0.7 ? "risk high" : "risk"}>{Math.round(item.risk * 100)}%</span></td>
                      <td>{item.risk > 0.7 ? "Restore capacity and reroute traffic" : "Monitor and reinforce"}</td>
                      <td>{item.estimated_cost}</td>
                    </tr>
                  ))}
                </tbody></table>
              ) : <div className="empty">No recovery plan generated yet.</div>}
            </section>
          </>
        )}

        {activeView === "topology" && (
          <section className="panel topology-editor">
            <div className="panel-heading"><div><p className="eyebrow">Input model</p><h2>System nodes</h2></div></div>
            <div className="node-editor">
              {graph.nodes.map((node, index) => (
                <article className="node-card" key={`${node.id}-${index}`}>
                  <label>Name<input value={node.id} onChange={(event) => updateNode(index, "id", event.target.value)} /></label>
                  <label>Capacity<input type="number" min="0" value={node.capacity} onChange={(event) => updateNode(index, "capacity", event.target.value)} /></label>
                  <label>Demand<input type="number" min="0" value={node.demand} onChange={(event) => updateNode(index, "demand", event.target.value)} /></label>
                  <label>Priority<input type="number" min="0" max="1" step="0.05" value={node.recovery_priority} onChange={(event) => updateNode(index, "recovery_priority", event.target.value)} /></label>
                </article>
              ))}
            </div>
          </section>
        )}

        {activeView === "history" && (
          <section className="panel">
            <div className="panel-heading"><div><p className="eyebrow">Saved runs</p><h2>Recent analysis</h2></div></div>
            {runs.length ? (
              <table><thead><tr><th>Run</th><th>Name</th><th>Risk score</th><th>Status</th></tr></thead><tbody>
                {runs.map((run) => (
                  <tr key={run.id} className="click-row" onClick={() => openRun(run.id)}>
                    <td>#{run.id}</td><td>{run.name}</td><td>{Math.round(run.score * 100)}%</td><td>{run.status}</td>
                  </tr>
                ))}
              </tbody></table>
            ) : <div className="empty">Completed analyses will appear here.</div>}
          </section>
        )}
      </div>
    </main>
  );
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode><App /></React.StrictMode>,
);
