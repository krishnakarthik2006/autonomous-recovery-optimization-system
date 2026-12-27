import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const initialGraph = {
  nodes: [
    { id: "gateway",  capacity: 100, demand: 95,  recovery_priority: 0.9  },
    { id: "auth",     capacity: 80,  demand: 56,  recovery_priority: 0.7  },
    { id: "database", capacity: 120, demand: 108, recovery_priority: 0.95 },
    { id: "workers",  capacity: 90,  demand: 58,  recovery_priority: 0.55 },
  ],
  edges: [
    { source: "gateway",  target: "auth",     capacity: 80, cost: 1 },
    { source: "gateway",  target: "workers",  capacity: 70, cost: 2 },
    { source: "auth",     target: "database", capacity: 60, cost: 1 },
    { source: "database", target: "workers",  capacity: 50, cost: 3 },
  ],
};

// ─── small helpers ───────────────────────────────────────────────────────────
const pct = (v) => `${Math.round((v ?? 0) * 100)}%`;
const fmt = (v, d = 2) => (v == null ? "—" : Number(v).toFixed(d));

function Badge({ value, threshold = 0.7 }) {
  const high = value > threshold;
  return (
    <span className={high ? "risk high" : "risk"}>{pct(value)}</span>
  );
}

function Empty({ msg = "Run an analysis to see results." }) {
  return <div className="empty">{msg}</div>;
}

// ─── App ─────────────────────────────────────────────────────────────────────
function App() {
  const [budget, setBudget] = useState(120);
  const [graph, setGraph] = useState(initialGraph);
  const [result, setResult] = useState(null);
  const [runs, setRuns] = useState([]);
  const [loading, setLoading] = useState(false);
  const [moduleLoading, setModuleLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeView, setActiveView] = useState("overview");

  // module results
  const [predResult, setPredResult] = useState(null);
  const [infraResult, setInfraResult] = useState(null);
  const [moResult, setMoResult] = useState(null);
  const [simResult, setSimResult] = useState(null);
  const [scenResult, setScenResult] = useState(null);
  const [evalResult, setEvalResult] = useState(null);

  // simulation controls
  const [simDisruption, setSimDisruption] = useState("random_disruption");
  const [simStrategy, setSimStrategy] = useState("optimized");
  const [simTrials, setSimTrials] = useState(500);

  // ── loaders ──────────────────────────────────────────────────────────────
  const loadRuns = async () => {
    try {
      const r = await fetch("/api/runs");
      if (r.ok) setRuns(await r.json());
    } catch { setRuns([]); }
  };

  useEffect(() => { loadRuns(); }, []);

  const post = async (url, body) => {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) {
      const d = await r.json().catch(() => ({}));
      throw new Error(d.detail || `${url} failed (${r.status})`);
    }
    return r.json();
  };

  const withLoading = async (setter, fn) => {
    setModuleLoading(true);
    setError("");
    try { setter(await fn()); }
    catch (e) { setError(e.message); }
    finally { setModuleLoading(false); }
  };

  const payload = { graph, budget };

  const analyze = async () => {
    setLoading(true);
    setError("");
    try {
      const data = await post("/api/analyze", payload);
      setResult(data);
      await loadRuns();
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  };

  const runPrediction = () =>
    withLoading(setPredResult, () => post("/api/prediction/predict", payload));

  const runInfra = () =>
    withLoading(setInfraResult, () => post("/api/infrastructure/analyze", payload));

  const runMultiObj = () =>
    withLoading(setMoResult, () => post("/api/optimization/multi-objective", payload));

  const runMonteCarlo = () =>
    withLoading(setSimResult, () =>
      post("/api/simulation/montecarlo", {
        ...payload,
        n_trials: simTrials,
        disruption_type: simDisruption,
        recovery_strategy: simStrategy,
      })
    );

  const runScenarios = () =>
    withLoading(setScenResult, () =>
      post("/api/simulation/scenarios", { ...payload, n_trials: 100 })
    );

  const runEval = () =>
    withLoading(setEvalResult, () => post("/api/evaluation/compare", payload));

  const openRun = async (runId) => {
    try {
      const r = await fetch(`/api/runs/${runId}`);
      if (!r.ok) throw new Error("Could not load saved analysis");
      const run = await r.json();
      setResult(run.result);
      setActiveView("overview");
    } catch (e) { setError(e.message); }
  };

  // ── graph editing ────────────────────────────────────────────────────────
  const updateNode = (index, field, value) =>
    setGraph((g) => ({
      ...g,
      nodes: g.nodes.map((n, i) =>
        i === index ? { ...n, [field]: field === "id" ? value : Number(value) } : n
      ),
    }));

  const addNode = () =>
    setGraph((g) => ({
      ...g,
      nodes: [...g.nodes, { id: `node${g.nodes.length + 1}`, capacity: 100, demand: 50, recovery_priority: 0.5 }],
    }));

  const removeNode = (index) =>
    setGraph((g) => {
      const removed = g.nodes[index].id;
      return {
        nodes: g.nodes.filter((_, i) => i !== index),
        edges: g.edges.filter((e) => e.source !== removed && e.target !== removed),
      };
    });

  const updateEdge = (index, field, value) =>
    setGraph((g) => ({
      ...g,
      edges: g.edges.map((e, i) =>
        i === index ? { ...e, [field]: field === "source" || field === "target" ? value : Number(value) } : e
      ),
    }));

  const addEdge = () => {
    const ids = graph.nodes.map((n) => n.id);
    if (ids.length < 2) return;
    setGraph((g) => ({
      ...g,
      edges: [...g.edges, { source: ids[0], target: ids[1], capacity: 50, cost: 1 }],
    }));
  };

  const removeEdge = (index) =>
    setGraph((g) => ({ ...g, edges: g.edges.filter((_, i) => i !== index) }));

  // ── dataset loaders ───────────────────────────────────────────────────────
  const loadDataset = async (endpoint) => {
    setModuleLoading(true);
    setError("");
    try {
      const r = await fetch(endpoint);
      if (!r.ok) throw new Error(`Dataset load failed (${r.status})`);
      const data = await r.json();
      const { nodes, edges } = data.graph;
      setGraph({
        nodes: nodes.map((n) => ({
          id: n.id,
          capacity: n.capacity,
          demand: n.demand,
          recovery_priority: n.recovery_priority,
        })),
        edges: edges.map((e) => ({
          source: e.source,
          target: e.target,
          capacity: e.capacity,
          cost: e.cost,
        })),
      });
      setResult(null);
      setActiveView("topology");
    } catch (e) { setError(e.message); }
    finally { setModuleLoading(false); }
  };

  // ── derived ──────────────────────────────────────────────────────────────
  const utilization = useMemo(
    () => graph.nodes.map((n) => ({ name: n.id, value: n.capacity ? n.demand / n.capacity : 1 })),
    [graph]
  );

  const nodeIds = graph.nodes.map((n) => n.id);

  // ── sidebar nav items ─────────────────────────────────────────────────────
  const navItems = [
    { id: "overview",        label: "Overview" },
    { id: "topology",        label: "Topology" },
    { id: "prediction",      label: "Failure Prediction" },
    { id: "infrastructure",  label: "Infrastructure" },
    { id: "multiobj",        label: "Multi-Objective" },
    { id: "simulation",      label: "Simulation" },
    { id: "evaluation",      label: "Evaluation" },
    { id: "history",         label: "History" },
  ];

  const viewTitles = {
    overview:       "Recovery operations",
    topology:       "Network topology",
    prediction:     "Network failure prediction",
    infrastructure: "Critical infrastructure analysis",
    multiobj:       "Multi-objective optimization",
    simulation:     "What-if simulation",
    evaluation:     "Performance evaluation",
    history:        "Analysis history",
  };

  // ═════════════════════════════════════════════════════════════════════════
  return (
    <main>
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">R</span>
          <strong>RecoverAI</strong>
        </div>
        <nav>
          {navItems.map((item) => (
            <button
              key={item.id}
              className={activeView === item.id ? "active" : ""}
              onClick={() => setActiveView(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>
        <div className="status"><span /> Systems operational</div>
      </aside>

      <div className="workspace">
        <header>
          <div>
            <p className="eyebrow">System resilience</p>
            <h1>{viewTitles[activeView]}</h1>
          </div>
          <button className="primary" onClick={analyze} disabled={loading}>
            {loading ? "Analyzing…" : "Run recovery analysis"}
          </button>
        </header>

        {error && <p className="error">{error}</p>}

        {/* ── OVERVIEW ─────────────────────────────────────────────────── */}
        {activeView === "overview" && (
          <>
            <section className="metrics">
              <article><span>Average risk</span><strong>{result ? pct(result.risk_score) : "—"}</strong></article>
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
                      <div className="bar-track">
                        <div className={item.value > 0.85 ? "bar-fill high" : "bar-fill"} style={{ width: `${Math.min(item.value * 100, 100)}%` }} />
                      </div>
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
                      <div
                        key={node.id}
                        className={node.risk > 0.7 ? "risk-node high" : "risk-node"}
                        style={{ "--node-size": `${48 + node.risk * 32}px` }}
                      >
                        <strong>{node.id}</strong><span>{pct(node.risk)}</span>
                      </div>
                    ))}
                  </div>
                ) : <Empty msg="Run an analysis to map network risk." />}
              </article>
            </section>

            <section className="panel actions">
              <div className="panel-heading">
                <div><p className="eyebrow">Autonomous plan</p><h2>Recovery recommendations</h2></div>
                <label>Budget<input type="number" min="0" value={budget} onChange={(e) => setBudget(Number(e.target.value))} /></label>
              </div>
              {result ? (
                <table><thead><tr><th>Node</th><th>Risk</th><th>Action</th><th>Cost</th></tr></thead><tbody>
                  {result.recovery_plan.map((item) => (
                    <tr key={item.node}>
                      <td>{item.node}</td>
                      <td><Badge value={item.risk} /></td>
                      <td>{item.risk > 0.7 ? "Restore capacity and reroute traffic" : "Monitor and reinforce"}</td>
                      <td>{item.cost ?? item.estimated_cost ?? "—"}</td>
                    </tr>
                  ))}
                </tbody></table>
              ) : <Empty msg="No recovery plan generated yet." />}
            </section>
          </>
        )}

        {/* ── TOPOLOGY (nodes + edges editing) ─────────────────────────── */}
        {activeView === "topology" && (
          <>
            <section className="panel topology-editor">
              <div className="panel-heading">
                <div><p className="eyebrow">Input model</p><h2>System nodes</h2></div>
                <div className="dataset-btns">
                  <button className="add-btn" onClick={() => loadDataset("/api/datasets/rts-gmlc")} disabled={moduleLoading}>
                    Load RTS-GMLC (73 buses)
                  </button>
                  <button className="add-btn" onClick={() => loadDataset("/api/datasets/grid2op-case14")} disabled={moduleLoading}>
                    Load Grid2Op case-14
                  </button>
                  <button className="add-btn" onClick={addNode}>+ Add node</button>
                </div>
              </div>
              <div className="node-editor">
                {graph.nodes.map((node, index) => (
                  <article className="node-card" key={`${node.id}-${index}`}>
                    <label>Name<input value={node.id} onChange={(e) => updateNode(index, "id", e.target.value)} /></label>
                    <label>Capacity<input type="number" min="0" value={node.capacity} onChange={(e) => updateNode(index, "capacity", e.target.value)} /></label>
                    <label>Demand<input type="number" min="0" value={node.demand} onChange={(e) => updateNode(index, "demand", e.target.value)} /></label>
                    <label>Priority<input type="number" min="0" max="1" step="0.05" value={node.recovery_priority} onChange={(e) => updateNode(index, "recovery_priority", e.target.value)} /></label>
                    <button className="remove-btn" onClick={() => removeNode(index)} title="Remove node">×</button>
                  </article>
                ))}
              </div>
            </section>

            <section className="panel topology-editor" style={{ marginTop: 12 }}>
              <div className="panel-heading">
                <div><p className="eyebrow">Connections</p><h2>Edges</h2></div>
                <button className="add-btn" onClick={addEdge} disabled={graph.nodes.length < 2}>+ Add edge</button>
              </div>
              <div className="edge-editor">
                {graph.edges.map((edge, index) => (
                  <article className="edge-card" key={index}>
                    <label>Source
                      <select value={edge.source} onChange={(e) => updateEdge(index, "source", e.target.value)}>
                        {nodeIds.map((id) => <option key={id} value={id}>{id}</option>)}
                      </select>
                    </label>
                    <label>Target
                      <select value={edge.target} onChange={(e) => updateEdge(index, "target", e.target.value)}>
                        {nodeIds.map((id) => <option key={id} value={id}>{id}</option>)}
                      </select>
                    </label>
                    <label>Capacity<input type="number" min="0" value={edge.capacity} onChange={(e) => updateEdge(index, "capacity", e.target.value)} /></label>
                    <label>Cost<input type="number" min="0" step="0.5" value={edge.cost} onChange={(e) => updateEdge(index, "cost", e.target.value)} /></label>
                    <button className="remove-btn" onClick={() => removeEdge(index)} title="Remove edge">×</button>
                  </article>
                ))}
                {graph.edges.length === 0 && <Empty msg="No edges defined. Add one above." />}
              </div>
            </section>
          </>
        )}

        {/* ── FAILURE PREDICTION ───────────────────────────────────────── */}
        {activeView === "prediction" && (
          <>
            <section className="panel module-header">
              <div>
                <p className="eyebrow">Module 1</p>
                <p className="module-desc">
                  Random Forest + Gradient Boosting ensemble trained on 790 real failure
                  observations from 158 RTS-GMLC generators using actual forced-outage rates
                  (FOR), MTTR, and utilization. SMOTE oversampling corrects class imbalance.
                  Threshold tuned by maximising F1 on a held-out validation fold.
                </p>
              </div>
              <button className="primary" onClick={runPrediction} disabled={moduleLoading}>
                {moduleLoading ? "Running…" : "Run prediction"}
              </button>
            </section>

            {predResult && (
              <>
                <section className="metrics">
                  <article><span>Overall failure probability</span><strong>{pct(predResult.overall_failure_probability)}</strong></article>
                  <article><span>Predicted failures</span><strong>{predResult.high_risk_nodes.length}</strong></article>
                  <article><span>Nodes evaluated</span><strong>{predResult.predictions.length}</strong></article>
                  <article><span>High-risk nodes</span><strong>{predResult.high_risk_nodes.join(", ") || "none"}</strong></article>
                </section>

                <section className="panel">
                  <div className="panel-heading"><div><p className="eyebrow">Predictions</p><h2>Per-node failure probability</h2></div></div>
                  <table><thead><tr><th>Node</th><th>Failure probability</th><th>Predicted failure</th></tr></thead><tbody>
                    {predResult.predictions.map((p) => (
                      <tr key={p.node_id}>
                        <td>{p.node_id}</td>
                        <td><Badge value={p.failure_probability} /></td>
                        <td><span className={p.predicted_failure ? "risk high" : "risk"}>{p.predicted_failure ? "Yes" : "No"}</span></td>
                      </tr>
                    ))}
                  </tbody></table>
                </section>
              </>
            )}

            <ModelMetrics />
          </>
        )}

        {/* ── INFRASTRUCTURE ───────────────────────────────────────────── */}
        {activeView === "infrastructure" && (
          <>
            <section className="panel module-header">
              <div>
                <p className="eyebrow">Module 2</p>
                <p className="module-desc">
                  Graph-level analysis: betweenness, closeness, and eigenvector centrality per node;
                  articulation points, bridge edges, and minimum-cut bottlenecks; cascading failure
                  propagation; connectivity and redundancy resilience metrics.
                </p>
              </div>
              <button className="primary" onClick={runInfra} disabled={moduleLoading}>
                {moduleLoading ? "Running…" : "Analyze infrastructure"}
              </button>
            </section>

            {infraResult && (
              <>
                <section className="metrics">
                  {infraResult.resilience && <>
                    <article><span>Weakly connected</span><strong>{infraResult.resilience.is_weakly_connected ? "Yes" : "No"}</strong></article>
                    <article><span>Graph density</span><strong>{fmt(infraResult.resilience.density, 3)}</strong></article>
                    <article><span>Avg redundancy</span><strong>{fmt(infraResult.resilience.avg_redundancy)}</strong></article>
                    <article><span>Avg shortest path</span><strong>{infraResult.resilience.avg_shortest_path ?? "—"}</strong></article>
                  </>}
                </section>

                <section className="grid">
                  <article className="panel">
                    <div className="panel-heading"><div><p className="eyebrow">Centrality</p><h2>Node metrics</h2></div></div>
                    <table><thead><tr><th>Node</th><th>Betweenness</th><th>Closeness</th><th>Eigenvector</th><th>Degree</th></tr></thead><tbody>
                      {Object.entries(infraResult.centrality_metrics).map(([node, m]) => (
                        <tr key={node}>
                          <td>{node}</td>
                          <td>{fmt(m.betweenness, 3)}</td>
                          <td>{fmt(m.closeness, 3)}</td>
                          <td>{fmt(m.eigenvector, 3)}</td>
                          <td>{m.degree}</td>
                        </tr>
                      ))}
                    </tbody></table>
                  </article>

                  <article className="panel">
                    <div className="panel-heading"><div><p className="eyebrow">Structural</p><h2>Bottlenecks</h2></div></div>
                    <dl className="kv-list">
                      <dt>Articulation points</dt>
                      <dd>{infraResult.bottlenecks.articulation_points.join(", ") || "none"}</dd>
                      <dt>High-betweenness nodes</dt>
                      <dd>{infraResult.bottlenecks.high_betweenness_nodes.join(", ") || "none"}</dd>
                      <dt>Bridge edges</dt>
                      <dd>{infraResult.bottlenecks.bridge_edges.map((e) => e.join("→")).join(", ") || "none"}</dd>
                      <dt>Min-cut edges</dt>
                      <dd>{infraResult.bottlenecks.min_cut_edges.map((e) => e.join("→")).join(", ") || "none"}</dd>
                      <dt>Min-cut value (MW)</dt>
                      <dd>{infraResult.bottlenecks.min_cut_value_mw ?? "—"}</dd>
                      {infraResult.bottlenecks.note && (
                        <><dt>Note</dt><dd style={{fontSize:11,color:"#66827d"}}>{infraResult.bottlenecks.note}</dd></>
                      )}
                    </dl>
                  </article>
                </section>

                {infraResult.cascade_from_top_risk_node && (
                  <section className="panel">
                    <div className="panel-heading"><div><p className="eyebrow">Cascade simulation</p><h2>Starting from: {infraResult.cascade_from_top_risk_node.initial_node}</h2></div></div>
                    {infraResult.cascade_from_top_risk_node.model_note && (
                      <p style={{fontSize:12,color:"#66827d",margin:"4px 0 10px"}}>{infraResult.cascade_from_top_risk_node.model_note}</p>
                    )}
                    <div className="metrics" style={{ marginBottom: 12 }}>
                      <article><span>Total failed</span><strong>{infraResult.cascade_from_top_risk_node.total_failed}</strong></article>
                      <article><span>Failure fraction</span><strong>{pct(infraResult.cascade_from_top_risk_node.failure_fraction)}</strong></article>
                      <article><span>Survived</span><strong>{(infraResult.cascade_from_top_risk_node.survived_nodes || []).join(", ") || "none"}</strong></article>
                      <article><span>Rounds</span><strong>{infraResult.cascade_from_top_risk_node.rounds.length}</strong></article>
                    </div>
                    <table><thead><tr><th>Round</th><th>Newly failed</th></tr></thead><tbody>
                      {infraResult.cascade_from_top_risk_node.rounds.map((r) => (
                        <tr key={r.round}><td>{r.round}</td><td>{r.newly_failed.join(", ")}</td></tr>
                      ))}
                    </tbody></table>
                  </section>
                )}
              </>
            )}
            {!infraResult && <Empty msg="Click 'Analyze infrastructure' to see results." />}
          </>
        )}

        {/* ── MULTI-OBJECTIVE ──────────────────────────────────────────── */}
        {activeView === "multiobj" && (
          <>
            <section className="panel module-header">
              <div>
                <p className="eyebrow">Module 3</p>
                <p className="module-desc">
                  Multi-objective ILP minimising cost, recovery time, and maximising risk reduction
                  simultaneously. Returns four named plans (balanced, cost-optimal, time-optimal,
                  risk-optimal) and a Pareto sweep across weight combinations.
                </p>
              </div>
              <button className="primary" onClick={runMultiObj} disabled={moduleLoading}>
                {moduleLoading ? "Running…" : "Optimize"}
              </button>
            </section>

            {moResult && (
              <>
                <section className="grid">
                  {["balanced", "cost_optimal", "time_optimal", "risk_optimal"].map((planKey) => {
                    const plan = moResult[planKey];
                    const labels = { balanced: "Balanced", cost_optimal: "Cost-optimal", time_optimal: "Time-optimal", risk_optimal: "Risk-optimal" };
                    return (
                      <article className="panel" key={planKey}>
                        <div className="panel-heading"><div><p className="eyebrow">Plan</p><h2>{labels[planKey]}</h2></div></div>
                        {plan.infeasibility_note && (
                          <p style={{fontSize:12,color:"#c03b29",margin:"8px 0 0"}}>{plan.infeasibility_note}</p>
                        )}
                        <dl className="kv-list">
                          <dt>Status</dt><dd><span className={plan.solver_status === "Optimal" ? "risk" : "risk high"}>{plan.solver_status ?? "—"}</span></dd>
                          <dt>Nodes recovered</dt><dd>{plan.nodes_recovered}</dd>
                          <dt>Total cost</dt><dd>{fmt(plan.total_cost)}</dd>
                          <dt>Total time</dt><dd>{fmt(plan.total_time)}</dd>
                          <dt>Risk reduction</dt><dd>{fmt(plan.risk_reduction, 1)}</dd>
                          <dt>Relative reduction</dt><dd>{fmt(plan.relative_risk_reduction_pct, 1)}%</dd>
                          <dt>Budget used</dt><dd>{plan.budget_utilization != null ? pct(plan.budget_utilization) : "—"}</dd>
                          <dt>Selected</dt><dd>{(plan.selected || []).map((s) => s.node).join(", ") || "none"}</dd>
                        </dl>
                      </article>
                    );
                  })}
                </section>

                <section className="panel">
                  <div className="panel-heading"><div><p className="eyebrow">Trade-off sweep</p><h2>Pareto front</h2></div></div>
                  <table><thead><tr><th>w_cost</th><th>w_time</th><th>w_risk</th><th>Total cost</th><th>Total time</th><th>Risk reduction</th><th>Nodes</th></tr></thead><tbody>
                    {moResult.pareto_front.map((p, i) => (
                      <tr key={i}>
                        <td>{p.weights.cost}</td>
                        <td>{p.weights.time}</td>
                        <td>{p.weights.risk}</td>
                        <td>{fmt(p.total_cost)}</td>
                        <td>{fmt(p.total_time)}</td>
                        <td>{fmt(p.risk_reduction, 1)}</td>
                        <td>{p.nodes_recovered}</td>
                      </tr>
                    ))}
                  </tbody></table>
                </section>
              </>
            )}
            {!moResult && <Empty msg="Click 'Optimize' to run multi-objective planning." />}
          </>
        )}

        {/* ── SIMULATION ───────────────────────────────────────────────── */}
        {activeView === "simulation" && (
          <>
            <section className="panel module-header sim-controls">
              <div>
                <p className="eyebrow">Module 4</p>
                <p className="module-desc">
                  Monte Carlo simulation of disruption and recovery scenarios. Each trial randomly
                  applies a disruption then executes the selected recovery strategy within budget.
                  Statistics are aggregated over all trials.
                </p>
                <div className="sim-fields">
                  <label>Disruption type
                    <select value={simDisruption} onChange={(e) => setSimDisruption(e.target.value)}>
                      <option value="random_disruption">Random disruption</option>
                      <option value="targeted_attack">Targeted attack</option>
                      <option value="cascading">Cascading failure</option>
                    </select>
                  </label>
                  <label>Recovery strategy
                    <select value={simStrategy} onChange={(e) => setSimStrategy(e.target.value)}>
                      <option value="optimized">Optimized (ILP)</option>
                      <option value="highest_risk_first">Highest risk first</option>
                      <option value="lowest_cost_first">Lowest cost first</option>
                      <option value="random">Random</option>
                    </select>
                  </label>
                  <label>Trials
                    <input type="number" min="50" max="2000" step="50" value={simTrials}
                      onChange={(e) => setSimTrials(Number(e.target.value))} />
                  </label>
                </div>
              </div>
              <div className="sim-buttons">
                <button className="primary" onClick={runMonteCarlo} disabled={moduleLoading}>
                  {moduleLoading ? "Running…" : "Run simulation"}
                </button>
                <button className="secondary-btn" onClick={runScenarios} disabled={moduleLoading}>
                  Compare all scenarios
                </button>
              </div>
            </section>

            {simResult && (
              <>
                <section className="metrics">
                  <article><span>Mean unavailability</span><strong>{pct(simResult.unavailability.mean)}</strong></article>
                  <article><span>P95 unavailability</span><strong>{pct(simResult.unavailability.p95)}</strong></article>
                  <article><span>Avg nodes failed</span><strong>{fmt(simResult.nodes_failed.mean, 1)}</strong></article>
                  <article><span>Recovery rate</span><strong>{pct(simResult.nodes_recovered.recovery_rate)}</strong></article>
                </section>

                <section className="grid">
                  <article className="panel">
                    <div className="panel-heading"><div><p className="eyebrow">Distribution</p><h2>Unavailability percentiles</h2></div></div>
                    <dl className="kv-list">
                      <dt>Mean</dt><dd>{pct(simResult.unavailability.mean)}</dd>
                      <dt>95% CI</dt><dd style={{fontSize:12,color:"#66827d"}}>{pct(simResult.unavailability.ci_lower_95)} – {pct(simResult.unavailability.ci_upper_95)}</dd>
                      <dt>Std dev</dt><dd>{pct(simResult.unavailability.std)}</dd>
                      <dt>P5</dt><dd>{pct(simResult.unavailability.p5)}</dd>
                      <dt>P50 (median)</dt><dd>{pct(simResult.unavailability.p50)}</dd>
                      <dt>P95</dt><dd>{pct(simResult.unavailability.p95)}</dd>
                      <dt>Worst case</dt><dd>{pct(simResult.unavailability.max)}</dd>
                    </dl>
                  </article>

                  <article className="panel">
                    <div className="panel-heading"><div><p className="eyebrow">Demand</p><h2>At-risk demand</h2></div></div>
                    <dl className="kv-list">
                      <dt>Mean demand at risk</dt><dd>{fmt(simResult.demand_at_risk.mean)}</dd>
                      <dt>Median demand at risk</dt><dd>{fmt(simResult.demand_at_risk.p50)}</dd>
                      <dt>P95 demand at risk</dt><dd>{fmt(simResult.demand_at_risk.p95)}</dd>
                      <dt>Avg nodes recovered</dt><dd>{fmt(simResult.nodes_recovered.mean, 1)}</dd>
                      <dt>Recovery rate</dt><dd>{pct(simResult.nodes_recovered.recovery_rate)}</dd>
                    </dl>
                  </article>
                </section>

                <section className="panel">
                  <div className="panel-heading"><div><p className="eyebrow">First 50 trials</p><h2>Unavailability sparkline</h2></div></div>
                  <div className="sparkline">
                    {simResult.trial_sparkline.map((t) => (
                      <div
                        key={t.trial}
                        className={t.unavailability > 0.5 ? "spark-bar high" : "spark-bar"}
                        style={{ height: `${Math.max(4, t.unavailability * 100)}%` }}
                        title={`Trial ${t.trial}: ${pct(t.unavailability)} unavailability`}
                      />
                    ))}
                  </div>
                </section>
              </>
            )}

            {scenResult && (
              <section className="panel" style={{ marginTop: 12 }}>
                <div className="panel-heading"><div><p className="eyebrow">Scenario matrix</p><h2>All disruption × strategy combinations</h2></div></div>
                <table><thead><tr>
                  <th>Disruption</th><th>Recovery strategy</th>
                  <th>Mean unavailability</th><th>P95 unavailability</th>
                  <th>Recovery rate</th><th>Avg failed</th>
                </tr></thead><tbody>
                  {scenResult.scenarios.map((s, i) => (
                    <tr key={i} className={s.recovery_strategy === "optimized" ? "highlight-row" : ""}>
                      <td>{s.disruption_type.replace(/_/g, " ")}</td>
                      <td>{s.recovery_strategy.replace(/_/g, " ")}</td>
                      <td><Badge value={s.mean_unavailability} /></td>
                      <td><Badge value={s.p95_unavailability} /></td>
                      <td>{pct(s.mean_recovery_rate)}</td>
                      <td>{fmt(s.mean_nodes_failed, 1)}</td>
                    </tr>
                  ))}
                </tbody></table>
              </section>
            )}

            {!simResult && !scenResult && <Empty msg="Configure and run a simulation above." />}
          </>
        )}

        {/* ── EVALUATION ───────────────────────────────────────────────── */}
        {activeView === "evaluation" && (
          <>
            <section className="panel module-header">
              <div>
                <p className="eyebrow">Module 5</p>
                <p className="module-desc">
                  Compares four recovery strategies — random, highest-risk-first,
                  lowest-cost-first, and ILP-optimized — across 200 paired trials on identical
                  disruption scenarios. Reports 95% bootstrap CIs, paired t-tests, win/loss
                  counts, and a statistical verdict on whether optimization genuinely outperforms
                  the baselines.
                </p>
              </div>
              <button className="primary" onClick={runEval} disabled={moduleLoading}>
                {moduleLoading ? "Running…" : "Compare strategies"}
              </button>
            </section>

            {evalResult && (
              <>
                {/* Summary metrics from paired_tests */}
                {evalResult.summary && (
                  <section className="metrics">
                    <article>
                      <span>Best risk reduction</span>
                      <strong>{evalResult.summary.best_risk_reduction?.replace(/_/g, " ")}</strong>
                    </article>
                    <article>
                      <span>Best efficiency</span>
                      <strong>{evalResult.summary.best_efficiency?.replace(/_/g, " ")}</strong>
                    </article>
                    <article>
                      <span>Trials run</span>
                      <strong>{evalResult.n_trials}</strong>
                    </article>
                    <article>
                      <span>Statistically significant</span>
                      <strong>{evalResult.summary.all_improvements_statistically_significant ? "Yes" : "Not all"}</strong>
                    </article>
                  </section>
                )}

                {/* Verdict banner */}
                {evalResult.summary?.verdict && (
                  <section className="panel" style={{ marginBottom: 12, background: evalResult.summary.optimized_ranks_first_in_risk_reduction ? "#f0fdf8" : "#fffbeb" }}>
                    <p style={{ margin: 0, fontSize: 14, fontWeight: 600 }}>
                      {evalResult.summary.verdict}
                    </p>
                  </section>
                )}

                {/* Strategy comparison table */}
                <section className="panel">
                  <div className="panel-heading"><div><p className="eyebrow">Strategy comparison</p><h2>All four strategies — 95% CI</h2></div></div>
                  <table><thead><tr>
                    <th>Strategy</th><th>Mean risk reduction</th><th>CI (95%)</th>
                    <th>Mean efficiency</th><th>Budget used</th>
                    <th>Risk rank</th><th>Eff rank</th>
                  </tr></thead><tbody>
                    {evalResult.strategies.map((s) => (
                      <tr key={s.strategy} className={s.strategy === "optimized" ? "highlight-row" : ""}>
                        <td><strong>{s.strategy.replace(/_/g, " ")}</strong></td>
                        <td>{fmt(s.mean_risk_reduction, 1)}</td>
                        <td style={{ fontSize: 11, color: "#66827d" }}>
                          {fmt(s.risk_reduction_ci_lower_95, 1)} – {fmt(s.risk_reduction_ci_upper_95, 1)}
                        </td>
                        <td>{fmt(s.mean_efficiency, 3)}</td>
                        <td>{pct(s.budget_utilization)}</td>
                        <td>#{s.rank_risk_reduction}</td>
                        <td>#{s.rank_efficiency}</td>
                      </tr>
                    ))}
                  </tbody></table>
                </section>

                {/* Paired t-tests */}
                {evalResult.paired_tests && (
                  <section className="panel" style={{ marginTop: 12 }}>
                    <div className="panel-heading"><div><p className="eyebrow">Statistical evidence</p><h2>Paired t-tests: optimized vs each baseline</h2></div></div>
                    <table><thead><tr>
                      <th>Baseline</th><th>Mean improvement</th><th>CI (95%)</th>
                      <th>p-value</th><th>Significant</th><th>Wins</th><th>Losses</th><th>Win rate</th>
                    </tr></thead><tbody>
                      {evalResult.paired_tests.map((pt) => (
                        <tr key={pt.baseline}>
                          <td>{pt.baseline.replace(/_/g, " ")}</td>
                          <td>{fmt(pt.mean_improvement, 2)}</td>
                          <td style={{ fontSize: 11, color: "#66827d" }}>
                            {fmt(pt.improvement_ci_lower_95, 2)} – {fmt(pt.improvement_ci_upper_95, 2)}
                          </td>
                          <td>{pt.p_value < 0.001 ? "<0.001" : fmt(pt.p_value, 4)}</td>
                          <td>
                            <span className={pt["significant_at_0.05"] ? "risk" : "risk high"}>
                              {pt["significant_at_0.05"] ? "Yes" : "No"}
                            </span>
                          </td>
                          <td style={{ color: "#16796d", fontWeight: 700 }}>{pt.optimized_wins}</td>
                          <td style={{ color: "#c03b29" }}>{pt.optimized_losses}</td>
                          <td>{pct(pt.win_rate)}</td>
                        </tr>
                      ))}
                    </tbody></table>
                  </section>
                )}

                {/* Bar charts */}
                <section className="grid" style={{ marginTop: 12 }}>
                  <article className="panel">
                    <div className="panel-heading"><div><p className="eyebrow">Visual</p><h2>Risk reduction by strategy</h2></div></div>
                    <div className="bar-chart">
                      {evalResult.strategies.map((s) => {
                        const maxRisk = Math.max(...evalResult.strategies.map((x) => x.mean_risk_reduction), 1);
                        return (
                          <div className="bar-row" key={s.strategy}>
                            <span style={{ fontSize: 11 }}>{s.strategy.replace(/_/g, " ")}</span>
                            <div className="bar-track">
                              <div
                                className={s.strategy === "optimized" ? "bar-fill" : "bar-fill secondary"}
                                style={{ width: `${(s.mean_risk_reduction / maxRisk) * 100}%` }}
                              />
                            </div>
                            <strong>{fmt(s.mean_risk_reduction, 1)}</strong>
                          </div>
                        );
                      })}
                    </div>
                  </article>

                  <article className="panel">
                    <div className="panel-heading"><div><p className="eyebrow">Visual</p><h2>Efficiency by strategy</h2></div></div>
                    <div className="bar-chart">
                      {evalResult.strategies.map((s) => {
                        const maxEff = Math.max(...evalResult.strategies.map((x) => x.mean_efficiency), 1);
                        return (
                          <div className="bar-row" key={s.strategy}>
                            <span style={{ fontSize: 11 }}>{s.strategy.replace(/_/g, " ")}</span>
                            <div className="bar-track">
                              <div
                                className={s.strategy === "optimized" ? "bar-fill" : "bar-fill secondary"}
                                style={{ width: `${(s.mean_efficiency / maxEff) * 100}%` }}
                              />
                            </div>
                            <strong>{fmt(s.mean_efficiency, 3)}</strong>
                          </div>
                        );
                      })}
                    </div>
                  </article>
                </section>
              </>
            )}
            {!evalResult && <Empty msg="Click 'Compare strategies' to see the evaluation." />}
          </>
        )}

        {/* ── HISTORY ──────────────────────────────────────────────────── */}
        {activeView === "history" && (
          <section className="panel">
            <div className="panel-heading"><div><p className="eyebrow">Saved runs</p><h2>Recent analysis</h2></div></div>
            {runs.length ? (
              <table><thead><tr><th>Run</th><th>Name</th><th>Risk score</th><th>Date</th><th>Status</th></tr></thead><tbody>
                {runs.map((run) => (
                  <tr key={run.id} className="click-row" onClick={() => openRun(run.id)}>
                    <td>#{run.id}</td>
                    <td>{run.name}</td>
                    <td><Badge value={run.score} /></td>
                    <td style={{fontSize:12,color:"#66827d"}}>
                      {run.created_at ? new Date(run.created_at).toLocaleString() : "—"}
                    </td>
                    <td>{run.status}</td>
                  </tr>
                ))}
              </tbody></table>
            ) : <Empty msg="Completed analyses will appear here." />}
          </section>
        )}
      </div>
    </main>
  );
}

// ── Model metrics panel (lazy-loaded from /api/prediction/model) ──────────────
function ModelMetrics() {
  const [info, setInfo] = useState(null);
  useEffect(() => {
    fetch("/api/prediction/model")
      .then((r) => r.json())
      .then(setInfo)
      .catch(() => {});
  }, []);

  if (!info) return null;
  const f = (v, d = 4) => (v == null ? "—" : Number(v).toFixed(d));

  return (
    <>
      {/* Honest framing banner */}
      {info.module_description && (
        <section className="panel" style={{ marginTop: 12, background: "#fffbeb", borderColor: "#fcd34d" }}>
          <p style={{ margin: 0, fontSize: 13, color: "#92400e" }}>
            <strong>Model framing: </strong>{info.module_description}
          </p>
        </section>
      )}

      <section className="panel" style={{ marginTop: 12 }}>
        <div className="panel-heading"><div><p className="eyebrow">Scenario-trained model</p><h2>Ensemble evaluation</h2></div></div>
        <section className="metrics" style={{ marginBottom: 12 }}>
          <article><span>Accuracy</span><strong>{f(info.accuracy)}</strong></article>
          <article><span>ROC-AUC</span><strong>{f(info.roc_auc)}</strong></article>
          <article><span>PR-AUC</span><strong>{f(info.pr_auc)}</strong></article>
          <article><span>F1</span><strong>{f(info.f1)}</strong></article>
        </section>
        <dl className="kv-list" style={{ marginBottom: 12 }}>
          <dt>Data source</dt><dd style={{fontSize:12}}>{info.data_source}</dd>
          <dt>Split method</dt><dd style={{fontSize:12}}>{info.split_method}</dd>
          <dt>SMOTE applied</dt><dd>{info.smote_applied ? "Yes" : "No"}</dd>
          <dt>Calibrated</dt><dd>{info.calibrated ? "Yes" : "No"}</dd>
          <dt>Threshold</dt><dd>{f(info.classification_threshold)}</dd>
          <dt>Positive rate (train / test)</dt>
          <dd>{f(info.positive_class_rate_train)} / {f(info.positive_class_rate_test)}</dd>
        </dl>

        <div className="panel-heading"><div><p className="eyebrow">Feature importance (Random Forest)</p></div></div>
        <div className="bar-chart">
          {Object.entries(info.feature_importances).map(([feat, imp]) => (
            <div className="bar-row" key={feat}>
              <span style={{ fontSize: 11 }}>{feat.replace(/_/g, " ")}</span>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${imp * 100}%` }} />
              </div>
              <strong>{f(imp, 3)}</strong>
            </div>
          ))}
        </div>
      </section>

      {/* Baseline comparison */}
      {info.baseline_comparison && (
        <section className="panel" style={{ marginTop: 12 }}>
          <div className="panel-heading"><div><p className="eyebrow">Baseline comparison</p><h2>Ensemble vs. simpler models</h2></div></div>
          <table><thead><tr><th>Model</th><th>Accuracy</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th></tr></thead><tbody>
            {Object.entries(info.baseline_comparison).map(([name, m]) => (
              <tr key={name}>
                <td>{name.replace(/_/g, " ")}</td>
                <td>{f(m.accuracy)}</td>
                <td>{f(m.f1)}</td>
                <td>{m.roc_auc != null ? f(m.roc_auc) : "—"}</td>
                <td>{m.pr_auc != null ? f(m.pr_auc) : "—"}</td>
              </tr>
            ))}
            {/* Ensemble row for comparison */}
            <tr className="highlight-row">
              <td><strong>ensemble (this model)</strong></td>
              <td>{f(info.accuracy)}</td>
              <td>{f(info.f1)}</td>
              <td>{f(info.roc_auc)}</td>
              <td>{f(info.pr_auc)}</td>
            </tr>
          </tbody></table>
        </section>
      )}
    </>
  );
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode><App /></React.StrictMode>
);
