from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
import numpy as np
import networkx as nx

from .database import engine, get_db
from .models import AnalysisRun, Base
from .prediction import predict_failures, get_model_evaluation
from .infrastructure import (
    compute_centrality_metrics,
    detect_bottlenecks,
    simulate_cascading_failures,
    compute_resilience_metrics,
)
from .optimization import multi_objective_optimize
from .simulation import run_monte_carlo, run_scenario_comparison
from .evaluation import evaluate_strategies
from .data_ingestion import load_rts_gmlc, load_grid2op_case14, dataset_status

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Autonomous Recovery and Optimization System",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:80",
        "http://localhost",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class Node(BaseModel):
    id: str
    capacity: float = Field(ge=0)
    demand: float = Field(ge=0)
    recovery_priority: float = Field(default=0.5, ge=0, le=1)
    recovery_time: float = Field(default=0.0, ge=0)
    resource_units: float = Field(default=1.0, ge=0)
    historical_failure_rate: float = Field(default=0.12, ge=0, le=1)
    avg_response_time_norm: float = Field(default=0.35, ge=0, le=1)
    error_rate_norm: float = Field(default=0.08, ge=0, le=1)


class Edge(BaseModel):
    source: str
    target: str
    capacity: float = Field(ge=0)
    cost: float = Field(default=1, ge=0)


class SystemGraph(BaseModel):
    nodes: list[Node]
    edges: list[Edge]


class AnalysisRequest(BaseModel):
    graph: SystemGraph
    budget: float = Field(default=100, ge=0)


class AnalysisName(BaseModel):
    name: str = Field(default="Recovery analysis", min_length=1, max_length=128)


class SimulationRequest(BaseModel):
    graph: SystemGraph
    budget: float = Field(default=100, ge=0)
    n_trials: int = Field(default=500, ge=50, le=2000)
    disruption_type: str = Field(
        default="random_disruption",
        pattern="^(random_disruption|targeted_attack|cascading)$",
    )
    recovery_strategy: str = Field(
        default="optimized",
        pattern="^(random|highest_risk_first|lowest_cost_first|optimized)$",
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_graph(request_graph: SystemGraph) -> tuple[nx.MultiGraph, list[str]]:
    """
    Validate and build a NetworkX MultiGraph.

    MultiGraph is used instead of DiGraph because:
      - Transmission lines carry power in both directions (undirected).
      - Multiple circuits can connect the same two buses (multigraph).
    """
    node_ids = [node.id for node in request_graph.nodes]
    if len(set(node_ids)) != len(node_ids):
        raise HTTPException(status_code=422, detail="Node IDs must be unique")

    G = nx.MultiGraph()
    for node in request_graph.nodes:
        G.add_node(
            node.id,
            capacity=node.capacity,
            demand=node.demand,
            recovery_priority=node.recovery_priority,
            recovery_time=node.recovery_time if node.recovery_time > 0 else max(1.0, node.demand * 0.5),
            resource_units=node.resource_units,
            historical_failure_rate=node.historical_failure_rate,
            avg_response_time_norm=node.avg_response_time_norm,
            error_rate_norm=node.error_rate_norm,
        )

    known_nodes = set(node_ids)
    for edge in request_graph.edges:
        if edge.source not in known_nodes or edge.target not in known_nodes:
            raise HTTPException(status_code=422, detail="Edges must reference existing nodes")
        # add_edge on MultiGraph preserves each parallel circuit separately
        G.add_edge(edge.source, edge.target, capacity=edge.capacity, cost=edge.cost)

    return G, node_ids


def _compute_risk_scores(G: nx.Graph, node_ids: list[str]) -> dict[str, float]:
    """
    Compute per-node risk scores using the pre-trained ensemble from prediction.py.
    betweenness_centrality is computed on a simple-graph projection of G.
    """
    if not node_ids:
        return {}

    # Betweenness on a simple undirected projection (multigraph-safe)
    if G.is_multigraph():
        G_simple = nx.Graph()
        G_simple.add_nodes_from(G.nodes)
        for u, v, data in G.edges(data=True):
            if not G_simple.has_edge(u, v):
                G_simple.add_edge(u, v, cost=data.get("cost", 1))
            else:
                G_simple[u][v]["cost"] = min(G_simple[u][v]["cost"], data.get("cost", 1))
    else:
        G_simple = G

    centrality = nx.betweenness_centrality(G_simple, weight="cost")

    nodes_list = [
        {
            "id": nid,
            "capacity": G.nodes[nid]["capacity"],
            "demand": G.nodes[nid]["demand"],
            "recovery_priority": G.nodes[nid]["recovery_priority"],
            "historical_failure_rate": G.nodes[nid].get("historical_failure_rate", 0.12),
            "avg_response_time_norm": G.nodes[nid].get("avg_response_time_norm", 0.35),
            "error_rate_norm": G.nodes[nid].get("error_rate_norm", 0.08),
        }
        for nid in node_ids
    ]

    predictions = predict_failures(nodes_list, centrality)
    return {p["node_id"]: p["failure_probability"] for p in predictions}


def _nodes_as_dicts(G: nx.Graph, node_ids: list[str]) -> list[dict]:
    return [{"id": nid, **G.nodes[nid]} for nid in node_ids]


def persist_run(db: Session, name: str, result: dict):
    run = AnalysisRun(name=name, status="completed", score=result["risk_score"], result=result)
    db.add(run)
    db.commit()
    db.refresh(run)
    return {**result, "run_id": run.id}


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "healthy", "service": "recovery-optimization"}


@app.post("/api/analyze")
def analyze(request: AnalysisRequest, db: Session = Depends(get_db)):
    G, node_ids = _build_graph(request.graph)

    if not node_ids:
        result = {
            "risk_score": 0,
            "critical_nodes": [],
            "recommended_actions": [],
            "recovery_plan": [],
            "network": {"nodes": [], "edges": []},
        }
        return persist_run(db, "Recovery analysis", result)

    risk_scores = _compute_risk_scores(G, node_ids)
    critical_nodes = [
        node for node in sorted(node_ids, key=risk_scores.get, reverse=True)
        if risk_scores[node] >= 0.5
    ]

    # Use the balanced plan from the shared multi-objective optimizer
    # so /api/analyze is consistent with /api/optimization/multi-objective
    nodes_list = _nodes_as_dicts(G, node_ids)
    opt_result = multi_objective_optimize(
        nodes=nodes_list,
        risk_scores=risk_scores,
        budget=request.budget,
        pareto_steps=5,
    )
    balanced_plan = opt_result["balanced"]

    recovery_plan = [
        {
            "node": item["node"],
            "risk": item["risk"],
            "estimated_cost": item["cost"],
            "priority": item["priority"],
            "relative_risk_reduction_pct": balanced_plan.get("relative_risk_reduction_pct", 0),
        }
        for item in balanced_plan.get("selected", [])
    ]
    recovery_plan.sort(key=lambda item: item["risk"], reverse=True)

    actions = [
        {
            "node": node,
            "action": "Restore capacity and reroute traffic" if risk_scores[node] > 0.7 else "Monitor and reinforce",
            "risk": round(risk_scores[node], 3),
        }
        for node in critical_nodes
    ]

    network_nodes = [
        {
            "id": node,
            "capacity": G.nodes[node]["capacity"],
            "demand": G.nodes[node]["demand"],
            "risk": round(risk_scores[node], 3),
        }
        for node in node_ids
    ]
    network_edges = [
        {"source": s, "target": t, "cost": d.get("cost", 1), "capacity": d.get("capacity", 0)}
        for s, t, d in G.edges(data=True)
    ]

    result = {
        "risk_score": round(float(np.mean(list(risk_scores.values()))), 3),
        "critical_nodes": critical_nodes,
        "recommended_actions": actions,
        "recovery_plan": recovery_plan,
        "network": {"nodes": network_nodes, "edges": network_edges},
    }
    return persist_run(db, "Recovery analysis", result)


@app.post("/api/analyze/save")
def analyze_and_save(request: AnalysisRequest, name: AnalysisName, db: Session = Depends(get_db)):
    result = analyze(request, db)
    run_id = result.get("run_id")
    if run_id:
        run = db.get(AnalysisRun, run_id)
        if run:
            run.name = name.name
            db.commit()
    return result


@app.get("/api/runs")
def list_runs(limit: int = 20, db: Session = Depends(get_db)):
    runs = db.query(AnalysisRun).order_by(AnalysisRun.id.desc()).limit(max(1, min(limit, 100))).all()
    return [
        {"id": run.id, "name": run.name, "status": run.status, "score": run.score,
         "created_at": run.created_at.isoformat() if run.created_at else None}
        for run in runs
    ]


@app.get("/api/runs/{run_id}")
def get_run(run_id: int, db: Session = Depends(get_db)):
    run = db.get(AnalysisRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found")
    return {"id": run.id, "name": run.name, "status": run.status, "score": run.score,
            "created_at": run.created_at.isoformat() if run.created_at else None,
            "result": run.result}


# ---------------------------------------------------------------------------
# Module 1 — Network Failure Prediction
# ---------------------------------------------------------------------------

@app.get("/api/prediction/model")
def get_prediction_model_info():
    """Return training metrics and feature importances for the failure prediction model."""
    return get_model_evaluation()


@app.post("/api/prediction/predict")
def predict_node_failures(request: AnalysisRequest):
    """
    Predict failure probability for each node using the pre-trained ensemble model.
    Returns per-node failure_probability and predicted_failure flag.
    """
    G, node_ids = _build_graph(request.graph)
    if not node_ids:
        return {"predictions": [], "overall_failure_probability": 0.0, "high_risk_nodes": []}
    # Reuse _compute_risk_scores which already does the correct simple-graph projection
    # Then call predict_failures with the same projected centrality
    if G.is_multigraph():
        G_simple = nx.Graph()
        G_simple.add_nodes_from(G.nodes)
        for u, v, data in G.edges(data=True):
            if not G_simple.has_edge(u, v):
                G_simple.add_edge(u, v, cost=data.get("cost", 1))
            else:
                G_simple[u][v]["cost"] = min(G_simple[u][v]["cost"], data.get("cost", 1))
    else:
        G_simple = G
    centrality = nx.betweenness_centrality(G_simple, weight="cost")
    nodes_list = [
        {
            "id": nid,
            "capacity": G.nodes[nid]["capacity"],
            "demand": G.nodes[nid]["demand"],
            "recovery_priority": G.nodes[nid]["recovery_priority"],
            "historical_failure_rate": G.nodes[nid].get("historical_failure_rate", 0.12),
            "avg_response_time_norm": G.nodes[nid].get("avg_response_time_norm", 0.35),
            "error_rate_norm": G.nodes[nid].get("error_rate_norm", 0.08),
        }
        for nid in node_ids
    ]
    predictions = predict_failures(nodes_list, centrality)
    overall_risk = round(float(np.mean([p["failure_probability"] for p in predictions])), 4) if predictions else 0.0
    return {
        "predictions": predictions,
        "overall_failure_probability": overall_risk,
        "high_risk_nodes": [p["node_id"] for p in predictions if p["predicted_failure"]],
    }


# ---------------------------------------------------------------------------
# Module 2 — Critical Infrastructure Analysis
# ---------------------------------------------------------------------------

@app.post("/api/infrastructure/analyze")
def infrastructure_analysis(request: AnalysisRequest):
    """
    Deep graph analysis: centrality metrics, bottleneck detection,
    cascading failure simulation, and resilience metrics.
    """
    G, node_ids = _build_graph(request.graph)
    if not node_ids:
        return {"error": "Empty graph"}

    risk_scores = _compute_risk_scores(G, node_ids)

    centrality_metrics = compute_centrality_metrics(G)
    bottlenecks = detect_bottlenecks(G)
    resilience = compute_resilience_metrics(G)

    # Simulate cascading failure starting from the highest-risk node
    top_risk_node = max(node_ids, key=lambda n: risk_scores.get(n, 0))
    cascade = simulate_cascading_failures(
        G,
        initial_failed=[top_risk_node],
        risk_scores=risk_scores,
    )

    return {
        "centrality_metrics": centrality_metrics,
        "bottlenecks": bottlenecks,
        "resilience": resilience,
        "cascade_from_top_risk_node": {
            "initial_node": top_risk_node,
            **cascade,
        },
        "risk_scores": {n: round(v, 4) for n, v in risk_scores.items()},
    }


@app.post("/api/infrastructure/cascade")
def custom_cascade(
    request: AnalysisRequest,
    initial_nodes: list[str] = Query(default=[]),
    propagation_threshold: float = Query(default=0.6, ge=0, le=1),
):
    """
    Simulate a cascading failure starting from caller-specified initial nodes.
    """
    G, node_ids = _build_graph(request.graph)
    if not node_ids:
        return {"error": "Empty graph"}

    # Validate initial_nodes
    unknown = [n for n in initial_nodes if n not in set(node_ids)]
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown initial nodes: {unknown}")

    risk_scores = _compute_risk_scores(G, node_ids)
    seed = initial_nodes if initial_nodes else [max(node_ids, key=lambda n: risk_scores.get(n, 0))]

    cascade = simulate_cascading_failures(
        G,
        initial_failed=seed,
        risk_scores=risk_scores,
        propagation_threshold=propagation_threshold,
    )
    return cascade


# ---------------------------------------------------------------------------
# Module 3 — Multi-Objective Recovery Optimization
# ---------------------------------------------------------------------------

@app.post("/api/optimization/multi-objective")
def multi_objective_recovery(
    request: AnalysisRequest,
    pareto_steps: int = Query(default=9, ge=3, le=20),
):
    """
    Run multi-objective optimization (cost / time / risk).
    Returns four named plans (balanced, cost-optimal, time-optimal, risk-optimal)
    plus a Pareto sweep.
    """
    G, node_ids = _build_graph(request.graph)
    if not node_ids:
        return {"error": "Empty graph"}

    risk_scores = _compute_risk_scores(G, node_ids)
    nodes_list = _nodes_as_dicts(G, node_ids)

    return multi_objective_optimize(
        nodes=nodes_list,
        risk_scores=risk_scores,
        budget=request.budget,
        pareto_steps=pareto_steps,
    )


# ---------------------------------------------------------------------------
# Module 4 — What-if Simulation (Monte Carlo)
# ---------------------------------------------------------------------------

@app.post("/api/simulation/montecarlo")
def monte_carlo_simulation(request: SimulationRequest):
    """
    Run a Monte Carlo simulation for the given disruption type and recovery strategy.
    Returns statistical summaries and a 50-trial sparkline.
    """
    G, node_ids = _build_graph(request.graph)
    if not node_ids:
        return {"error": "Empty graph"}

    risk_scores = _compute_risk_scores(G, node_ids)
    nodes_list = _nodes_as_dicts(G, node_ids)

    return run_monte_carlo(
        nodes=nodes_list,
        G=G,
        risk_scores=risk_scores,
        budget=request.budget,
        n_trials=request.n_trials,
        disruption_type=request.disruption_type,
        recovery_strategy=request.recovery_strategy,
    )


@app.post("/api/simulation/scenarios")
def scenario_comparison(request: SimulationRequest):
    """
    Run all disruption × strategy combinations (12 scenarios) and return a comparison matrix.
    """
    G, node_ids = _build_graph(request.graph)
    if not node_ids:
        return {"error": "Empty graph"}

    risk_scores = _compute_risk_scores(G, node_ids)
    nodes_list = _nodes_as_dicts(G, node_ids)

    return run_scenario_comparison(
        nodes=nodes_list,
        G=G,
        risk_scores=risk_scores,
        budget=request.budget,
        n_trials=request.n_trials,
    )


# ---------------------------------------------------------------------------
# Module 5 — Performance Evaluation
# ---------------------------------------------------------------------------

@app.post("/api/evaluation/compare")
def compare_strategies(request: AnalysisRequest):
    """
    Compare four recovery strategies (random, highest-risk-first, lowest-cost-first,
    optimized) on risk reduction, cost, efficiency and time.
    Returns rankings and improvement metrics for the optimized strategy.
    """
    G, node_ids = _build_graph(request.graph)
    if not node_ids:
        return {"error": "Empty graph"}

    risk_scores = _compute_risk_scores(G, node_ids)
    nodes_list = _nodes_as_dicts(G, node_ids)

    return evaluate_strategies(
        nodes=nodes_list,
        risk_scores=risk_scores,
        budget=request.budget,
    )


# ---------------------------------------------------------------------------
# Dataset endpoints
# ---------------------------------------------------------------------------

@app.get("/api/datasets/status")
def get_dataset_status():
    """Check which real-world datasets are available on disk."""
    return dataset_status()


@app.get("/api/datasets/rts-gmlc")
def get_rts_gmlc_graph():
    """
    Load the RTS-GMLC 73-bus power system as a graph-ready payload.
    Returns nodes and edges in the same format accepted by all /api/* endpoints.
    """
    try:
        data = load_rts_gmlc()
        return {
            "source": "RTS-GMLC",
            "node_count": len(data["nodes"]),
            "edge_count": len(data["edges"]),
            "metadata": {
                k: v for k, v in data["metadata"].items()
                if k not in ("buses", "branches", "generators", "bus_generator_map")
            },
            "graph": {
                "nodes": [{
                    "id": n["id"],
                    "capacity": n["capacity"],
                    "demand": n["demand"],
                    "recovery_priority": n["recovery_priority"],
                    "recovery_time": n["recovery_time"],
                    "resource_units": n["resource_units"],
                    "historical_failure_rate": n["historical_failure_rate"],
                    "avg_response_time_norm": n["avg_response_time_norm"],
                    "error_rate_norm": n["error_rate_norm"],
                } for n in data["nodes"]],
                "edges": [{
                    "source": e["source"],
                    "target": e["target"],
                    "capacity": e["capacity"],
                    "cost": e["cost"],
                } for e in data["edges"]],
            },
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/datasets/grid2op-case14")
def get_grid2op_case14_graph():
    """
    Load the Grid2Op IEEE case-14 sandbox as a graph-ready payload.
    """
    try:
        data = load_grid2op_case14()
        return {
            "source": "Grid2Op-case14",
            "node_count": len(data["nodes"]),
            "edge_count": len(data["edges"]),
            "metadata": data["metadata"],
            "graph": {
                "nodes": [{
                    "id": n["id"],
                    "capacity": n["capacity"],
                    "demand": n["demand"],
                    "recovery_priority": n["recovery_priority"],
                    "recovery_time": n["recovery_time"],
                    "resource_units": n["resource_units"],
                    "historical_failure_rate": n["historical_failure_rate"],
                    "avg_response_time_norm": n["avg_response_time_norm"],
                    "error_rate_norm": n["error_rate_norm"],
                } for n in data["nodes"]],
                "edges": [{
                    "source": e["source"],
                    "target": e["target"],
                    "capacity": e["capacity"],
                    "cost": e["cost"],
                } for e in data["edges"]],
            },
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
