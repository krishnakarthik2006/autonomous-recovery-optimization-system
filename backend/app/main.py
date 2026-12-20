from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
import numpy as np
import networkx as nx
import pulp
from sklearn.linear_model import LogisticRegression

from .database import engine, get_db
from .models import AnalysisRun, Base

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Autonomous Recovery and Optimization System",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Node(BaseModel):
    id: str
    capacity: float = Field(ge=0)
    demand: float = Field(ge=0)
    recovery_priority: float = Field(default=0.5, ge=0, le=1)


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


@app.get("/health")
def health():
    return {"status": "healthy", "service": "recovery-optimization"}


@app.post("/api/analyze")
def analyze(request: AnalysisRequest, db: Session = Depends(get_db)):
    graph = nx.DiGraph()
    node_ids_in_request = [node.id for node in request.graph.nodes]
    if len(set(node_ids_in_request)) != len(node_ids_in_request):
        raise HTTPException(status_code=422, detail="Node IDs must be unique")

    for node in request.graph.nodes:
        graph.add_node(
            node.id,
            capacity=node.capacity,
            demand=node.demand,
            recovery_priority=node.recovery_priority,
        )
    known_nodes = set(node_ids_in_request)
    for edge in request.graph.edges:
        if edge.source not in known_nodes or edge.target not in known_nodes:
            raise HTTPException(status_code=422, detail="Edges must reference existing nodes")
        graph.add_edge(edge.source, edge.target, capacity=edge.capacity, cost=edge.cost)

    node_ids = list(graph.nodes)
    if not node_ids:
        result = {
            "risk_score": 0,
            "critical_nodes": [],
            "recommended_actions": [],
            "recovery_plan": [],
            "network": {"nodes": [], "edges": []},
        }
        return persist_run(db, "Recovery analysis", result)

    centrality = nx.betweenness_centrality(graph, weight="cost")
    features = []
    labels = []
    for node in node_ids:
        demand = graph.nodes[node]["demand"]
        capacity = graph.nodes[node]["capacity"]
        utilization = demand / capacity if capacity else 1.0
        features.append([utilization, centrality[node], graph.nodes[node]["recovery_priority"]])
        labels.append(1 if utilization > 0.85 or centrality[node] > 0.1 else 0)

    unique_labels = set(labels)
    risk_scores = {}
    if len(unique_labels) > 1:
        model = LogisticRegression(random_state=42)
        model.fit(features, labels)
        probabilities = model.predict_proba(features)
        classes = list(model.classes_)
        risk_index = classes.index(1) if 1 in classes else len(classes) - 1
        risk_scores = {
            node: float(probabilities[index][risk_index])
            for index, node in enumerate(node_ids)
        }
    else:
        for index, node in enumerate(node_ids):
            utilization = features[index][0]
            risk_scores[node] = min(1.0, 0.45 * utilization + 0.35 * centrality[node])

    critical_nodes = [
        node for node in sorted(node_ids, key=risk_scores.get, reverse=True)
        if risk_scores[node] >= 0.5
    ]

    optimization = pulp.LpProblem("recovery_plan", pulp.LpMaximize)
    selected = {node: pulp.LpVariable(f"recover_{index}", cat="Binary") for index, node in enumerate(node_ids)}
    optimization += pulp.lpSum(
        selected[node] * (
            risk_scores[node] * 70
            + graph.nodes[node]["recovery_priority"] * 30
        )
        for node in node_ids
    )
    optimization += pulp.lpSum(
        selected[node] * max(1.0, graph.nodes[node]["demand"])
        for node in node_ids
    ) <= request.budget
    optimization.solve(pulp.PULP_CBC_CMD(msg=False))

    recovery_plan = [
        {
            "node": node,
            "risk": round(risk_scores[node], 3),
            "estimated_cost": round(max(1.0, graph.nodes[node]["demand"]), 2),
            "priority": round(graph.nodes[node]["recovery_priority"], 3),
        }
        for node in node_ids
        if pulp.value(selected[node]) > 0.5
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
            "capacity": graph.nodes[node]["capacity"],
            "demand": graph.nodes[node]["demand"],
            "risk": round(risk_scores[node], 3),
        }
        for node in node_ids
    ]
    network_edges = [
        {"source": source, "target": target, "cost": data["cost"], "capacity": data["capacity"]}
        for source, target, data in graph.edges(data=True)
    ]

    result = {
        "risk_score": round(float(np.mean(list(risk_scores.values()))), 3),
        "critical_nodes": critical_nodes,
        "recommended_actions": actions,
        "recovery_plan": recovery_plan,
        "network": {"nodes": network_nodes, "edges": network_edges},
    }
    return persist_run(db, "Recovery analysis", result)


def persist_run(db: Session, name: str, result: dict):
    run = AnalysisRun(name=name, status="completed", score=result["risk_score"], result=result)
    db.add(run)
    db.commit()
    db.refresh(run)
    return {**result, "run_id": run.id}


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
        {
            "id": run.id,
            "name": run.name,
            "status": run.status,
            "score": run.score,
        }
        for run in runs
    ]


@app.get("/api/runs/{run_id}")
def get_run(run_id: int, db: Session = Depends(get_db)):
    run = db.get(AnalysisRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found")
    return {"id": run.id, "name": run.name, "status": run.status, "score": run.score, "result": run.result}
