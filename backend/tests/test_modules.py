"""Tests for the five new analytical modules."""
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

SAMPLE_GRAPH = {
    "nodes": [
        {"id": "gateway", "capacity": 100, "demand": 95, "recovery_priority": 0.9},
        {"id": "auth",    "capacity": 80,  "demand": 56, "recovery_priority": 0.7},
        {"id": "database","capacity": 120, "demand": 108,"recovery_priority": 0.95},
        {"id": "workers", "capacity": 90,  "demand": 58, "recovery_priority": 0.55},
    ],
    "edges": [
        {"source": "gateway",  "target": "auth",     "capacity": 80, "cost": 1},
        {"source": "gateway",  "target": "workers",  "capacity": 70, "cost": 2},
        {"source": "auth",     "target": "database", "capacity": 60, "cost": 1},
        {"source": "database", "target": "workers",  "capacity": 50, "cost": 3},
    ],
}

PAYLOAD = {"graph": SAMPLE_GRAPH, "budget": 120}


# ---------------------------------------------------------------------------
# Module 1 — Failure Prediction
# ---------------------------------------------------------------------------

def test_prediction_model_info():
    response = client.get("/api/prediction/model")
    assert response.status_code == 200
    body = response.json()
    assert "accuracy" in body
    assert "roc_auc" in body
    assert "feature_importances" in body
    assert body["training_samples"] > 0


def test_prediction_predict():
    response = client.post("/api/prediction/predict", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert "predictions" in body
    assert len(body["predictions"]) == 4
    for pred in body["predictions"]:
        assert "node_id" in pred
        assert 0.0 <= pred["failure_probability"] <= 1.0
        assert isinstance(pred["predicted_failure"], bool)
    assert 0.0 <= body["overall_failure_probability"] <= 1.0


# ---------------------------------------------------------------------------
# Module 2 — Critical Infrastructure Analysis
# ---------------------------------------------------------------------------

def test_infrastructure_analyze():
    response = client.post("/api/infrastructure/analyze", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert "centrality_metrics" in body
    assert "bottlenecks" in body
    assert "resilience" in body
    assert "cascade_from_top_risk_node" in body
    assert "risk_scores" in body
    # All 4 nodes should have centrality entries
    assert len(body["centrality_metrics"]) == 4
    for node_id, metrics in body["centrality_metrics"].items():
        assert "betweenness" in metrics
        assert "closeness" in metrics


def test_infrastructure_cascade_custom():
    response = client.post(
        "/api/infrastructure/cascade?initial_nodes=gateway&propagation_threshold=0.5",
        json=PAYLOAD,
    )
    assert response.status_code == 200
    body = response.json()
    assert "total_failed" in body
    assert "failure_fraction" in body


def test_infrastructure_cascade_unknown_node():
    response = client.post(
        "/api/infrastructure/cascade?initial_nodes=nonexistent",
        json=PAYLOAD,
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Module 3 — Multi-Objective Optimization
# ---------------------------------------------------------------------------

def test_multi_objective_optimization():
    response = client.post("/api/optimization/multi-objective", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    for plan_name in ("balanced", "cost_optimal", "time_optimal", "risk_optimal"):
        assert plan_name in body
        plan = body[plan_name]
        assert "selected" in plan
        assert "total_cost" in plan
        assert "risk_reduction" in plan
    assert "pareto_front" in body
    assert len(body["pareto_front"]) >= 3


# ---------------------------------------------------------------------------
# Module 4 — Monte Carlo Simulation
# ---------------------------------------------------------------------------

def test_monte_carlo_random():
    payload = {**PAYLOAD, "n_trials": 50, "disruption_type": "random_disruption", "recovery_strategy": "optimized"}
    response = client.post("/api/simulation/montecarlo", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["n_trials"] == 50
    assert "unavailability" in body
    assert "p50" in body["unavailability"]
    assert len(body["trial_sparkline"]) == 50


def test_monte_carlo_targeted():
    payload = {**PAYLOAD, "n_trials": 50, "disruption_type": "targeted_attack", "recovery_strategy": "highest_risk_first"}
    response = client.post("/api/simulation/montecarlo", json=payload)
    assert response.status_code == 200


def test_monte_carlo_cascading():
    payload = {**PAYLOAD, "n_trials": 50, "disruption_type": "cascading", "recovery_strategy": "lowest_cost_first"}
    response = client.post("/api/simulation/montecarlo", json=payload)
    assert response.status_code == 200


def test_scenario_comparison():
    payload = {**PAYLOAD, "n_trials": 50}
    response = client.post("/api/simulation/scenarios", json=payload)
    assert response.status_code == 200
    body = response.json()
    # 3 disruption types × 4 recovery strategies = 12 scenarios
    assert len(body["scenarios"]) == 12
    for s in body["scenarios"]:
        assert "mean_unavailability" in s
        assert "mean_recovery_rate" in s


# ---------------------------------------------------------------------------
# Module 5 — Performance Evaluation
# ---------------------------------------------------------------------------

def test_strategy_comparison():
    response = client.post("/api/evaluation/compare", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert "strategies" in body
    assert len(body["strategies"]) == 4
    strategy_names = {s["strategy"] for s in body["strategies"]}
    assert strategy_names == {"random", "highest_risk_first", "lowest_cost_first", "optimized"}

    for s in body["strategies"]:
        assert "risk_reduction" in s
        assert "efficiency" in s
        assert "rank_risk_reduction" in s

    assert "improvement_over_baselines" in body
    assert "risk_reduction_pct_improvement" in body["improvement_over_baselines"]
    assert "summary" in body
