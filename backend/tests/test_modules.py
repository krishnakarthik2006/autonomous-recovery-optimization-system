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
        assert "mean_risk_reduction" in s
        assert "mean_efficiency" in s
        assert "rank_risk_reduction" in s

    assert "improvement_over_baselines" in body or "paired_tests" in body
    assert "summary" in body


# ---------------------------------------------------------------------------
# Dataset endpoints
# ---------------------------------------------------------------------------

def test_dataset_status():
    response = client.get("/api/datasets/status")
    assert response.status_code == 200
    body = response.json()
    assert "rts_gmlc_available" in body
    assert "grid2op_case14_available" in body


def test_rts_gmlc_graph_loads():
    response = client.get("/api/datasets/rts-gmlc")
    assert response.status_code == 200
    body = response.json()
    assert body["node_count"] == 73
    assert body["edge_count"] == 120
    assert "graph" in body
    assert len(body["graph"]["nodes"]) == 73
    # Every node must have the required fields
    for node in body["graph"]["nodes"]:
        assert "id" in node
        assert "capacity" in node
        assert "demand" in node
        assert "historical_failure_rate" in node


def test_grid2op_case14_graph_loads():
    response = client.get("/api/datasets/grid2op-case14")
    assert response.status_code == 200
    body = response.json()
    assert body["node_count"] == 14
    assert body["edge_count"] > 0
    assert "graph" in body


def test_prediction_model_uses_real_data():
    response = client.get("/api/prediction/model")
    assert response.status_code == 200
    body = response.json()
    assert "RTS-GMLC" in body["data_source"]
    assert body["training_samples"] > 0
    assert body["accuracy_ci_95"]["ci_lower_95"] > 0
    assert "classification_threshold" in body


def test_scenario_comparison_has_ilp_flag():
    payload = {**PAYLOAD, "n_trials": 50}
    response = client.post("/api/simulation/scenarios", json=payload)
    assert response.status_code == 200
    body = response.json()
    # Optimized rows must carry uses_real_ilp=True
    opt_rows = [s for s in body["scenarios"] if s["recovery_strategy"] == "optimized"]
    assert all(s["uses_real_ilp"] for s in opt_rows)
    # improvements block must be present
    assert "improvements_vs_best_baseline" in body


def test_evaluation_paired_tests():
    response = client.post("/api/evaluation/compare", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert "paired_tests" in body
    assert len(body["paired_tests"]) == 3  # one per baseline
    for pt in body["paired_tests"]:
        assert "p_value" in pt
        assert "optimized_wins" in pt
        assert "win_rate" in pt
    assert "verdict" in body["summary"]
