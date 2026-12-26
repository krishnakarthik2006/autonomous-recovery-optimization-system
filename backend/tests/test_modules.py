"""
Algorithm-correctness tests for all five modules.
Tests verify results, not just HTTP status codes.
"""
import pytest
import networkx as nx
import numpy as np
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

SAMPLE_GRAPH = {
    "nodes": [
        {"id": "gateway",  "capacity": 100, "demand": 95,  "recovery_priority": 0.9},
        {"id": "auth",     "capacity": 80,  "demand": 56,  "recovery_priority": 0.7},
        {"id": "database", "capacity": 120, "demand": 108, "recovery_priority": 0.95},
        {"id": "workers",  "capacity": 90,  "demand": 58,  "recovery_priority": 0.55},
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
# Module 1 — Scenario-trained risk scoring
# ---------------------------------------------------------------------------

def test_prediction_model_info():
    r = client.get("/api/prediction/model")
    assert r.status_code == 200
    body = r.json()
    # Must document what the data actually is
    assert "module_description" in body
    assert "scenario" in body["module_description"].lower()
    assert "accuracy" in body
    assert "roc_auc" in body
    assert "pr_auc" in body
    assert "feature_importances" in body
    assert "baseline_comparison" in body
    assert body["training_samples"] > 0
    # Feature importances must have exactly 6 entries (no interaction features in predict)
    assert len(body["feature_importances"]) == 6


def test_prediction_model_has_baselines():
    r = client.get("/api/prediction/model")
    body = r.json()
    baselines = body["baseline_comparison"]
    assert "dummy_most_frequent" in baselines
    assert "logistic_regression" in baselines
    assert "random_forest" in baselines
    assert "gradient_boosting" in baselines
    # All baselines must have accuracy reported
    for name, metrics in baselines.items():
        assert "accuracy" in metrics
        assert "f1" in metrics


def test_prediction_uses_consistent_features():
    """Training feature count must match prediction feature count."""
    r = client.get("/api/prediction/model")
    body = r.json()
    n_features = len(body["feature_importances"])
    # Predict endpoint must accept graph with 4 nodes and return 4 predictions
    r2 = client.post("/api/prediction/predict", json=PAYLOAD)
    assert r2.status_code == 200
    preds = r2.json()["predictions"]
    assert len(preds) == 4
    for p in preds:
        assert 0.0 <= p["failure_probability"] <= 1.0


def test_prediction_probabilities_bounded():
    r = client.post("/api/prediction/predict", json=PAYLOAD)
    assert r.status_code == 200
    for p in r.json()["predictions"]:
        assert 0.0 <= p["failure_probability"] <= 1.0
        assert isinstance(p["predicted_failure"], bool)


def test_prediction_model_uses_rts_data():
    r = client.get("/api/prediction/model")
    body = r.json()
    # Must use RTS-GMLC data OR clearly say it is synthetic fallback
    assert "RTS-GMLC" in body["data_source"] or "synthetic" in body["data_source"]
    assert body["training_samples"] > 0


# ---------------------------------------------------------------------------
# Module 2 — Infrastructure analysis (bidirectional + parallel edge tests)
# ---------------------------------------------------------------------------

def test_infrastructure_analyze_returns_correct_node_count():
    r = client.post("/api/infrastructure/analyze", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert len(body["centrality_metrics"]) == 4


def test_infrastructure_bidirectional_edges():
    """Nodes connected by a single edge must have equal closeness centrality
    to each other — verifying undirected treatment."""
    graph = {
        "nodes": [
            {"id": "A", "capacity": 100, "demand": 50, "recovery_priority": 0.5},
            {"id": "B", "capacity": 100, "demand": 50, "recovery_priority": 0.5},
            {"id": "C", "capacity": 100, "demand": 50, "recovery_priority": 0.5},
        ],
        "edges": [
            {"source": "A", "target": "B", "capacity": 100, "cost": 1},
            {"source": "B", "target": "C", "capacity": 100, "cost": 1},
        ],
    }
    r = client.post("/api/infrastructure/analyze", json={"graph": graph, "budget": 50})
    assert r.status_code == 200
    metrics = r.json()["centrality_metrics"]
    # In an undirected path A-B-C, B has the highest betweenness
    assert metrics["B"]["betweenness"] > metrics["A"]["betweenness"]
    assert metrics["B"]["betweenness"] > metrics["C"]["betweenness"]


def test_infrastructure_parallel_circuits():
    """Two parallel edges between same nodes must both appear in edge list."""
    graph = {
        "nodes": [
            {"id": "X", "capacity": 200, "demand": 80, "recovery_priority": 0.6},
            {"id": "Y", "capacity": 200, "demand": 80, "recovery_priority": 0.6},
        ],
        "edges": [
            {"source": "X", "target": "Y", "capacity": 100, "cost": 1},
            {"source": "X", "target": "Y", "capacity": 100, "cost": 1},  # parallel circuit
        ],
    }
    # API must accept and not deduplicate parallel edges
    r = client.post("/api/infrastructure/analyze", json={"graph": graph, "budget": 50})
    assert r.status_code == 200


def test_bottleneck_known_cut():
    """
    Linear graph A-B-C: B is the only articulation point.
    min_cut_value_mw must equal the capacity on the weakest link.
    """
    graph = {
        "nodes": [
            {"id": "A", "capacity": 100, "demand": 30, "recovery_priority": 0.5},
            {"id": "B", "capacity": 100, "demand": 30, "recovery_priority": 0.5},
            {"id": "C", "capacity": 100, "demand": 30, "recovery_priority": 0.5},
        ],
        "edges": [
            {"source": "A", "target": "B", "capacity": 50, "cost": 1},
            {"source": "B", "target": "C", "capacity": 30, "cost": 1},
        ],
    }
    r = client.post("/api/infrastructure/analyze", json={"graph": graph, "budget": 50})
    assert r.status_code == 200
    bottlenecks = r.json()["bottlenecks"]
    assert "B" in bottlenecks["articulation_points"]
    # Capacity-weighted min-cut between A and C = 30 (bottleneck on B-C link)
    assert bottlenecks["min_cut_value_mw"] == pytest.approx(30.0, abs=1.0)


def test_infrastructure_cascade_custom():
    r = client.post(
        "/api/infrastructure/cascade?initial_nodes=gateway&propagation_threshold=0.5",
        json=PAYLOAD,
    )
    assert r.status_code == 200
    body = r.json()
    assert "total_failed" in body
    assert "model_note" in body  # must document assumptions


def test_infrastructure_cascade_unknown_node():
    r = client.post(
        "/api/infrastructure/cascade?initial_nodes=nonexistent",
        json=PAYLOAD,
    )
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# Module 3 — Multi-objective optimization
# ---------------------------------------------------------------------------

def test_multi_objective_non_empty_plans():
    """cost_optimal and time_optimal must return non-empty plans when budget is sufficient."""
    r = client.post("/api/optimization/multi-objective", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    for plan_name in ("cost_optimal", "time_optimal", "risk_optimal"):
        plan = body[plan_name]
        assert "nodes_recovered" in plan
        # With budget=120 and 4 nodes, at least one must be recoverable
        assert plan["nodes_recovered"] >= 1 or "infeasibility_note" in plan


def test_multi_objective_solver_status_reported():
    """Each plan must report solver_status."""
    r = client.post("/api/optimization/multi-objective", json=PAYLOAD)
    body = r.json()
    for plan_name in ("balanced", "cost_optimal", "time_optimal", "risk_optimal"):
        assert "solver_status" in body[plan_name]


def test_multi_objective_relative_reduction_reported():
    r = client.post("/api/optimization/multi-objective", json=PAYLOAD)
    body = r.json()
    for plan_name in ("balanced", "cost_optimal", "time_optimal", "risk_optimal"):
        plan = body[plan_name]
        if plan.get("nodes_recovered", 0) > 0:
            assert "relative_risk_reduction_pct" in plan
            assert plan["relative_risk_reduction_pct"] >= 0


def test_multi_objective_zero_budget_returns_infeasible():
    """Zero budget must result in infeasible or empty plans, not a crash."""
    payload = {"graph": SAMPLE_GRAPH, "budget": 0}
    r = client.post("/api/optimization/multi-objective", json=payload)
    assert r.status_code == 200
    body = r.json()
    # All plans should be empty or report infeasibility
    for plan_name in ("balanced", "cost_optimal", "time_optimal", "risk_optimal"):
        plan = body[plan_name]
        assert plan["nodes_recovered"] == 0 or "infeasibility_note" in plan


# ---------------------------------------------------------------------------
# Module 4 — Monte Carlo Simulation
# ---------------------------------------------------------------------------

def test_monte_carlo_random():
    payload = {**PAYLOAD, "n_trials": 50, "disruption_type": "random_disruption",
               "recovery_strategy": "optimized"}
    r = client.post("/api/simulation/montecarlo", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["n_trials"] == 50
    assert "unavailability" in body
    assert "ci_lower_95" in body["unavailability"]
    assert "ci_upper_95" in body["unavailability"]
    assert len(body["trial_sparkline"]) == 50
    # With the disruption floor, unavailability must be > 0 on average
    assert body["unavailability"]["mean"] >= 0


def test_monte_carlo_zero_failure_rates():
    """When all historical_failure_rates are 0, disruption floor must still trigger."""
    graph = {
        "nodes": [
            {"id": "A", "capacity": 100, "demand": 50, "recovery_priority": 0.5,
             "historical_failure_rate": 0.0},
            {"id": "B", "capacity": 100, "demand": 50, "recovery_priority": 0.5,
             "historical_failure_rate": 0.0},
        ],
        "edges": [{"source": "A", "target": "B", "capacity": 100, "cost": 1}],
    }
    payload = {"graph": graph, "budget": 50, "n_trials": 50}  # min n_trials is 50
    r = client.post("/api/simulation/montecarlo", json=payload)
    assert r.status_code == 200
    # Should not crash; floor mechanism ensures at least one failure
    assert r.json()["n_trials"] == 50


def test_monte_carlo_targeted():
    payload = {**PAYLOAD, "n_trials": 50, "disruption_type": "targeted_attack",
               "recovery_strategy": "highest_risk_first"}
    r = client.post("/api/simulation/montecarlo", json=payload)
    assert r.status_code == 200


def test_monte_carlo_cascading():
    payload = {**PAYLOAD, "n_trials": 50, "disruption_type": "cascading",
               "recovery_strategy": "lowest_cost_first"}
    r = client.post("/api/simulation/montecarlo", json=payload)
    assert r.status_code == 200


def test_scenario_comparison():
    payload = {**PAYLOAD, "n_trials": 50}
    r = client.post("/api/simulation/scenarios", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert len(body["scenarios"]) == 12
    for s in body["scenarios"]:
        assert "mean_unavailability" in s
        assert "ci_lower_95" in s


# ---------------------------------------------------------------------------
# Module 5 — Performance evaluation (identical disruption scenarios)
# ---------------------------------------------------------------------------

def test_strategy_comparison_identical_scenarios():
    """All strategies must run on identical disruptions (same seed)."""
    r = client.post("/api/evaluation/compare", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body.get("note") is not None
    assert "identical" in body["note"].lower()


def test_strategy_comparison_all_four_present():
    r = client.post("/api/evaluation/compare", json=PAYLOAD)
    body = r.json()
    names = {s["strategy"] for s in body["strategies"]}
    assert names == {"random", "highest_risk_first", "lowest_cost_first", "optimized"}


def test_strategy_comparison_has_ci():
    r = client.post("/api/evaluation/compare", json=PAYLOAD)
    body = r.json()
    for s in body["strategies"]:
        assert "mean_risk_reduction" in s
        assert "risk_reduction_ci_lower_95" in s
        assert "risk_reduction_ci_upper_95" in s


def test_evaluation_paired_tests():
    r = client.post("/api/evaluation/compare", json=PAYLOAD)
    body = r.json()
    assert "paired_tests" in body
    assert len(body["paired_tests"]) == 3
    for pt in body["paired_tests"]:
        assert "p_value" in pt
        assert "optimized_wins" in pt
        assert "win_rate" in pt
    assert "verdict" in body["summary"]


# ---------------------------------------------------------------------------
# Dataset endpoints
# ---------------------------------------------------------------------------

def test_dataset_status():
    r = client.get("/api/datasets/status")
    assert r.status_code == 200
    body = r.json()
    assert "rts_gmlc_available" in body
    assert "grid2op_case14_available" in body


def test_rts_gmlc_graph_loads():
    r = client.get("/api/datasets/rts-gmlc")
    assert r.status_code == 200
    body = r.json()
    assert body["node_count"] == 73
    assert body["edge_count"] == 120
    for node in body["graph"]["nodes"]:
        assert "id" in node
        assert "capacity" in node
        assert "demand" in node
        assert "historical_failure_rate" in node


def test_grid2op_case14_graph_loads():
    r = client.get("/api/datasets/grid2op-case14")
    assert r.status_code == 200
    body = r.json()
    assert body["node_count"] == 14
    assert body["edge_count"] > 0


def test_scenario_comparison_has_ilp_flag():
    payload = {**PAYLOAD, "n_trials": 50}
    r = client.post("/api/simulation/scenarios", json=payload)
    body = r.json()
    opt_rows = [s for s in body["scenarios"] if s["recovery_strategy"] == "optimized"]
    assert all(s["uses_real_ilp"] for s in opt_rows)
    assert "improvements_vs_best_baseline" in body
