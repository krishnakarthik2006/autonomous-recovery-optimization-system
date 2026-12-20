"""
Performance Evaluation Module
==============================
Compares the optimized recovery strategy against three baselines:
  1. Random recovery selection
  2. Highest-risk-first (greedy)
  3. Lowest-cost-first (greedy)

Metrics compared:
  - Total risk reduction achieved
  - Total cost spent
  - Nodes recovered
  - Budget utilization
  - Recovery efficiency (risk reduction per unit cost)
  - Mean time-to-recover (MTR) relative score
"""

from __future__ import annotations

import numpy as np
import pulp


# ---------------------------------------------------------------------------
# Baseline strategies
# ---------------------------------------------------------------------------

def _baseline_random(
    nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    shuffled = list(nodes)
    rng.shuffle(shuffled)
    return _greedy_select(shuffled, risk_scores, budget, strategy="random")


def _baseline_highest_risk_first(
    nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
) -> dict:
    ordered = sorted(nodes, key=lambda n: risk_scores.get(n["id"], 0.0), reverse=True)
    return _greedy_select(ordered, risk_scores, budget, strategy="highest_risk_first")


def _baseline_lowest_cost_first(
    nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
) -> dict:
    costs = {n["id"]: max(1.0, n.get("demand", 1.0)) for n in nodes}
    ordered = sorted(nodes, key=lambda n: costs[n["id"]])
    return _greedy_select(ordered, risk_scores, budget, strategy="lowest_cost_first")


def _greedy_select(
    ordered_nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
    strategy: str,
) -> dict:
    costs = {n["id"]: max(1.0, n.get("demand", 1.0)) for n in ordered_nodes}
    times = {n["id"]: n.get("recovery_time", max(1.0, n.get("demand", 1.0) * 0.5)) for n in ordered_nodes}
    priorities = {n["id"]: n.get("recovery_priority", 0.5) for n in ordered_nodes}

    selected: list[dict] = []
    spent = 0.0
    for node in ordered_nodes:
        nid = node["id"]
        cost = costs[nid]
        if spent + cost <= budget:
            selected.append(node)
            spent += cost

    risk_red = sum(
        risk_scores.get(n["id"], 0.0) * 100 * priorities[n["id"]]
        for n in selected
    )
    total_time = max((times[n["id"]] for n in selected), default=0.0)

    return {
        "strategy": strategy,
        "selected_nodes": [n["id"] for n in selected],
        "nodes_recovered": len(selected),
        "total_cost": round(spent, 2),
        "budget_utilization": round(spent / budget, 4) if budget > 0 else 0.0,
        "risk_reduction": round(risk_red, 3),
        "total_time": round(total_time, 2),
        "efficiency": round(risk_red / spent, 4) if spent > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Optimized strategy (ILP — mirrors the balanced multi-objective plan)
# ---------------------------------------------------------------------------

def _optimized_strategy(
    nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
) -> dict:
    if not nodes:
        return {
            "strategy": "optimized",
            "selected_nodes": [],
            "nodes_recovered": 0,
            "total_cost": 0,
            "budget_utilization": 0,
            "risk_reduction": 0,
            "total_time": 0,
            "efficiency": 0,
        }

    costs = {n["id"]: max(1.0, n.get("demand", 1.0)) for n in nodes}
    times = {n["id"]: n.get("recovery_time", max(1.0, n.get("demand", 1.0) * 0.5)) for n in nodes}
    priorities = {n["id"]: n.get("recovery_priority", 0.5) for n in nodes}

    prob = pulp.LpProblem("eval_optimized", pulp.LpMaximize)
    x = {n["id"]: pulp.LpVariable(f"x_{i}", cat="Binary") for i, n in enumerate(nodes)}

    prob += pulp.lpSum(
        x[n["id"]] * (risk_scores.get(n["id"], 0.0) * 70 + priorities[n["id"]] * 30)
        for n in nodes
    )
    prob += pulp.lpSum(x[n["id"]] * costs[n["id"]] for n in nodes) <= budget
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    selected = [n for n in nodes if pulp.value(x[n["id"]]) is not None and pulp.value(x[n["id"]]) > 0.5]
    spent = sum(costs[n["id"]] for n in selected)
    risk_red = sum(
        risk_scores.get(n["id"], 0.0) * 100 * priorities[n["id"]]
        for n in selected
    )
    total_time = max((times[n["id"]] for n in selected), default=0.0)

    return {
        "strategy": "optimized",
        "selected_nodes": [n["id"] for n in selected],
        "nodes_recovered": len(selected),
        "total_cost": round(spent, 2),
        "budget_utilization": round(spent / budget, 4) if budget > 0 else 0.0,
        "risk_reduction": round(risk_red, 3),
        "total_time": round(total_time, 2),
        "efficiency": round(risk_red / spent, 4) if spent > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_strategies(
    nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
) -> dict:
    """
    Run all four strategies and return comparative metrics with rankings.
    """
    strategies = [
        _baseline_random(nodes, risk_scores, budget),
        _baseline_highest_risk_first(nodes, risk_scores, budget),
        _baseline_lowest_cost_first(nodes, risk_scores, budget),
        _optimized_strategy(nodes, risk_scores, budget),
    ]

    # Rank by risk_reduction (descending) and efficiency (descending)
    for s in strategies:
        s["rank_risk_reduction"] = None
        s["rank_efficiency"] = None

    sorted_by_risk = sorted(strategies, key=lambda s: s["risk_reduction"], reverse=True)
    sorted_by_eff = sorted(strategies, key=lambda s: s["efficiency"], reverse=True)
    for rank, s in enumerate(sorted_by_risk, 1):
        s["rank_risk_reduction"] = rank
    for rank, s in enumerate(sorted_by_eff, 1):
        s["rank_efficiency"] = rank

    optimized = next(s for s in strategies if s["strategy"] == "optimized")
    baselines = [s for s in strategies if s["strategy"] != "optimized"]

    # Improvement over best baseline
    best_baseline_risk = max(b["risk_reduction"] for b in baselines) if baselines else 0
    best_baseline_eff = max(b["efficiency"] for b in baselines) if baselines else 0

    improvement = {
        "risk_reduction_vs_best_baseline": round(
            optimized["risk_reduction"] - best_baseline_risk, 3
        ),
        "efficiency_vs_best_baseline": round(
            optimized["efficiency"] - best_baseline_eff, 4
        ),
        "risk_reduction_pct_improvement": round(
            (optimized["risk_reduction"] - best_baseline_risk) / max(best_baseline_risk, 1e-9) * 100,
            2,
        ),
    }

    return {
        "strategies": strategies,
        "improvement_over_baselines": improvement,
        "summary": {
            "best_risk_reduction": sorted_by_risk[0]["strategy"],
            "best_efficiency": sorted_by_eff[0]["strategy"],
            "budget": budget,
            "total_nodes": len(nodes),
        },
    }
