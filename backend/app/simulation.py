"""
What-if Simulation Module (Monte Carlo)
========================================
Runs Monte Carlo simulations of disruption and recovery scenarios.

Each trial:
  1. Randomly disrupts a subset of nodes according to their failure probabilities.
  2. Applies a recovery strategy (which nodes to recover, in what order).
  3. Measures residual unavailability and total demand-at-risk.

Scenarios:
  - random_disruption   : each node fails independently with probability = risk_score
  - targeted_attack     : top-k highest-risk nodes fail deterministically
  - cascading_scenario  : initial failures propagate via the graph topology
  - recovery_scenarios  : after disruption, compare recovery strategies
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

_RNG_SEED = 7


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

@dataclass
class _TrialResult:
    failed_nodes: list[str]
    recovered_nodes: list[str]
    demand_at_risk: float
    demand_recovered: float
    unavailability: float


def _propagate_cascading(
    G: nx.DiGraph,
    initially_failed: set[str],
    risk_scores: dict[str, float],
    threshold: float = 0.55,
    max_rounds: int = 8,
) -> set[str]:
    failed = set(initially_failed)
    for _ in range(max_rounds):
        new_failures: set[str] = set()
        for node in G.nodes:
            if node in failed:
                continue
            if any(pred in failed for pred in G.predecessors(node)):
                if risk_scores.get(node, 0.0) >= threshold:
                    new_failures.add(node)
        if not new_failures:
            break
        failed |= new_failures
    return failed


def _run_trial(
    nodes: list[dict],
    G: nx.DiGraph,
    risk_scores: dict[str, float],
    disruption_type: str,
    recovery_strategy: str,
    budget: float,
    rng: np.random.Generator,
    targeted_k: int = 2,
    cascading_threshold: float = 0.55,
) -> _TrialResult:
    demands = {n["id"]: n.get("demand", 0.0) for n in nodes}
    costs = {n["id"]: max(1.0, n.get("demand", 1.0)) for n in nodes}

    # --- Disruption phase ---
    if disruption_type == "targeted_attack":
        sorted_nodes = sorted(nodes, key=lambda n: risk_scores.get(n["id"], 0), reverse=True)
        failed: set[str] = {n["id"] for n in sorted_nodes[:targeted_k]}
    elif disruption_type == "cascading":
        # Seed from the single highest-risk node
        sorted_nodes = sorted(nodes, key=lambda n: risk_scores.get(n["id"], 0), reverse=True)
        seed = {sorted_nodes[0]["id"]} if sorted_nodes else set()
        failed = _propagate_cascading(G, seed, risk_scores, cascading_threshold)
    else:  # random_disruption (default)
        failed = {
            n["id"]
            for n in nodes
            if rng.random() < risk_scores.get(n["id"], 0.0)
        }

    total_demand = sum(demands.values())
    demand_at_risk = sum(demands[n] for n in failed)

    # --- Recovery phase ---
    recoverable = list(failed)
    if recovery_strategy == "highest_risk_first":
        recoverable.sort(key=lambda n: risk_scores.get(n, 0.0), reverse=True)
    elif recovery_strategy == "lowest_cost_first":
        recoverable.sort(key=lambda n: costs.get(n, 1.0))
    elif recovery_strategy == "random":
        random.shuffle(recoverable)
    # "optimized" = highest risk×priority (mirrors the ILP objective)
    elif recovery_strategy == "optimized":
        priority = {n["id"]: n.get("recovery_priority", 0.5) for n in nodes}
        recoverable.sort(
            key=lambda n: risk_scores.get(n, 0.0) * priority.get(n, 0.5),
            reverse=True,
        )

    spent = 0.0
    recovered: list[str] = []
    for node in recoverable:
        node_cost = costs.get(node, 1.0)
        if spent + node_cost <= budget:
            recovered.append(node)
            spent += node_cost

    demand_recovered = sum(demands.get(n, 0.0) for n in recovered)
    residual_at_risk = demand_at_risk - demand_recovered
    unavailability = residual_at_risk / total_demand if total_demand > 0 else 0.0

    return _TrialResult(
        failed_nodes=list(failed),
        recovered_nodes=recovered,
        demand_at_risk=demand_at_risk,
        demand_recovered=demand_recovered,
        unavailability=max(0.0, unavailability),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_monte_carlo(
    nodes: list[dict],
    G: nx.DiGraph,
    risk_scores: dict[str, float],
    budget: float,
    n_trials: int = 500,
    disruption_type: str = "random_disruption",
    recovery_strategy: str = "optimized",
) -> dict:
    """
    Run ``n_trials`` Monte Carlo trials and aggregate statistics.

    Returns per-percentile unavailability, mean demand-at-risk, recovery rate,
    and per-trial metadata for the first 50 trials (for a sparkline chart).
    """
    if not nodes:
        return {"error": "No nodes provided"}

    n_trials = max(50, min(n_trials, 2000))
    rng = np.random.default_rng(_RNG_SEED)

    results: list[_TrialResult] = []
    for _ in range(n_trials):
        trial = _run_trial(
            nodes, G, risk_scores, disruption_type, recovery_strategy, budget, rng
        )
        results.append(trial)

    unavailabilities = [r.unavailability for r in results]
    demands_at_risk = [r.demand_at_risk for r in results]
    n_failed = [len(r.failed_nodes) for r in results]
    n_recovered = [len(r.recovered_nodes) for r in results]

    return {
        "disruption_type": disruption_type,
        "recovery_strategy": recovery_strategy,
        "n_trials": n_trials,
        "unavailability": {
            "mean": round(float(np.mean(unavailabilities)), 4),
            "std": round(float(np.std(unavailabilities)), 4),
            "p5": round(float(np.percentile(unavailabilities, 5)), 4),
            "p50": round(float(np.percentile(unavailabilities, 50)), 4),
            "p95": round(float(np.percentile(unavailabilities, 95)), 4),
            "max": round(float(np.max(unavailabilities)), 4),
        },
        "demand_at_risk": {
            "mean": round(float(np.mean(demands_at_risk)), 2),
            "p50": round(float(np.percentile(demands_at_risk, 50)), 2),
            "p95": round(float(np.percentile(demands_at_risk, 95)), 2),
        },
        "nodes_failed": {
            "mean": round(float(np.mean(n_failed)), 2),
            "p50": float(np.percentile(n_failed, 50)),
            "max": int(np.max(n_failed)),
        },
        "nodes_recovered": {
            "mean": round(float(np.mean(n_recovered)), 2),
            "recovery_rate": round(
                float(np.mean(n_recovered)) / max(float(np.mean(n_failed)), 1), 4
            ),
        },
        "trial_sparkline": [
            {
                "trial": i,
                "unavailability": round(r.unavailability, 4),
                "failed": len(r.failed_nodes),
                "recovered": len(r.recovered_nodes),
            }
            for i, r in enumerate(results[:50])
        ],
    }


def run_scenario_comparison(
    nodes: list[dict],
    G: nx.DiGraph,
    risk_scores: dict[str, float],
    budget: float,
    n_trials: int = 500,
) -> dict:
    """
    Run all disruption types × all recovery strategies and return a comparison matrix.
    """
    disruption_types = ["random_disruption", "targeted_attack", "cascading"]
    recovery_strategies = ["random", "highest_risk_first", "lowest_cost_first", "optimized"]

    matrix: list[dict] = []
    for d_type in disruption_types:
        for r_strat in recovery_strategies:
            result = run_monte_carlo(
                nodes, G, risk_scores, budget, n_trials, d_type, r_strat
            )
            matrix.append(
                {
                    "disruption_type": d_type,
                    "recovery_strategy": r_strat,
                    "mean_unavailability": result["unavailability"]["mean"],
                    "p95_unavailability": result["unavailability"]["p95"],
                    "mean_recovery_rate": result["nodes_recovered"]["recovery_rate"],
                    "mean_nodes_failed": result["nodes_failed"]["mean"],
                }
            )
    return {"scenarios": matrix}
