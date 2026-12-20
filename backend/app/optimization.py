"""
Multi-Objective Recovery Optimization Module
=============================================
Extends the original single-objective PuLP plan with three competing objectives:
  1. Minimize total recovery cost
  2. Minimize total recovery time
  3. Maximize risk reduction (risk × recovery_priority)

The Pareto-optimal front is approximated via a weighted-sum scalarisation
sweep (epsilon-constraint would require a MILP solver with multi-obj support).
The result includes:
  - The recommended balanced plan (equal weights)
  - The cost-optimal plan
  - The time-optimal plan
  - The risk-optimal plan
  - The full Pareto sweep results
"""

from __future__ import annotations

import pulp
import numpy as np


# ---------------------------------------------------------------------------
# Core solver
# ---------------------------------------------------------------------------

def _solve_weighted(
    nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
    w_cost: float,
    w_time: float,
    w_risk: float,
) -> dict:
    """
    Solve a single weighted-sum ILP.

    Node dict fields used:
      id, demand, recovery_priority
      (optional) recovery_time — defaults to max(1, demand * 0.5)
      (optional) resource_units — additional resource constraint units, defaults to 1

    Returns the selection dict and objective component values.
    """
    if not nodes:
        return {"selected": [], "total_cost": 0, "total_time": 0, "risk_reduction": 0}

    prob = pulp.LpProblem("multi_obj_recovery", pulp.LpMinimize)

    x = {
        node["id"]: pulp.LpVariable(f"x_{i}", cat="Binary")
        for i, node in enumerate(nodes)
    }

    costs = {n["id"]: max(1.0, n.get("demand", 1.0)) for n in nodes}
    times = {n["id"]: n.get("recovery_time", max(1.0, n.get("demand", 1.0) * 0.5)) for n in nodes}
    risk_benefits = {
        n["id"]: risk_scores.get(n["id"], 0.0) * 100 * n.get("recovery_priority", 0.5)
        for n in nodes
    }

    max_cost = max(costs.values()) or 1
    max_time = max(times.values()) or 1
    max_risk = max(risk_benefits.values()) or 1

    # Normalise and form weighted objective (minimisation)
    prob += pulp.lpSum(
        x[n["id"]] * (
            w_cost * costs[n["id"]] / max_cost
            + w_time * times[n["id"]] / max_time
            - w_risk * risk_benefits[n["id"]] / max_risk  # negative = maximise
        )
        for n in nodes
    )

    # Budget constraint (cost-based)
    prob += pulp.lpSum(x[n["id"]] * costs[n["id"]] for n in nodes) <= budget

    # Resource constraint: total resource_units <= 1.5 × number of nodes
    # (ensures the plan doesn't exceed available recovery crews)
    resource_cap = 1.5 * len(nodes)
    prob += pulp.lpSum(
        x[n["id"]] * n.get("resource_units", 1.0) for n in nodes
    ) <= resource_cap

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    selected = [n for n in nodes if pulp.value(x[n["id"]]) is not None and pulp.value(x[n["id"]]) > 0.5]
    total_cost = sum(costs[n["id"]] for n in selected)
    total_time = max((times[n["id"]] for n in selected), default=0)  # critical path = max
    risk_reduction = sum(risk_benefits[n["id"]] for n in selected)

    return {
        "selected": [
            {
                "node": n["id"],
                "cost": round(costs[n["id"]], 2),
                "time": round(times[n["id"]], 2),
                "risk_benefit": round(risk_benefits[n["id"]], 3),
                "risk": round(risk_scores.get(n["id"], 0.0), 3),
                "priority": round(n.get("recovery_priority", 0.5), 3),
            }
            for n in selected
        ],
        "total_cost": round(total_cost, 2),
        "total_time": round(total_time, 2),
        "risk_reduction": round(risk_reduction, 3),
        "nodes_recovered": len(selected),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def multi_objective_optimize(
    nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
    pareto_steps: int = 9,
) -> dict:
    """
    Run multi-objective optimisation and return several named plans
    plus a Pareto sweep.

    ``pareto_steps`` controls how many weight combinations are tried.
    """
    if not nodes:
        empty = {"selected": [], "total_cost": 0, "total_time": 0, "risk_reduction": 0, "nodes_recovered": 0}
        return {
            "balanced": empty,
            "cost_optimal": empty,
            "time_optimal": empty,
            "risk_optimal": empty,
            "pareto_front": [],
        }

    balanced = _solve_weighted(nodes, risk_scores, budget, 0.33, 0.33, 0.34)
    cost_opt = _solve_weighted(nodes, risk_scores, budget, 1.0, 0.0, 0.0)
    time_opt = _solve_weighted(nodes, risk_scores, budget, 0.0, 1.0, 0.0)
    risk_opt = _solve_weighted(nodes, risk_scores, budget, 0.0, 0.0, 1.0)

    # Pareto sweep: vary w_cost from 0 → 1, distribute rest between time and risk
    pareto: list[dict] = []
    steps = max(2, pareto_steps)
    for i in range(steps + 1):
        wc = i / steps
        wr = (1 - wc) * 0.5
        wt = (1 - wc) * 0.5
        result = _solve_weighted(nodes, risk_scores, budget, wc, wt, wr)
        pareto.append(
            {
                "weights": {"cost": round(wc, 2), "time": round(wt, 2), "risk": round(wr, 2)},
                "total_cost": result["total_cost"],
                "total_time": result["total_time"],
                "risk_reduction": result["risk_reduction"],
                "nodes_recovered": result["nodes_recovered"],
            }
        )

    return {
        "balanced": balanced,
        "cost_optimal": cost_opt,
        "time_optimal": time_opt,
        "risk_optimal": risk_opt,
        "pareto_front": pareto,
    }
