"""
Multi-Objective Recovery Optimization Module
=============================================
Fix: cost-optimal and time-optimal plans previously could return empty results
because minimising cost/time alone with no risk constraint allows selecting
nothing (cost = 0, time = 0 is trivially optimal).

Each named plan now enforces a minimum risk-reduction target:
  - balanced, cost-optimal, time-optimal: min 30% of maximum possible risk reduction
  - risk-optimal: no floor needed (objective already maximises risk reduction)

Infeasible plans are reported explicitly instead of silently returning empty.

Objective definitions
---------------------
  cost-optimal : minimise total recovery cost
                 subject to: budget, resources, min_risk_floor
  time-optimal : minimise total recovery time (critical path = max completion time)
                 subject to: budget, resources, min_risk_floor
  balanced     : minimise weighted sum of norm(cost) + norm(time) - norm(risk)
  risk-optimal : maximise risk reduction
                 subject to: budget, resources

Risk reduction formula (consistent across all three modules):
  R_reduction = sum(risk[n] * priority[n] * 100  for n in selected)
  Relative improvement = (R_before - R_after) / R_before × 100
  where R_before = sum of all node risk scores × priority × 100
"""

from __future__ import annotations

import pulp
import numpy as np


# ---------------------------------------------------------------------------
# Shared single-objective ILP — used by simulation.py and evaluation.py
# ---------------------------------------------------------------------------

def solve_recovery_ilp(
    candidate_node_ids: list[str],
    all_nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
) -> tuple[list[str], float]:
    """
    Single-objective ILP shared by simulation.py and evaluation.py.

    Objective: maximise Σ x[n] × (risk[n] × 70 + priority[n] × 30)
    subject to: Σ x[n] × cost[n] ≤ budget
                Σ x[n] × resource_units[n] ≤ 1.5 × |candidates|

    Returns (selected_node_ids, total_cost_spent).

    This is intentionally simpler than _solve_plan() (no normalisation, no
    min-risk floor) because it is used in a trial loop where speed matters
    and the floor would change the problem across trials.
    """
    if not candidate_node_ids:
        return [], 0.0

    candidates = [n for n in all_nodes if n["id"] in set(candidate_node_ids)]
    if not candidates:
        return [], 0.0

    costs = {n["id"]: max(1.0, n.get("demand", 1.0)) for n in candidates}
    priorities = {n["id"]: n.get("recovery_priority", 0.5) for n in candidates}
    resources = {n["id"]: n.get("resource_units", 1.0) for n in candidates}

    prob = pulp.LpProblem("shared_ilp", pulp.LpMaximize)
    x = {n["id"]: pulp.LpVariable(f"x_{i}", cat="Binary") for i, n in enumerate(candidates)}

    prob += pulp.lpSum(
        x[n["id"]] * (risk_scores.get(n["id"], 0.0) * 70 + priorities[n["id"]] * 30)
        for n in candidates
    )
    prob += pulp.lpSum(x[n["id"]] * costs[n["id"]] for n in candidates) <= budget
    prob += pulp.lpSum(x[n["id"]] * resources[n["id"]] for n in candidates) <= 1.5 * len(candidates)

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    selected = [
        n["id"] for n in candidates
        if pulp.value(x[n["id"]]) is not None and pulp.value(x[n["id"]]) > 0.5
    ]
    spent = sum(costs[nid] for nid in selected)
    return selected, spent


# ---------------------------------------------------------------------------
# Internal solver
# ---------------------------------------------------------------------------

def _solve_plan(
    nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
    objective: str,          # "cost" | "time" | "balanced" | "risk"
    w_cost: float = 0.33,
    w_time: float = 0.33,
    w_risk: float = 0.34,
    min_risk_floor_pct: float = 0.30,
) -> dict:
    """
    Solve one recovery ILP.

    Parameters
    ----------
    objective:
        "cost"     — minimise cost, enforce min_risk_floor
        "time"     — minimise critical-path time, enforce min_risk_floor
        "balanced" — minimise weighted combination
        "risk"     — maximise risk reduction

    min_risk_floor_pct:
        Minimum fraction of total possible risk reduction that must be achieved.
        Prevents cost/time plans from returning empty selections.
    """
    if not nodes:
        return _empty_plan(objective, "no nodes")

    costs = {n["id"]: max(1.0, n.get("demand", 1.0)) for n in nodes}
    times = {n["id"]: max(1.0, n.get("recovery_time", n.get("demand", 1.0) * 0.5)) for n in nodes}
    risk_benefits = {
        n["id"]: risk_scores.get(n["id"], 0.0) * n.get("recovery_priority", 0.5) * 100
        for n in nodes
    }

    total_possible_risk = sum(risk_benefits.values())
    min_risk_required = min_risk_floor_pct * total_possible_risk

    max_cost = max(costs.values()) or 1.0
    max_time = max(times.values()) or 1.0
    max_risk = max(risk_benefits.values()) or 1.0

    prob = pulp.LpProblem(f"recovery_{objective}", pulp.LpMinimize)
    x = {n["id"]: pulp.LpVariable(f"x_{i}", cat="Binary") for i, n in enumerate(nodes)}

    # Objective
    if objective == "cost":
        prob += pulp.lpSum(x[n["id"]] * costs[n["id"]] for n in nodes)
    elif objective == "time":
        # Linearise max(times) using an auxiliary variable
        t_max = pulp.LpVariable("t_max", lowBound=0)
        for n in nodes:
            prob += t_max >= x[n["id"]] * times[n["id"]]
        prob += t_max
    elif objective == "risk":
        prob += -pulp.lpSum(x[n["id"]] * risk_benefits[n["id"]] for n in nodes)
    else:  # balanced
        prob += pulp.lpSum(
            x[n["id"]] * (
                w_cost * costs[n["id"]] / max_cost
                + w_time * times[n["id"]] / max_time
                - w_risk * risk_benefits[n["id"]] / max_risk
            )
            for n in nodes
        )

    # Budget constraint
    prob += pulp.lpSum(x[n["id"]] * costs[n["id"]] for n in nodes) <= budget

    # Resource constraint
    resource_cap = 1.5 * len(nodes)
    prob += pulp.lpSum(
        x[n["id"]] * n.get("resource_units", 1.0) for n in nodes
    ) <= resource_cap

    # Minimum risk-reduction floor (not applied to risk-optimal — already maximises)
    if objective in ("cost", "time", "balanced") and min_risk_required > 0:
        prob += pulp.lpSum(
            x[n["id"]] * risk_benefits[n["id"]] for n in nodes
        ) >= min_risk_required

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    status = pulp.LpStatus[prob.status]
    if prob.status not in (1,):  # 1 = Optimal
        # Retry without the risk floor if infeasible (e.g. budget too small)
        if objective in ("cost", "time") and min_risk_required > 0:
            return _solve_plan(
                nodes, risk_scores, budget, objective,
                w_cost, w_time, w_risk, min_risk_floor_pct=0.0
            ) | {"infeasibility_note": (
                f"Could not achieve {min_risk_floor_pct:.0%} risk-reduction floor "
                f"within budget {budget}. Returned best feasible plan without floor."
            )}
        return _empty_plan(objective, f"solver status: {status}")

    selected = [
        n for n in nodes
        if pulp.value(x[n["id"]]) is not None and pulp.value(x[n["id"]]) > 0.5
    ]
    total_cost = sum(costs[n["id"]] for n in selected)
    total_time = max((times[n["id"]] for n in selected), default=0.0)
    risk_reduction = sum(risk_benefits[n["id"]] for n in selected)

    # Relative risk reduction: fraction of total possible
    relative_reduction_pct = round(
        risk_reduction / total_possible_risk * 100 if total_possible_risk > 0 else 0.0, 2
    )

    return {
        "objective": objective,
        "solver_status": status,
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
        "relative_risk_reduction_pct": relative_reduction_pct,
        "nodes_recovered": len(selected),
        "budget_utilization": round(total_cost / budget, 4) if budget > 0 else 0.0,
    }


def _empty_plan(objective: str, reason: str) -> dict:
    return {
        "objective": objective,
        "solver_status": "infeasible",
        "infeasibility_note": reason,
        "selected": [],
        "total_cost": 0,
        "total_time": 0,
        "risk_reduction": 0,
        "relative_risk_reduction_pct": 0.0,
        "nodes_recovered": 0,
        "budget_utilization": 0.0,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def multi_objective_optimize(
    nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
    pareto_steps: int = 9,
    min_risk_floor_pct: float = 0.30,
) -> dict:
    """
    Run multi-objective optimisation and return four named plans plus a Pareto sweep.

    min_risk_floor_pct (default 0.30): cost and time plans must achieve at least
    this fraction of the total possible risk reduction. Prevents empty plans.
    """
    if not nodes:
        empty = _empty_plan("none", "no nodes")
        return {
            "balanced": empty, "cost_optimal": empty,
            "time_optimal": empty, "risk_optimal": empty,
            "pareto_front": [],
            "total_possible_risk_reduction": 0,
        }

    risk_benefits = {
        n["id"]: risk_scores.get(n["id"], 0.0) * n.get("recovery_priority", 0.5) * 100
        for n in nodes
    }
    total_possible = round(sum(risk_benefits.values()), 3)

    balanced   = _solve_plan(nodes, risk_scores, budget, "balanced",   0.33, 0.33, 0.34, min_risk_floor_pct)
    cost_opt   = _solve_plan(nodes, risk_scores, budget, "cost",       1.0,  0.0,  0.0,  min_risk_floor_pct)
    time_opt   = _solve_plan(nodes, risk_scores, budget, "time",       0.0,  1.0,  0.0,  min_risk_floor_pct)
    risk_opt   = _solve_plan(nodes, risk_scores, budget, "risk",       0.0,  0.0,  1.0,  0.0)

    # Pareto sweep: vary w_cost 0→1, split remainder between time and risk
    pareto: list[dict] = []
    steps = max(2, pareto_steps)
    for i in range(steps + 1):
        wc = i / steps
        wr = (1 - wc) * 0.5
        wt = (1 - wc) * 0.5
        result = _solve_plan(nodes, risk_scores, budget, "balanced", wc, wt, wr, min_risk_floor_pct)
        pareto.append({
            "weights": {"cost": round(wc, 2), "time": round(wt, 2), "risk": round(wr, 2)},
            "total_cost": result["total_cost"],
            "total_time": result["total_time"],
            "risk_reduction": result["risk_reduction"],
            "relative_risk_reduction_pct": result["relative_risk_reduction_pct"],
            "nodes_recovered": result["nodes_recovered"],
            "solver_status": result["solver_status"],
        })

    return {
        "balanced": balanced,
        "cost_optimal": cost_opt,
        "time_optimal": time_opt,
        "risk_optimal": risk_opt,
        "pareto_front": pareto,
        "total_possible_risk_reduction": total_possible,
        "min_risk_floor_pct": min_risk_floor_pct,
    }
