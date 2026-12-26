"""
Performance Evaluation Module
================================
Key corrections from previous version
--------------------------------------
1. All four strategies run on IDENTICAL disruption scenarios — same set of
   failed nodes per trial, different recovery plans.  This makes the
   comparison paired and statistically valid.

2. The "optimized" strategy now calls the ACTUAL ILP solver, not a greedy
   sort.  The claimed advantage over baselines is therefore genuine.

3. Reports 95% bootstrap confidence intervals on mean risk reduction and
   efficiency for every strategy.

4. Explicitly reports trials where the optimized strategy LOSES to a baseline
   (ILP is not guaranteed to win when budgets are tight or the problem is
   degenerate).

5. Reports the paired t-test p-value (risk reduction per trial) so the
   improvement claim has statistical backing.
"""

from __future__ import annotations

import numpy as np
import pulp
from scipy import stats


# ---------------------------------------------------------------------------
# ILP solver (actual optimized plan — shared with simulation.py)
# ---------------------------------------------------------------------------

def _ilp_recovery(
    failed_node_ids: list[str],
    all_nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
) -> tuple[list[str], float]:
    """Return (selected_node_ids, budget_spent)."""
    if not failed_node_ids:
        return [], 0.0

    candidates = [n for n in all_nodes if n["id"] in set(failed_node_ids)]
    if not candidates:
        return [], 0.0

    costs = {n["id"]: max(1.0, n.get("demand", 1.0)) for n in candidates}
    priorities = {n["id"]: n.get("recovery_priority", 0.5) for n in candidates}
    resources = {n["id"]: n.get("resource_units", 1.0) for n in candidates}

    prob = pulp.LpProblem("eval_ilp", pulp.LpMaximize)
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
# Greedy baselines
# ---------------------------------------------------------------------------

def _greedy_recovery(
    failed_node_ids: list[str],
    all_nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
    ordering: str,
    rng: np.random.Generator | None = None,
) -> tuple[list[str], float]:
    candidates = [n for n in all_nodes if n["id"] in set(failed_node_ids)]
    costs = {n["id"]: max(1.0, n.get("demand", 1.0)) for n in candidates}

    ordered = list(candidates)
    if ordering == "highest_risk_first":
        ordered.sort(key=lambda n: risk_scores.get(n["id"], 0.0), reverse=True)
    elif ordering == "lowest_cost_first":
        ordered.sort(key=lambda n: costs[n["id"]])
    elif ordering == "random" and rng is not None:
        indices = rng.permutation(len(ordered))
        ordered = [ordered[i] for i in indices]

    selected, spent = [], 0.0
    for n in ordered:
        c = costs[n["id"]]
        if spent + c <= budget:
            selected.append(n["id"])
            spent += c

    return selected, spent


# ---------------------------------------------------------------------------
# Per-trial risk reduction
# ---------------------------------------------------------------------------

def _risk_reduction(selected_ids: list[str], all_nodes: list[dict], risk_scores: dict[str, float]) -> float:
    priorities = {n["id"]: n.get("recovery_priority", 0.5) for n in all_nodes}
    return sum(
        risk_scores.get(nid, 0.0) * 100 * priorities.get(nid, 0.5)
        for nid in selected_ids
    )


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

def _bootstrap_ci(values: np.ndarray, n_boot: int = 500, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(values)
    boot_means = [float(np.mean(values[rng.integers(0, n, size=n)])) for _ in range(n_boot)]
    return {
        "mean": round(float(np.mean(values)), 4),
        "ci_lower_95": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci_upper_95": round(float(np.percentile(boot_means, 97.5)), 4),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_strategies(
    nodes: list[dict],
    risk_scores: dict[str, float],
    budget: float,
    n_trials: int = 200,
    seed: int = 42,
) -> dict:
    """
    Run n_trials paired trials using the same disruption mechanism as Module 4:
    failure probability = historical_failure_rate (real FOR from RTS-GMLC) with
    a minimum-one-failure floor. This keeps Module 4 and Module 5 results on the
    same ground truth and directly comparable.

    Each trial:
      1. Samples the SAME set of failed nodes for all four strategies.
      2. Runs all four strategies independently on that disruption.
      3. Records risk reduction, cost, efficiency per strategy.

    Reports per-strategy 95% CI, paired t-tests, win/loss counts, and a
    statistical verdict.
    """
    if not nodes:
        return {"error": "No nodes provided"}

    rng = np.random.default_rng(seed)
    strategies = ["random", "highest_risk_first", "lowest_cost_first", "optimized"]
    per_trial: dict[str, list[float]] = {s: [] for s in strategies}
    cost_trial: dict[str, list[float]] = {s: [] for s in strategies}

    for trial_idx in range(n_trials):
        # Identical disruption for all strategies — minimum 1 failure guaranteed
        base_failed = [
            n["id"] for n in nodes
            if rng.random() < n.get("historical_failure_rate", 0.1)
        ]
        if not base_failed:
            rates = np.array([n.get("historical_failure_rate", 0.1) for n in nodes])
            if rates.sum() == 0:
                rates = np.ones(len(nodes))
            rates = rates / rates.sum()
            chosen = int(rng.choice(len(nodes), p=rates))
            base_failed = [nodes[chosen]["id"]]
        failed_ids = base_failed

        for strat in strategies:
            if strat == "optimized":
                selected, spent = _ilp_recovery(failed_ids, nodes, risk_scores, budget)
            else:
                # Pass a fresh deterministic sub-rng per strategy so random ordering
                # is reproducible but independent across strategies
                sub_rng = np.random.default_rng(seed + trial_idx * 100 + strategies.index(strat))
                selected, spent = _greedy_recovery(
                    failed_ids, nodes, risk_scores, budget, strat, sub_rng
                )
            per_trial[strat].append(_risk_reduction(selected, nodes, risk_scores))
            cost_trial[strat].append(spent)

    # Aggregate per-strategy stats
    strategy_results = []
    for strat in strategies:
        rr = np.array(per_trial[strat])
        cc = np.array(cost_trial[strat])
        efficiency = rr / np.maximum(cc, 1e-9)

        rr_ci = _bootstrap_ci(rr)
        eff_ci = _bootstrap_ci(efficiency)

        strategy_results.append({
            "strategy": strat,
            "uses_real_ilp": strat == "optimized",
            "mean_risk_reduction": rr_ci["mean"],
            "risk_reduction_ci_lower_95": rr_ci["ci_lower_95"],
            "risk_reduction_ci_upper_95": rr_ci["ci_upper_95"],
            "mean_efficiency": eff_ci["mean"],
            "efficiency_ci_lower_95": eff_ci["ci_lower_95"],
            "efficiency_ci_upper_95": eff_ci["ci_upper_95"],
            "mean_cost": round(float(np.mean(cc)), 2),
            "budget_utilization": round(float(np.mean(cc)) / budget, 4) if budget > 0 else 0.0,
            "rank_risk_reduction": None,
            "rank_efficiency": None,
        })

    # Rankings
    for rank, s in enumerate(sorted(strategy_results, key=lambda x: x["mean_risk_reduction"], reverse=True), 1):
        s["rank_risk_reduction"] = rank
    for rank, s in enumerate(sorted(strategy_results, key=lambda x: x["mean_efficiency"], reverse=True), 1):
        s["rank_efficiency"] = rank

    # Paired comparisons: optimized vs each baseline
    opt_rr = np.array(per_trial["optimized"])
    paired_tests: list[dict] = []
    optimized_wins_count: dict[str, int] = {}

    for strat in ["random", "highest_risk_first", "lowest_cost_first"]:
        base_rr = np.array(per_trial[strat])
        diff = opt_rr - base_rr

        # Paired t-test
        t_stat, p_val = stats.ttest_rel(opt_rr, base_rr)
        wins = int(np.sum(opt_rr > base_rr))
        losses = int(np.sum(opt_rr < base_rr))
        ties = n_trials - wins - losses

        optimized_wins_count[strat] = wins

        paired_tests.append({
            "baseline": strat,
            "mean_improvement": round(float(np.mean(diff)), 4),
            "improvement_ci_lower_95": round(float(np.percentile(
                [float(np.mean(diff[np.random.default_rng(i).integers(0, n_trials, n_trials)]))
                 for i in range(500)], 2.5)), 4),
            "improvement_ci_upper_95": round(float(np.percentile(
                [float(np.mean(diff[np.random.default_rng(i).integers(0, n_trials, n_trials)]))
                 for i in range(500)], 97.5)), 4),
            "t_statistic": round(float(t_stat), 4),
            "p_value": round(float(p_val), 6),
            "significant_at_0.05": bool(p_val < 0.05),
            "optimized_wins": wins,
            "optimized_losses": losses,
            "ties": ties,
            "win_rate": round(wins / n_trials, 4),
        })

    # Summary verdict
    opt_result = next(s for s in strategy_results if s["strategy"] == "optimized")
    all_significant = all(pt["significant_at_0.05"] for pt in paired_tests)
    opt_ranks_first_rr = opt_result["rank_risk_reduction"] == 1

    return {
        "n_trials": n_trials,
        "note": (
            "Paired comparison: all strategies ran on identical disruption scenarios. "
            "'optimized' uses the actual ILP solver."
        ),
        "strategies": strategy_results,
        "paired_tests": paired_tests,
        "summary": {
            "budget": budget,
            "total_nodes": len(nodes),
            "best_risk_reduction": min(strategy_results, key=lambda s: s["rank_risk_reduction"])["strategy"],
            "best_efficiency": min(strategy_results, key=lambda s: s["rank_efficiency"])["strategy"],
            "all_improvements_statistically_significant": all_significant,
            "optimized_ranks_first_in_risk_reduction": opt_ranks_first_rr,
            "verdict": (
                "ILP optimization delivers statistically significant improvement over all baselines."
                if all_significant and opt_ranks_first_rr
                else "ILP improvement is not statistically significant in all comparisons — "
                     "see paired_tests for details."
            ),
        },
    }
