"""
Dataset Ingestion Pipeline
===========================
Loads and converts real-world network datasets into the internal graph format
used by all five analytical modules.

Supported datasets
------------------
1. RTS-GMLC  — 73-bus IEEE reliability test system (SourceData CSVs)
2. Grid2Op   — IEEE case-14 sandbox (pandapower JSON topology)

IMPORTANT — what is real vs. derived
--------------------------------------
RTS-GMLC provides directly measured generator statistics:
  - FOR  (Forced Outage Rate)        — real, from gen.csv
  - MTTR (Mean Time To Repair hours) — real, from gen.csv
  - MTTF (Mean Time To Failure hours)— real, from gen.csv
  - MW Inj, PMax                     — real operating injection and rated output

The following values are DERIVED or APPROXIMATED, not directly measured:
  - Bus-level utilization: MW Inj / PMax (generator-level, aggregated per bus)
  - avg_response_time_norm: MTTR / 200 (normalised, 200 h chosen as domain maximum)
  - error_rate_norm: FOR × 1.5 (proxy; no independent error-rate measurement exists)
  - recovery_priority: 0.5 × utilization + 0.5 × FOR (domain heuristic)
  - Failure labels in generate_rts_failure_scenarios(): Bernoulli draws with
    probability = FOR + 0.08 × utilization.  These are SCENARIO-SIMULATED labels,
    not observed historical outage events.  The prediction module must be described
    as "scenario-trained risk scoring", not "real-world failure prediction".
"""

from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_DATASET_ROOT = Path(__file__).resolve().parents[2] / "datasets"

RTS_GMLC_SOURCE = (
    _DATASET_ROOT
    / "RTS-GMLC-extracted"
    / "RTS-GMLC-master"
    / "RTS_Data"
    / "SourceData"
)

GRID2OP_GRID_JSON = (
    _DATASET_ROOT
    / "Grid2Op-extracted"
    / "grid2op-datasets-master"
    / "updates"
    / "l2rpn_case14_sandbox_grid.json"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# RTS-GMLC loader
# ---------------------------------------------------------------------------

def load_rts_gmlc() -> dict:
    """
    Parse the RTS-GMLC SourceData CSVs and return a graph-ready dict.

    Node = bus. Per-bus demand is summed from bus.csv MW Load.
    Capacity is approximated as sum of generator PMax at that bus.
    Failure rate and MTTR come from gen.csv (FOR, MTTR Hr) aggregated per bus.

    Edge = transmission branch from branch.csv.
    Edge capacity = Cont Rating (continuous thermal limit in MW).
    Edge cost = reactance X (proxy for electrical distance / routing cost).
    """
    if not RTS_GMLC_SOURCE.exists():
        raise FileNotFoundError(
            f"RTS-GMLC SourceData not found at {RTS_GMLC_SOURCE}."
        )

    buses = _load_csv(RTS_GMLC_SOURCE / "bus.csv")
    branches = _load_csv(RTS_GMLC_SOURCE / "branch.csv")
    gens = _load_csv(RTS_GMLC_SOURCE / "gen.csv")

    bus_gen_map: dict[str, list[dict]] = {}
    for g in gens:
        bid = str(g["Bus ID"]).strip()
        bus_gen_map.setdefault(bid, []).append(g)

    nodes = []
    for bus in buses:
        bus_id = str(bus["Bus ID"]).strip()
        bus_name = str(bus["Bus Name"]).strip()
        demand = _safe_float(bus.get("MW Load", 0))

        gens_at_bus = bus_gen_map.get(bus_id, [])
        capacity = sum(_safe_float(g.get("PMax MW", 0)) for g in gens_at_bus)
        if capacity <= 0:
            capacity = max(demand * 1.2, 1.0)

        # Real values from gen.csv
        for_values = [
            _safe_float(g.get("FOR", 0)) for g in gens_at_bus
            if _safe_float(g.get("FOR", 0)) > 0
        ]
        historical_failure_rate = float(np.mean(for_values)) if for_values else 0.05

        mttr_values = [
            _safe_float(g.get("MTTR Hr", 0)) for g in gens_at_bus
            if _safe_float(g.get("MTTR Hr", 0)) > 0
        ]
        mean_mttr = float(np.mean(mttr_values)) if mttr_values else 50.0
        recovery_time = mean_mttr

        utilization = demand / capacity if capacity > 0 else 1.0
        # DERIVED values — clearly labelled
        recovery_priority = round(min(1.0, 0.5 * utilization + 0.5 * historical_failure_rate), 4)
        avg_response_time_norm = round(min(1.0, mean_mttr / 200.0), 4)   # derived
        error_rate_norm = round(min(1.0, historical_failure_rate * 2), 4)  # derived proxy

        nodes.append({
            "id": f"bus_{bus_id}",
            "label": bus_name,
            "capacity": round(capacity, 2),
            "demand": round(demand, 2),
            "recovery_priority": recovery_priority,
            "recovery_time": round(recovery_time, 2),
            "resource_units": max(1.0, len(gens_at_bus) * 0.5),
            # Real FROM dataset
            "historical_failure_rate": round(historical_failure_rate, 4),
            "mttr_hr": round(mean_mttr, 2),
            # Derived / normalised
            "avg_response_time_norm": avg_response_time_norm,
            "error_rate_norm": error_rate_norm,
            # Display metadata
            "bus_type": bus.get("Bus Type", "").strip(),
            "base_kv": _safe_float(bus.get("BaseKV", 138)),
            "zone": bus.get("Zone", "").strip(),
            "lat": _safe_float(bus.get("lat", 0)),
            "lng": _safe_float(bus.get("lng", 0)),
        })

    edges = []
    bus_ids_in_nodes = {n["id"] for n in nodes}
    for branch in branches:
        from_bus = f"bus_{str(branch['From Bus']).strip()}"
        to_bus = f"bus_{str(branch['To Bus']).strip()}"
        if from_bus not in bus_ids_in_nodes or to_bus not in bus_ids_in_nodes:
            continue

        cont_rating = _safe_float(branch.get("Cont Rating", 100))
        reactance = _safe_float(branch.get("X", 0.1))
        perm_out_rate = _safe_float(branch.get("Perm OutRate", 0))
        duration = _safe_float(branch.get("Duration", 0))

        edges.append({
            "source": from_bus,
            "target": to_bus,
            "capacity": round(cont_rating, 2),
            "cost": round(max(0.001, reactance), 4),
            "perm_outage_rate": round(perm_out_rate, 4),
            "avg_repair_duration": round(duration, 2),
            "uid": branch.get("UID", "").strip(),
        })

    return {
        "nodes": nodes,
        "edges": edges,
        "metadata": {
            "source": "RTS-GMLC",
            "bus_count": len(buses),
            "branch_count": len(branches),
            "generator_count": len(gens),
            "total_demand_mw": round(sum(_safe_float(b.get("MW Load", 0)) for b in buses), 2),
            "total_capacity_mw": round(sum(n["capacity"] for n in nodes), 2),
            "buses": buses,
            "branches": branches,
            "generators": gens,
            "bus_generator_map": bus_gen_map,
        },
    }


# ---------------------------------------------------------------------------
# Grid2Op / case-14 loader
# ---------------------------------------------------------------------------

def load_grid2op_case14() -> dict:
    """
    Parse the l2rpn_case14_sandbox pandapower JSON topology.
    """
    if not GRID2OP_GRID_JSON.exists():
        raise FileNotFoundError(f"Grid2Op grid JSON not found at {GRID2OP_GRID_JSON}.")

    with open(GRID2OP_GRID_JSON, encoding="utf-8") as f:
        raw = json.load(f)

    obj = raw.get("_object", {})

    def _parse_df(key: str) -> list[dict]:
        entry = obj.get(key, {})
        if not entry:
            return []
        inner = entry.get("_object", "{}")
        try:
            df_json = json.loads(inner)
        except (json.JSONDecodeError, TypeError):
            return []
        columns = df_json.get("columns", [])
        data = df_json.get("data", [])
        return [dict(zip(columns, row)) for row in data]

    buses = _parse_df("bus")
    lines = _parse_df("line")
    loads = _parse_df("load")
    gens = _parse_df("gen")

    bus_demand: dict[int, float] = {}
    for load in loads:
        bus_idx = int(load.get("bus", 0))
        bus_demand[bus_idx] = bus_demand.get(bus_idx, 0.0) + _safe_float(load.get("p_mw", 0))

    bus_capacity: dict[int, float] = {}
    for gen in gens:
        bus_idx = int(gen.get("bus", 0))
        bus_capacity[bus_idx] = bus_capacity.get(bus_idx, 0.0) + _safe_float(gen.get("max_p_mw", 0))

    nodes = []
    bus_ids = set()
    for idx, bus in enumerate(buses):
        bus_name = str(bus.get("name", idx))
        demand = bus_demand.get(idx, 0.0)
        capacity = bus_capacity.get(idx, 0.0)
        if capacity <= 0:
            capacity = max(demand * 1.2, 10.0)
        utilization = demand / capacity if capacity > 0 else 0.5
        # Case-14 has no explicit FOR — these are entirely DERIVED
        historical_failure_rate = round(min(1.0, 0.03 + 0.12 * utilization), 4)
        recovery_priority = round(min(1.0, 0.4 * utilization + 0.3 * historical_failure_rate + 0.3), 4)

        node_id = f"bus_{idx}"
        bus_ids.add(node_id)
        nodes.append({
            "id": node_id,
            "label": f"Bus {bus_name}",
            "capacity": round(capacity, 2),
            "demand": round(demand, 2),
            "recovery_priority": recovery_priority,
            "recovery_time": round(20.0 + 30.0 * utilization, 2),
            "resource_units": 1.0,
            "historical_failure_rate": historical_failure_rate,
            "avg_response_time_norm": round(min(1.0, 0.2 + 0.4 * utilization), 4),
            "error_rate_norm": round(min(1.0, 0.05 + 0.1 * utilization), 4),
            "vn_kv": _safe_float(bus.get("vn_kv", 138)),
            "in_service": bool(bus.get("in_service", True)),
        })

    edges = []
    for line in lines:
        from_bus = f"bus_{int(line.get('from_bus', 0))}"
        to_bus = f"bus_{int(line.get('to_bus', 0))}"
        if from_bus not in bus_ids or to_bus not in bus_ids:
            continue

        max_i_ka = _safe_float(line.get("max_i_ka", 0.1))
        vn_kv = _safe_float(buses[int(line.get("from_bus", 0))].get("vn_kv", 138)) if buses else 138.0
        capacity_mva = round(max_i_ka * vn_kv * 1.732, 2)

        x_ohm_per_km = _safe_float(line.get("x_ohm_per_km", 1.0))
        length_km = _safe_float(line.get("length_km", 1.0))
        cost = round(max(0.001, x_ohm_per_km * length_km), 4)

        edges.append({
            "source": from_bus,
            "target": to_bus,
            "capacity": capacity_mva,
            "cost": cost,
        })

    return {
        "nodes": nodes,
        "edges": edges,
        "metadata": {
            "source": "Grid2Op-case14",
            "bus_count": len(buses),
            "line_count": len(lines),
            "total_demand_mw": round(sum(n["demand"] for n in nodes), 2),
            "total_capacity_mw": round(sum(n["capacity"] for n in nodes), 2),
        },
    }


# ---------------------------------------------------------------------------
# Scenario-based training data generator
# ---------------------------------------------------------------------------

def generate_rts_failure_scenarios(
    n_scenarios: int = 200,
    seed: int = 42,
) -> list[dict]:
    """
    Generate scenario-simulated failure observations from RTS-GMLC generator statistics.

    IMPORTANT: These are NOT observed historical failure events.
    Labels are Bernoulli draws with probability = FOR + 0.08 × utilization.
    FOR and MTTR are real values from gen.csv; the labels are simulated.
    This module should be described as scenario-trained risk scoring.

    Each observation represents one simulated operating window per generator.
    Features use the same six names as predict_failures():
      utilization, betweenness_centrality, recovery_priority,
      historical_failure_rate, avg_response_time_norm, error_rate_norm

    betweenness_centrality is set to 0.0 at generation time (the graph is not
    known at this stage). It is overridden at prediction time from the live graph.
    """
    if not RTS_GMLC_SOURCE.exists():
        return []

    gens = _load_csv(RTS_GMLC_SOURCE / "gen.csv")
    rng = np.random.default_rng(seed)
    observations = []

    for gen in gens:
        # Real values from gen.csv
        for_rate = _safe_float(gen.get("FOR", 0.05))
        mttr = _safe_float(gen.get("MTTR Hr", 50.0))
        mttf = _safe_float(gen.get("MTTF Hr", 950.0))
        pmax = _safe_float(gen.get("PMax MW", 100.0))
        mw_inj = _safe_float(gen.get("MW Inj", pmax * 0.7))

        # Derived
        utilization = min(mw_inj / pmax if pmax > 0 else 0.7, 1.5)
        normalized_mttr = min(1.0, mttr / 200.0)
        recovery_priority = min(1.0, 0.5 * utilization + 0.5 * for_rate)

        n_gen_obs = max(1, n_scenarios // len(gens))
        for _ in range(n_gen_obs):
            # Jitter utilization to represent load variation across time windows
            util_obs = float(np.clip(utilization + rng.normal(0, 0.08), 0, 1.5))
            # Scenario label: FOR-driven Bernoulli, utilization amplifies probability
            effective_rate = min(1.0, for_rate + 0.08 * util_obs)
            failed = int(rng.random() < effective_rate)
            # Derived signal features with noise
            response_time = float(np.clip(normalized_mttr + rng.normal(0, 0.05), 0, 1))
            error_rate = float(np.clip(for_rate * 1.5 + rng.normal(0, 0.02), 0, 1))

            observations.append({
                # Six features — same names as predict_failures()
                "utilization": round(util_obs, 4),
                "betweenness_centrality": 0.0,   # placeholder; set at prediction time
                "recovery_priority": round(recovery_priority, 4),
                "historical_failure_rate": round(for_rate, 4),   # real FOR
                "avg_response_time_norm": round(response_time, 4),  # derived
                "error_rate_norm": round(error_rate, 4),             # derived
                # Label
                "failed": failed,
                # Metadata for grouping and reporting
                "generator_uid": gen.get("GEN UID", "").strip(),
                "bus_id": str(gen.get("Bus ID", "")).strip(),
                "mttr_hr": round(mttr, 2),    # real
                "mttf_hr": round(mttf, 2),    # real
                "pmax_mw": round(pmax, 2),    # real
            })

    return observations


# ---------------------------------------------------------------------------
# Dataset availability check
# ---------------------------------------------------------------------------

def dataset_status() -> dict:
    return {
        "rts_gmlc_available": RTS_GMLC_SOURCE.exists(),
        "grid2op_case14_available": GRID2OP_GRID_JSON.exists(),
        "rts_gmlc_path": str(RTS_GMLC_SOURCE),
        "grid2op_path": str(GRID2OP_GRID_JSON),
    }
