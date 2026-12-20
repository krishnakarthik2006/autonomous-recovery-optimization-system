"""
Dataset Ingestion Pipeline
===========================
Loads and converts real-world network datasets into the internal graph format
used by all five analytical modules.

Supported datasets
------------------
1. RTS-GMLC  — 73-bus IEEE reliability test system (SourceData CSVs)
2. Grid2Op   — IEEE case-14 sandbox (pandapower JSON topology)

Both loaders return a list of node dicts and a list of edge dicts that match
the Node / Edge Pydantic models in main.py and can be POSTed directly to any
/api/* endpoint.

The loaders also return rich metadata (failure rates, repair durations, outage
rates, thermal limits) that feeds Modules 1-5.
"""

from __future__ import annotations

import json
import os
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

    Returns
    -------
    {
      "nodes": [...],       # Node dicts
      "edges": [...],       # Edge dicts
      "metadata": {
          "buses": [...],   # Raw bus records
          "branches": [...],
          "generators": [...],
          "bus_generator_map": {bus_id: [gen records]},
      }
    }
    """
    if not RTS_GMLC_SOURCE.exists():
        raise FileNotFoundError(
            f"RTS-GMLC SourceData not found at {RTS_GMLC_SOURCE}. "
            "Run: Expand-Archive datasets/RTS-GMLC/RTS-GMLC-master.zip datasets/RTS-GMLC-extracted/"
        )

    buses = _load_csv(RTS_GMLC_SOURCE / "bus.csv")
    branches = _load_csv(RTS_GMLC_SOURCE / "branch.csv")
    gens = _load_csv(RTS_GMLC_SOURCE / "gen.csv")

    # Build bus → generators map
    bus_gen_map: dict[str, list[dict]] = {}
    for g in gens:
        bid = str(g["Bus ID"]).strip()
        bus_gen_map.setdefault(bid, []).append(g)

    nodes = []
    for bus in buses:
        bus_id = str(bus["Bus ID"]).strip()
        bus_name = str(bus["Bus Name"]).strip()

        # Demand: MW Load from bus.csv
        demand = _safe_float(bus.get("MW Load", 0))

        # Capacity: sum of PMax MW for all generators at this bus
        gens_at_bus = bus_gen_map.get(bus_id, [])
        capacity = sum(_safe_float(g.get("PMax MW", 0)) for g in gens_at_bus)
        # Buses with no generator still need capacity ≥ demand for valid utilization
        if capacity <= 0:
            capacity = max(demand * 1.2, 1.0)

        # Failure rate: mean FOR (Forced Outage Rate) across generators at this bus
        for_values = [
            _safe_float(g.get("FOR", 0)) for g in gens_at_bus
            if _safe_float(g.get("FOR", 0)) > 0
        ]
        historical_failure_rate = float(np.mean(for_values)) if for_values else 0.05

        # Recovery time: mean MTTR (Mean Time To Repair in hours), normalised to 0-1
        # over the observed range (0-200 hours)
        mttr_values = [
            _safe_float(g.get("MTTR Hr", 0)) for g in gens_at_bus
            if _safe_float(g.get("MTTR Hr", 0)) > 0
        ]
        mean_mttr = float(np.mean(mttr_values)) if mttr_values else 50.0
        recovery_time = mean_mttr  # keep in hours for the ILP

        # Recovery priority: higher for high-load, high-failure-rate buses
        utilization = demand / capacity if capacity > 0 else 1.0
        recovery_priority = round(min(1.0, 0.5 * utilization + 0.5 * historical_failure_rate), 4)

        # Perm outage rate from branch.csv is per branch; use FOR here as error_rate proxy
        error_rate_norm = round(min(1.0, historical_failure_rate * 2), 4)

        nodes.append({
            "id": f"bus_{bus_id}",
            "label": bus_name,
            "capacity": round(capacity, 2),
            "demand": round(demand, 2),
            "recovery_priority": recovery_priority,
            "recovery_time": round(recovery_time, 2),
            "resource_units": max(1.0, len(gens_at_bus) * 0.5),
            "historical_failure_rate": round(historical_failure_rate, 4),
            "avg_response_time_norm": round(min(1.0, mean_mttr / 200.0), 4),
            "error_rate_norm": error_rate_norm,
            # extra for display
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
            # extra metadata for simulation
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

    Node = bus.  Demand from res_load (power flow results) if available,
    otherwise from load table.  Capacity from gen table (max_p_mw).
    Edge = line. Capacity = max_i_ka × vn_kv × √3 (apparent power in MVA ≈ MW).
    Cost = line reactance x_ohm_per_km × length_km (proxy for electrical impedance).

    Returns the same dict shape as load_rts_gmlc().
    """
    if not GRID2OP_GRID_JSON.exists():
        raise FileNotFoundError(
            f"Grid2Op grid JSON not found at {GRID2OP_GRID_JSON}."
        )

    with open(GRID2OP_GRID_JSON, encoding="utf-8") as f:
        raw = json.load(f)

    obj = raw.get("_object", {})

    def _parse_df(key: str) -> list[dict]:
        """Extract a pandas DataFrame serialised as split-orient JSON."""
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

    # Map bus index → load demand
    bus_demand: dict[int, float] = {}
    for load in loads:
        bus_idx = int(load.get("bus", 0))
        bus_demand[bus_idx] = bus_demand.get(bus_idx, 0.0) + _safe_float(load.get("p_mw", 0))

    # Map bus index → generation capacity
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
        # Case-14 has no explicit FOR data; derive from utilization proxy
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

        # Thermal capacity: I_max × V_n × √3 (approximate MVA rating)
        max_i_ka = _safe_float(line.get("max_i_ka", 0.1))
        vn_kv = _safe_float(buses[int(line.get("from_bus", 0))].get("vn_kv", 138)) if buses else 138.0
        capacity_mva = round(max_i_ka * vn_kv * 1.732, 2)

        # Cost: total reactance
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
# Failure scenario generator (from RTS-GMLC FOR / MTTR data)
# ---------------------------------------------------------------------------

def generate_rts_failure_scenarios(
    n_scenarios: int = 200,
    scenario_hours: int = 8760,
    seed: int = 42,
) -> list[dict]:
    """
    Generate labelled failure observations from RTS-GMLC generator statistics.

    Each observation represents one generator-hour window:
      - FOR (forced outage rate) drives failure probability
      - MTTR determines how long it stays failed
      - Utilization is derived from MW Inj / PMax

    Returns a list of observation dicts with keys:
      utilization, betweenness_centrality (placeholder 0), recovery_priority,
      historical_failure_rate, avg_response_time_norm, error_rate_norm,
      failed (binary label)

    These observations are used to train Module 1 on real failure statistics
    rather than purely synthetic data.
    """
    if not RTS_GMLC_SOURCE.exists():
        return []

    gens = _load_csv(RTS_GMLC_SOURCE / "gen.csv")
    rng = np.random.default_rng(seed)
    observations = []

    for gen in gens:
        for_rate = _safe_float(gen.get("FOR", 0.05))
        mttr = _safe_float(gen.get("MTTR Hr", 50.0))
        mttf = _safe_float(gen.get("MTTF Hr", 950.0))
        pmax = _safe_float(gen.get("PMax MW", 100.0))
        pmin = _safe_float(gen.get("PMin MW", 0.0))
        mw_inj = _safe_float(gen.get("MW Inj", pmax * 0.7))

        utilization = mw_inj / pmax if pmax > 0 else 0.7
        utilization = min(float(utilization), 1.5)
        normalized_mttr = min(1.0, mttr / 200.0)
        recovery_priority = min(1.0, 0.5 * utilization + 0.5 * for_rate)

        # Simulate n_scenarios windows for this generator
        n_gen_obs = max(1, n_scenarios // len(gens))
        for _ in range(n_gen_obs):
            # Jitter utilization to represent load variation
            util_obs = float(np.clip(utilization + rng.normal(0, 0.08), 0, 1.5))
            # Failure label: Bernoulli draw with FOR as probability
            # Boost signal: high utilization increases failure probability
            effective_rate = min(1.0, for_rate + 0.08 * util_obs)
            failed = int(rng.random() < effective_rate)
            # Additional signal noise
            response_time = float(np.clip(normalized_mttr + rng.normal(0, 0.05), 0, 1))
            error_rate = float(np.clip(for_rate * 1.5 + rng.normal(0, 0.02), 0, 1))

            observations.append({
                "utilization": round(util_obs, 4),
                "betweenness_centrality": 0.0,  # filled in by Module 2
                "recovery_priority": round(recovery_priority, 4),
                "historical_failure_rate": round(for_rate, 4),
                "avg_response_time_norm": round(response_time, 4),
                "error_rate_norm": round(error_rate, 4),
                "failed": failed,
                "generator_uid": gen.get("GEN UID", "").strip(),
                "bus_id": str(gen.get("Bus ID", "")).strip(),
                "mttr_hr": round(mttr, 2),
                "mttf_hr": round(mttf, 2),
                "pmax_mw": round(pmax, 2),
            })

    return observations


# ---------------------------------------------------------------------------
# Convenience: check dataset availability
# ---------------------------------------------------------------------------

def dataset_status() -> dict:
    return {
        "rts_gmlc_available": RTS_GMLC_SOURCE.exists(),
        "grid2op_case14_available": GRID2OP_GRID_JSON.exists(),
        "rts_gmlc_path": str(RTS_GMLC_SOURCE),
        "grid2op_path": str(GRID2OP_GRID_JSON),
    }
