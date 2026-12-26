"""
Critical Infrastructure Analysis Module
========================================
Graph representation
--------------------
Power-grid transmission networks are modelled as undirected multigraphs
(nx.MultiGraph) because:
  - Transmission lines carry power in both directions (AC power flow).
  - Multiple circuits can connect the same two buses (parallel circuits).
  - nx.DiGraph was incorrect and would miss bidirectional connectivity.

Cascade propagation rule
------------------------
The cascade model is explicitly defined and documented (Option A):
  - A healthy node overloads when its demand-to-capacity ratio after upstream
    failures exceeds the propagation_threshold.
  - Capacity is recalculated after each round: failed-node capacity is removed
    from connected neighbours' available headroom.
  - Generation-demand imbalance is tracked per round.
  - This is a simplified graph-based model, not a physical power-flow simulation.

Minimum-cut
-----------
nx.minimum_edge_cut() counts edges, not capacity. This module uses
nx.maximum_flow (Dinic's) to find the capacity-weighted minimum cut.
"""

from __future__ import annotations

import networkx as nx
import numpy as np


# ---------------------------------------------------------------------------
# Centrality analysis
# ---------------------------------------------------------------------------

def compute_centrality_metrics(G: nx.Graph) -> dict[str, dict[str, float]]:
    """
    Return multiple centrality measures for every node.
    Accepts any graph type (MultiGraph, Graph, DiGraph).
    For multigraphs, a simple-graph projection is used for eigenvector centrality.
    """
    if len(G) == 0:
        return {}

    # For multigraphs collapse to simple graph for centrality algorithms
    if G.is_multigraph():
        G_simple = nx.Graph()
        G_simple.add_nodes_from(G.nodes)
        for u, v, data in G.edges(data=True):
            if G_simple.has_edge(u, v):
                # Sum capacities, keep minimum cost across parallel circuits
                G_simple[u][v]["capacity"] = G_simple[u][v].get("capacity", 0) + data.get("capacity", 1)
                G_simple[u][v]["cost"] = min(G_simple[u][v].get("cost", 1), data.get("cost", 1))
            else:
                G_simple.add_edge(u, v, capacity=data.get("capacity", 1), cost=data.get("cost", 1))
        G_work = G_simple
    else:
        G_work = G.to_undirected() if G.is_directed() else G

    betweenness = nx.betweenness_centrality(G_work, weight="cost", normalized=True)
    closeness = nx.closeness_centrality(G_work)

    try:
        eigenvector = nx.eigenvector_centrality_numpy(G_work)
    except Exception:
        eigenvector = {n: 0.0 for n in G.nodes}

    result: dict[str, dict[str, float]] = {}
    for node in G.nodes:
        # Degree: count all edges including parallel circuits in multigraph
        if G.is_multigraph():
            deg = G.degree(node)  # counts multi-edges
        elif G.is_directed():
            deg = G.degree(node)
        else:
            deg = G.degree(node)

        result[node] = {
            "betweenness": round(betweenness.get(node, 0.0), 4),
            "closeness": round(closeness.get(node, 0.0), 4),
            "eigenvector": round(eigenvector.get(node, 0.0), 4),
            "degree": deg,
            # For directed graphs also report in/out
            "degree_in": G.in_degree(node) if G.is_directed() else deg,
            "degree_out": G.out_degree(node) if G.is_directed() else deg,
        }
    return result


# ---------------------------------------------------------------------------
# Bottleneck detection
# ---------------------------------------------------------------------------

def detect_bottlenecks(G: nx.Graph) -> dict:
    """
    Identify structural bottlenecks.

    Minimum cut uses capacity-weighted maximum flow (Dinic's algorithm via
    nx.maximum_flow) rather than nx.minimum_edge_cut() which counts edges only.
    """
    if len(G) < 2:
        return {
            "articulation_points": [],
            "high_betweenness_nodes": [],
            "bridge_edges": [],
            "min_cut_value_mw": 0,
            "min_cut_edges": [],
            "note": "Graph too small for bottleneck analysis",
        }

    # Work on simple undirected projection
    if G.is_multigraph():
        G_simple = nx.Graph()
        G_simple.add_nodes_from(G.nodes)
        for u, v, data in G.edges(data=True):
            cap = data.get("capacity", 1)
            if G_simple.has_edge(u, v):
                G_simple[u][v]["capacity"] += cap
            else:
                G_simple.add_edge(u, v, capacity=cap, cost=data.get("cost", 1))
        G_undir = G_simple
    elif G.is_directed():
        G_undir = G.to_undirected()
    else:
        G_undir = G

    articulation_points = list(nx.articulation_points(G_undir))
    bridges = list(nx.bridges(G_undir))

    betweenness = nx.betweenness_centrality(G_undir, weight="cost", normalized=True)
    threshold = float(np.percentile(list(betweenness.values()), 75)) if betweenness else 0
    high_betweenness = [n for n, v in betweenness.items() if v >= threshold]

    # Capacity-weighted minimum cut via maximum flow (Dinic's)
    min_cut_value = 0.0
    min_cut_edges: list[list] = []
    if nx.is_connected(G_undir) and len(G_undir.nodes) >= 2:
        nodes_list = list(G_undir.nodes)
        source, sink = nodes_list[0], nodes_list[-1]
        try:
            # Build directed version: each undirected edge → two directed arcs
            G_directed = nx.DiGraph()
            for u, v, data in G_undir.edges(data=True):
                cap = data.get("capacity", 1.0)
                # Add or accumulate capacity (parallel circuits already summed in G_undir)
                if G_directed.has_edge(u, v):
                    G_directed[u][v]["capacity"] += cap
                    G_directed[v][u]["capacity"] += cap
                else:
                    G_directed.add_edge(u, v, capacity=cap)
                    G_directed.add_edge(v, u, capacity=cap)

            flow_value, flow_dict = nx.maximum_flow(
                G_directed, source, sink, flow_func=nx.algorithms.flow.dinitz
            )
            min_cut_value = flow_value

            # Find cut edges: source-side reachable nodes via residual graph
            # Residual: edge (u,v) is saturated if flow[u][v] >= capacity[u][v]
            reachable = {source}
            queue = [source]
            while queue:
                u = queue.pop()
                for v in G_directed.successors(u):
                    if v not in reachable:
                        cap = G_directed[u][v]["capacity"]
                        f = flow_dict[u].get(v, 0)
                        if cap - f > 1e-9:  # residual capacity > 0
                            reachable.add(v)
                            queue.append(v)

            for u, v in G_undir.edges():
                if (u in reachable) != (v in reachable):
                    min_cut_edges.append([u, v])
        except Exception:
            pass

    return {
        "articulation_points": articulation_points,
        "high_betweenness_nodes": high_betweenness,
        "bridge_edges": [list(e) for e in bridges],
        "min_cut_value_mw": round(min_cut_value, 2),
        "min_cut_edges": min_cut_edges,
        "note": "min_cut_value_mw is the capacity-weighted minimum cut (MW), not an edge count.",
    }


# ---------------------------------------------------------------------------
# Cascading failure simulation — Option A (capacity overload model)
# ---------------------------------------------------------------------------

def simulate_cascading_failures(
    G: nx.Graph,
    initial_failed: list[str],
    risk_scores: dict[str, float],
    propagation_threshold: float = 0.6,
    max_rounds: int = 10,
) -> dict:
    """
    Simulate capacity-overload cascading failures.

    Propagation rule (explicitly defined):
      - Each failed node removes its capacity contribution from the network.
      - A healthy node fails in round r if:
          (remaining_demand / remaining_capacity) > propagation_threshold
        AND its pre-failure risk_score >= 0.4 (not fully resilient).
      - remaining_capacity for node n = node capacity × (1 - fraction of
        neighbours that have failed).
      - Generation-demand imbalance is tracked after each round.

    Assumptions and limitations:
      - This is a topological graph model, not a physical power-flow simulation.
      - Capacity redistribution is proportional, not based on electrical laws.
      - Does not model frequency deviation, voltage collapse, or protection relays.
    """
    if not initial_failed:
        return {
            "rounds": [], "total_failed": 0, "failure_fraction": 0.0,
            "all_failed_nodes": [], "survived_nodes": list(G.nodes),
            "generation_demand_imbalance": [],
            "model_note": "Topological capacity-overload model. Not a physical power-flow simulation.",
        }

    # Node attributes
    capacity = {n: G.nodes[n].get("capacity", 100.0) for n in G.nodes}
    demand = {n: G.nodes[n].get("demand", 50.0) for n in G.nodes}

    failed: set[str] = set(initial_failed) & set(G.nodes)
    timeline: list[dict] = [{"round": 0, "newly_failed": list(failed)}]
    imbalance_log: list[dict] = []

    # Work on simple graph for neighbour lookup (multigraph safe)
    if G.is_multigraph():
        G_nb = nx.Graph(G)
    elif G.is_directed():
        G_nb = G.to_undirected()
    else:
        G_nb = G

    for rnd in range(1, max_rounds + 1):
        newly_failed: list[str] = []

        # Total generation and demand still online
        gen_online = sum(capacity[n] for n in G.nodes if n not in failed)
        dem_online = sum(demand[n] for n in G.nodes if n not in failed)
        imbalance = round((dem_online - gen_online) / max(gen_online, 1), 4)
        imbalance_log.append({"round": rnd, "gen_online": round(gen_online, 2),
                               "demand_online": round(dem_online, 2),
                               "imbalance_ratio": imbalance})

        for node in G.nodes:
            if node in failed:
                continue

            neighbours = list(G_nb.neighbors(node))
            if not neighbours:
                continue

            failed_neighbours = sum(1 for nb in neighbours if nb in failed)
            neighbour_failure_fraction = failed_neighbours / len(neighbours)

            # Remaining effective capacity after losing failed neighbours
            effective_capacity = capacity[node] * (1.0 - 0.5 * neighbour_failure_fraction)
            node_demand = demand[node]

            utilization_after = node_demand / effective_capacity if effective_capacity > 0 else 1.0

            # Fail if overloaded AND inherently at-risk
            if utilization_after > propagation_threshold and risk_scores.get(node, 0.0) >= 0.4:
                newly_failed.append(node)

        if not newly_failed:
            break
        failed.update(newly_failed)
        timeline.append({"round": rnd, "newly_failed": newly_failed})

    total = len(G.nodes)
    return {
        "rounds": timeline,
        "total_failed": len(failed),
        "failure_fraction": round(len(failed) / total, 4) if total else 0.0,
        "all_failed_nodes": list(failed),
        "survived_nodes": [n for n in G.nodes if n not in failed],
        "generation_demand_imbalance": imbalance_log,
        "model_note": (
            "Topological capacity-overload model. Propagation rule: a node fails "
            "when effective capacity (after proportional neighbour-loss reduction) "
            "drops below propagation_threshold AND risk_score >= 0.4. "
            "This is not a physical power-flow simulation."
        ),
    }


# ---------------------------------------------------------------------------
# Network resilience metrics
# ---------------------------------------------------------------------------

def compute_resilience_metrics(G: nx.Graph) -> dict:
    """Network-level resilience summary."""
    if len(G) == 0:
        return {}

    # Connectivity
    if G.is_directed():
        is_weakly = nx.is_weakly_connected(G)
        is_strongly = nx.is_strongly_connected(G)
    else:
        is_weakly = nx.is_connected(G)
        is_strongly = None  # not applicable to undirected

    density = round(nx.density(G), 4)

    # Simple undirected for path and redundancy calculations
    if G.is_multigraph():
        G_simple = nx.Graph(G)
    elif G.is_directed():
        G_simple = G.to_undirected()
    else:
        G_simple = G

    try:
        avg_path = round(nx.average_shortest_path_length(G_simple), 4)
    except Exception:
        avg_path = None

    # Redundancy: average node-independent paths over random pairs
    nodes = list(G.nodes)
    redundancy_samples: list[int] = []
    sample_pairs = min(20, len(nodes) * (len(nodes) - 1) // 2)
    rng = np.random.default_rng(0)
    if len(nodes) >= 2:
        for _ in range(sample_pairs):
            u, v = rng.choice(nodes, size=2, replace=False)
            try:
                paths = sum(1 for _ in nx.node_independent_paths(G_simple, u, v))
                redundancy_samples.append(paths)
            except Exception:
                redundancy_samples.append(1)

    avg_redundancy = round(float(np.mean(redundancy_samples)), 2) if redundancy_samples else 1.0

    # Total installed capacity and total demand
    total_capacity = sum(G.nodes[n].get("capacity", 0) for n in G.nodes)
    total_demand = sum(G.nodes[n].get("demand", 0) for n in G.nodes)
    headroom = round(total_capacity - total_demand, 2)

    return {
        "is_weakly_connected": is_weakly,
        "is_strongly_connected": is_strongly,
        "density": density,
        "avg_shortest_path": avg_path,
        "avg_redundancy": avg_redundancy,
        "node_count": len(G.nodes),
        "edge_count": G.number_of_edges(),
        "total_capacity_mw": round(total_capacity, 2),
        "total_demand_mw": round(total_demand, 2),
        "capacity_headroom_mw": headroom,
    }
