"""
Critical Infrastructure Analysis Module
========================================
Provides graph-level analysis beyond per-node risk:
  - Betweenness / closeness / degree / eigenvector centrality
  - Bottleneck detection (articulation points + high-centrality edges)
  - Cascading failure simulation (iterative propagation model)
  - Network resilience metrics (connectivity, redundancy)
"""

from __future__ import annotations

import networkx as nx
import numpy as np


# ---------------------------------------------------------------------------
# Centrality analysis
# ---------------------------------------------------------------------------

def compute_centrality_metrics(G: nx.DiGraph) -> dict[str, dict[str, float]]:
    """Return multiple centrality measures for every node."""
    if len(G) == 0:
        return {}

    betweenness = nx.betweenness_centrality(G, weight="cost", normalized=True)
    degree_in = {n: G.in_degree(n) for n in G.nodes}
    degree_out = {n: G.out_degree(n) for n in G.nodes}
    degree_total = {n: G.degree(n) for n in G.nodes}

    # Closeness on the undirected projection (closeness needs reachability)
    G_undirected = G.to_undirected()
    closeness = nx.closeness_centrality(G_undirected)

    # Eigenvector centrality on undirected (more stable than directed)
    try:
        eigenvector = nx.eigenvector_centrality_numpy(G_undirected)
    except Exception:
        eigenvector = {n: 0.0 for n in G.nodes}

    result: dict[str, dict[str, float]] = {}
    for node in G.nodes:
        result[node] = {
            "betweenness": round(betweenness.get(node, 0.0), 4),
            "closeness": round(closeness.get(node, 0.0), 4),
            "eigenvector": round(eigenvector.get(node, 0.0), 4),
            "degree_in": degree_in[node],
            "degree_out": degree_out[node],
            "degree_total": degree_total[node],
        }
    return result


# ---------------------------------------------------------------------------
# Bottleneck detection
# ---------------------------------------------------------------------------

def detect_bottlenecks(G: nx.DiGraph) -> dict:
    """
    Identify structural bottlenecks:
      - Articulation points (undirected view): removing them disconnects the graph
      - High-betweenness nodes (top-25% threshold)
      - Bridge edges: removing them disconnects the graph
      - Minimum cut edges (capacity-based)
    """
    if len(G) < 2:
        return {
            "articulation_points": [],
            "high_betweenness_nodes": [],
            "bridge_edges": [],
            "min_cut_value": 0,
            "min_cut_edges": [],
        }

    G_undir = G.to_undirected()
    articulation_points = list(nx.articulation_points(G_undir))

    betweenness = nx.betweenness_centrality(G, weight="cost", normalized=True)
    threshold = np.percentile(list(betweenness.values()), 75) if betweenness else 0
    high_betweenness = [n for n, v in betweenness.items() if v >= threshold]

    bridges = list(nx.bridges(G_undir))

    # Minimum cut via max-flow on capacity attributes
    min_cut_value = 0
    min_cut_edges: list[tuple] = []
    if nx.is_weakly_connected(G) and len(G.nodes) >= 2:
        nodes = list(G.nodes)
        source, sink = nodes[0], nodes[-1]
        try:
            cut_val, (reachable, _) = nx.minimum_edge_cut(
                G_undir, s=source, t=sink, flow_func=nx.algorithms.flow.shortest_augmenting_path
            )
            min_cut_value = cut_val
            # Find the actual cut edges
            min_cut_edges = [
                (u, v)
                for u, v in G_undir.edges
                if (u in reachable) != (v in reachable)
            ]
        except Exception:
            pass

    return {
        "articulation_points": articulation_points,
        "high_betweenness_nodes": high_betweenness,
        "bridge_edges": [list(e) for e in bridges],
        "min_cut_value": min_cut_value,
        "min_cut_edges": [list(e) for e in min_cut_edges],
    }


# ---------------------------------------------------------------------------
# Cascading failure simulation
# ---------------------------------------------------------------------------

def simulate_cascading_failures(
    G: nx.DiGraph,
    initial_failed: list[str],
    risk_scores: dict[str, float],
    propagation_threshold: float = 0.6,
    max_rounds: int = 10,
) -> dict:
    """
    Iteratively propagate failures through the graph.

    At each round, a healthy node fails if:
      - Any upstream neighbour (in the directed graph) has failed, AND
      - The node's own risk score exceeds ``propagation_threshold``
        (representing reduced resilience due to upstream pressure).

    Returns a timeline of which nodes failed in which round.
    """
    if not initial_failed:
        return {"rounds": [], "total_failed": 0, "failure_fraction": 0.0}

    failed: set[str] = set(initial_failed) & set(G.nodes)
    timeline: list[dict] = [{"round": 0, "newly_failed": list(failed)}]

    for rnd in range(1, max_rounds + 1):
        newly_failed: list[str] = []
        for node in G.nodes:
            if node in failed:
                continue
            upstream_failed = any(
                pred in failed for pred in G.predecessors(node)
            )
            if upstream_failed and risk_scores.get(node, 0.0) >= propagation_threshold:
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
    }


# ---------------------------------------------------------------------------
# Network resilience metrics
# ---------------------------------------------------------------------------

def compute_resilience_metrics(G: nx.DiGraph) -> dict:
    """
    High-level resilience summary:
      - weak / strong connectivity
      - average node utilization
      - graph density
      - redundancy score (avg number of alternative paths)
    """
    if len(G) == 0:
        return {}

    is_weakly = nx.is_weakly_connected(G)
    is_strongly = nx.is_strongly_connected(G)
    density = round(nx.density(G), 4)

    # Average shortest path as a reachability proxy
    try:
        avg_path = round(
            nx.average_shortest_path_length(G.to_undirected() if not is_strongly else G),
            4,
        )
    except Exception:
        avg_path = None

    # Redundancy: average number of node-independent paths between pairs
    G_undir = G.to_undirected()
    nodes = list(G.nodes)
    redundancy_samples: list[int] = []
    sample_pairs = min(20, len(nodes) * (len(nodes) - 1) // 2)
    rng = np.random.default_rng(0)
    if len(nodes) >= 2:
        for _ in range(sample_pairs):
            u, v = rng.choice(nodes, size=2, replace=False)
            try:
                paths = sum(1 for _ in nx.node_independent_paths(G_undir, u, v))
                redundancy_samples.append(paths)
            except Exception:
                redundancy_samples.append(1)

    avg_redundancy = round(float(np.mean(redundancy_samples)), 2) if redundancy_samples else 1.0

    return {
        "is_weakly_connected": is_weakly,
        "is_strongly_connected": is_strongly,
        "density": density,
        "avg_shortest_path": avg_path,
        "avg_redundancy": avg_redundancy,
        "node_count": len(G.nodes),
        "edge_count": len(G.edges),
    }
