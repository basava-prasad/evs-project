"""Route optimiser: Dijkstra for shortest-time / lowest-fuel routes, alternatives, and Fastest / Eco / Balanced picks.

Flow
----
1. ``edge_scoring.score_edges`` scores EVERY graph edge once (travel time, litres of fuel, CO2), so each edge has a
   non-negative time cost and fuel cost (fuel rate predicted once per OSM way by the VED model).
2. Dijkstra on directed edges (one-ways respected by the graph) with
     * time cost                         -> Fastest   (provably minimum total time),
     * fuel cost                         -> Eco-Friendly (provably minimum total estimated fuel),
     * w_t * t/T* + w_f * f/F*  (0.5/0.5) -> Balanced, where T* is the minimum route time and F* the minimum route
       fuel found above. This is exactly the ``scoring.rank_routes`` balanced score (time / min time, fuel / min
       fuel) and it is linear in the edges, so Dijkstra finds the globally best balanced route.
3. Alternatives: a penalty method - re-run Dijkstra on the balanced cost with edges of routes already found made more
   expensive (``cost * (1 + penalty * times_used)``), keep a new path only if it is distinct, within ``detour_factor``
   of the best time AND best fuel, and shares at most ``max_overlap`` of its length with routes already kept.
4. Every candidate is re-scored with ``edge_scoring.score_edges`` (the adapter on the actual path) and ranked per
   preference with ``scoring.rank_routes``. The three optima are always in the candidate pool, so each recommendation
   is the true optimum for its preference (up to ties).

Limits: fuel/CO2 are model ESTIMATES (see the earlier modules' caveats); no turn restrictions or turn costs; one
departure time and one set of live readings (those attached to the graph) apply to the whole trip; alternatives are
heuristic (penalty method), not a guaranteed k-best list. Origin/destination may be node ids or (lon, lat).
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from src.routing import edge_scoring as es
from src.routing import scoring as sc
from src.routing.road_graph import ConnectedPath, RoadGraph, RoadGraphError

PREFERENCES = ("fastest", "eco", "balanced")


class OptimizerError(ValueError):
    """Invalid optimiser input (bad costs, same origin and destination, ...)."""


class NoRouteError(OptimizerError):
    """The destination cannot be reached from the origin along drivable, direction-respecting roads."""


@dataclass
class Route:
    name: str
    labels: list[str]                  # which strategies produced it: fastest / eco / balanced / alternative
    nodes: list[int]
    edge_index: list[int]
    score: sc.RouteScore               # edge-level scoring of exactly this path

    @property
    def totals(self) -> dict:
        return self.score.totals


@dataclass
class OptimizationResult:
    origin: int
    destination: int
    recommendations: dict[str, Route]            # 'fastest' | 'eco' | 'balanced'
    candidates: list[Route]                      # all distinct routes (recommendations + alternatives)
    rankings: dict[str, pd.DataFrame] = field(default_factory=dict)   # per preference, from rank_routes

    def summary(self) -> pd.DataFrame:
        rows = []
        for r in self.candidates:
            t = r.totals
            rows.append({"route": r.name, "labels": ",".join(r.labels), "distance_km": t["distance_km"],
                         "travel_time_min": t["travel_time_min"], "fuel_l": t["fuel_l"], "co2_kg": t["co2_kg"],
                         "recommended_for": ",".join(p for p, v in self.recommendations.items() if v is r)})
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Dijkstra
def build_adjacency(graph: RoadGraph) -> dict[int, list[tuple[int, int]]]:
    """u -> [(v, edge_row)] over the directed edges (parallel edges stay separate)."""
    adj: dict[int, list[tuple[int, int]]] = {}
    for e, (u, v) in enumerate(zip(graph.edges["u"].to_numpy(), graph.edges["v"].to_numpy())):
        adj.setdefault(int(u), []).append((int(v), e))
    return adj


def dijkstra(adj: dict[int, list[tuple[int, int]]], cost, source: int, target: int) -> list[int] | None:
    """Minimum-cost directed path as a list of edge rows, or None if ``target`` is unreachable.

    ``cost[e]`` must be finite and >= 0 for every edge. Ties are broken deterministically (first found).
    """
    cost = np.asarray(cost, dtype="float64")
    if not np.isfinite(cost).all() or (cost < 0).any():
        raise OptimizerError("edge costs must be finite and non-negative for Dijkstra")
    if source == target:
        return []
    dist = {source: 0.0}
    parent: dict[int, tuple[int, int]] = {}
    heap = [(0.0, 0, source)]
    counter = 1
    done: set[int] = set()
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == target:
            path = []
            while u != source:
                pu, e = parent[u]
                path.append(e)
                u = pu
            return path[::-1]
        for v, e in adj.get(u, ()):
            nd = d + cost[e]
            if nd < dist.get(v, np.inf):
                dist[v] = nd
                parent[v] = (u, e)
                heapq.heappush(heap, (nd, counter, v))
                counter += 1
    return None


# ----------------------------------------------------------------------------- helpers
def _resolve_node(graph: RoadGraph, place, max_snap_m: float, direction: str = "out") -> int:
    if isinstance(place, (tuple, list)) and len(place) == 2:
        lon, lat = float(place[0]), float(place[1])
        try:
            return graph.nearest_node(lon, lat, max_distance_m=max_snap_m, direction=direction)[0]
        except RoadGraphError:
            try:                                           # a road IS there, but it cannot be left / entered
                graph.nearest_node(lon, lat, max_distance_m=max_snap_m, direction="any")
            except RoadGraphError:
                raise
            what = "leave from" if direction == "out" else "arrive at"
            raise NoRouteError(f"the nearest road to ({lon}, {lat}) is a one-way dead end: no trip can {what} it") from None
    if not graph.has_node(place):
        raise RoadGraphError(f"unknown node {place}")
    return int(place)


def _nodes_of(graph: RoadGraph, source: int, edge_index: list[int]) -> list[int]:
    v = graph.edges["v"].to_numpy()
    return [source] + [int(v[e]) for e in edge_index]


def _overlap(length: np.ndarray, path: list[int], kept: list[set[int]]) -> float:
    """Largest share of ``path``'s length that lies on any single already-kept route."""
    total = float(length[path].sum())
    if total <= 0 or not kept:
        return 0.0
    s = set(path)
    return max(float(length[list(s & k)].sum()) / total for k in kept)


# ----------------------------------------------------------------------------- the optimiser
def optimize_routes(graph: RoadGraph, vehicle_profile: dict, departure, origin, destination,
                    n_alternatives: int = 3, detour_factor: float = 1.5, max_overlap: float = 0.8,
                    penalty: float = 1.0, max_snap_m: float = 250.0,
                    predictor: Callable[[pd.DataFrame], np.ndarray] | None = None, model_path=None) -> OptimizationResult:
    """Fastest, Eco-Friendly and Balanced routes (plus alternatives) between two nodes or (lon, lat) points."""
    if n_alternatives < 0 or detour_factor < 1.0 or not 0.0 < max_overlap <= 1.0 or penalty <= 0:
        raise OptimizerError("need n_alternatives >= 0, detour_factor >= 1, 0 < max_overlap <= 1, penalty > 0")
    src = _resolve_node(graph, origin, max_snap_m, "out")           # a trip must be able to leave the origin node
    dst = _resolve_node(graph, destination, max_snap_m, "in")       # ... and arrive at the destination node
    if src == dst:
        raise OptimizerError("origin and destination resolve to the same road node")
    if graph.n_edges == 0:
        raise NoRouteError("the road graph has no edges")

    # -- 1. per-edge costs from the scoring adapter (all edges, model called once per way)
    all_edges = es.score_edges(graph, vehicle_profile, departure, None, "balanced", predictor, model_path).segments
    all_edges = all_edges.set_index("edge_index").sort_index()
    if len(all_edges) != graph.n_edges:
        raise OptimizerError("edge scoring did not return one row per graph edge")
    t_cost = all_edges["travel_time_s"].to_numpy()
    f_cost = all_edges["fuel_l"].to_numpy()
    length = graph.edges["length_m"].to_numpy()
    adj = build_adjacency(graph)

    # -- 2. the three optima
    fastest = dijkstra(adj, t_cost, src, dst)
    if fastest is None:
        raise NoRouteError(f"node {dst} cannot be reached from node {src} along drivable, direction-respecting roads")
    eco = dijkstra(adj, f_cost, src, dst)
    t_star = float(t_cost[fastest].sum()) or 1.0
    f_star = float(f_cost[eco].sum()) or 1.0
    w = sc.PREFERENCE_WEIGHTS["balanced"]
    bal_cost = w["time"] * t_cost / t_star + w["fuel"] * f_cost / f_star
    balanced = dijkstra(adj, bal_cost, src, dst)

    pool: dict[tuple[int, ...], list[str]] = {}
    for label, p in (("fastest", fastest), ("eco", eco), ("balanced", balanced)):
        pool.setdefault(tuple(p), []).append(label)

    # -- 3. alternatives (penalty method on the balanced cost)
    kept_sets = [set(k) for k in pool]
    used = np.zeros(graph.n_edges)
    for k in pool:
        used[list(k)] += 1
    found, attempts = 0, 0
    while found < n_alternatives and attempts < 6 * max(n_alternatives, 1):
        attempts += 1
        p = dijkstra(adj, bal_cost * (1.0 + penalty * used), src, dst)
        key = tuple(p)
        used[p] += 1                                            # push the next search away from this path either way
        if key in pool:
            continue
        if float(t_cost[p].sum()) > detour_factor * t_star or float(f_cost[p].sum()) > detour_factor * f_star:
            continue
        if _overlap(length, p, kept_sets) > max_overlap:
            continue
        pool[key] = ["alternative"]
        kept_sets.append(set(p))
        found += 1

    # -- 4. score every candidate on its actual path with the adapter, then rank per preference
    candidates: list[Route] = []
    n_alt = 0
    for key, labels in pool.items():
        path = list(key)
        score = es.score_edges(graph, vehicle_profile, departure, path, "balanced", predictor, model_path)
        if "alternative" in labels:
            n_alt += 1
            name = f"alternative_{n_alt}"
        else:
            name = labels[0]
        candidates.append(Route(name, labels, _nodes_of(graph, src, path), path, score))
    by_name = {r.name: r for r in candidates}
    rankings = {p: sc.rank_routes({r.name: r.score for r in candidates}, p) for p in PREFERENCES}
    recs = {p: by_name[rankings[p]["route"].iloc[0]] for p in PREFERENCES}
    return OptimizationResult(src, dst, recs, candidates, rankings)


__all__ = ["NoRouteError", "OptimizationResult", "OptimizerError", "PREFERENCES", "Route", "build_adjacency",
           "dijkstra", "optimize_routes"]
