"""Tests for src/optimization/route_optimizer.py (synthetic graphs; stub fuel model unless stated)."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
import shapely

from src.models import ved_inference as vi
from src.optimization import route_optimizer as ro
from src.routing import edge_scoring as es
from src.routing import road_graph as rg
from src.routing import scoring as sc

LON0, LAT0, STEP = 77.60, 12.90, 0.001
NOW = pd.Timestamp("2026-11-13 09:30", tz="Asia/Kolkata")
PROFILE = {"powertrain": "ICE", "vehicle_class": "Car", "transmission_group": "AUTOMATIC",
           "weight_lb": 3500.0, "displacement_l": 2.0, "n_cylinders": 4.0, "turbo": 0.0}


def way(wid, nodes, highway="primary", maxspeed=None, oneway=None):
    coords = [(LON0 + dx * STEP, LAT0 + dy * STEP) for _, dx, dy in nodes]
    tags = [("highway", highway)] + ([("maxspeed", str(maxspeed))] if maxspeed else [])
    return {"osm_way_id": wid, "highway": highway, "oneway": oneway, "access": None, "lanes": None, "name": None,
            "tags": tags, "node_refs": np.array([n for n, _, _ in nodes]),
            "geometry": shapely.to_wkb(shapely.linestrings(coords)), "geometry_status": "complete"}


def graph(*ways):
    return rg.build_road_graph(pd.DataFrame(list(ways)), now=NOW)


def stub(df):
    """Fuel rate grows with the square of speed: fast roads are quick but thirsty, slow roads frugal -> a trade-off."""
    return 0.01 * df["speed_mean_kmh"].to_numpy() ** 2


S, E = 1, 2


def three_corridors():
    """1 -> 2 by: slow direct residential (30 km/h), medium primary detour (50), long fast trunk detour (120)."""
    return graph(
        way(1, [(S, 0, 0), (10, 1, 0), (11, 2, 0), (12, 3, 0), (E, 4, 0)], "residential", 30),
        way(2, [(S, 0, 0), (20, 1, 1), (21, 3, 1), (E, 4, 0)], "primary", 50),
        way(3, [(S, 0, 0), (30, 1, 3), (31, 3, 3), (E, 4, 0)], "trunk", 120),
    )


def all_simple_paths(g, src, dst, limit=12):
    adj = ro.build_adjacency(g)
    out = []

    def rec(u, seen, edges):
        if len(edges) > limit:
            return
        if u == dst:
            out.append(list(edges))
            return
        for v, e in adj.get(u, ()):
            if v not in seen:
                rec(v, seen | {v}, edges + [e])
    rec(src, {src}, [])
    return out


# ----------------------------------------------------------------------------- Dijkstra itself
def test_dijkstra_picks_cheapest_path():
    adj = {1: [(2, 0), (3, 1)], 2: [(4, 2)], 3: [(4, 3)]}
    assert ro.dijkstra(adj, [1, 1, 1, 5], 1, 4) == [0, 2]
    assert ro.dijkstra(adj, [10, 1, 1, 1], 1, 4) == [1, 3]


def test_dijkstra_unreachable_same_node_and_bad_costs():
    adj = {1: [(2, 0)]}
    assert ro.dijkstra(adj, [1.0], 2, 1) is None
    assert ro.dijkstra(adj, [1.0], 1, 1) == []
    for bad in ([-1.0], [np.nan], [np.inf]):
        with pytest.raises(ro.OptimizerError, match="non-negative"):
            ro.dijkstra(adj, bad, 1, 2)


def test_dijkstra_zero_cost_edges_ok():
    adj = {1: [(2, 0)], 2: [(3, 1), (1, 2)], 3: []}
    assert ro.dijkstra(adj, [0.0, 0.0, 0.0], 1, 3) == [0, 1]


# ----------------------------------------------------------------------------- disconnected / invalid
def test_disconnected_destination_raises():
    g = graph(way(1, [(S, 0, 0), (E, 4, 0)]), way(2, [(7, 10, 10), (8, 11, 10)]))
    with pytest.raises(ro.NoRouteError, match="cannot be reached"):
        ro.optimize_routes(g, PROFILE, NOW, S, 8, predictor=stub)


def test_dead_end_one_way_endpoints_snap_correctly():
    g = graph(way(1, [(S, 0, 0), (10, 2, 0), (E, 4, 0)], oneway="yes"))
    here, there = (LON0, LAT0), (LON0 + 4 * STEP, LAT0)
    res = ro.optimize_routes(g, PROFILE, NOW, here, there, n_alternatives=0, max_snap_m=50, predictor=stub)   # destination is a dead end
    assert res.recommendations["fastest"].nodes == [S, 10, E]
    with pytest.raises(ro.NoRouteError, match="dead end"):
        ro.optimize_routes(g, PROFILE, NOW, there, here, max_snap_m=50, predictor=stub)                   # cannot start at the road's end


def test_unknown_node_and_same_node_and_bad_params():
    g = three_corridors()
    with pytest.raises(rg.RoadGraphError, match="unknown node"):
        ro.optimize_routes(g, PROFILE, NOW, S, 999, predictor=stub)
    with pytest.raises(ro.OptimizerError, match="same road node"):
        ro.optimize_routes(g, PROFILE, NOW, S, S, predictor=stub)
    with pytest.raises(ro.OptimizerError):
        ro.optimize_routes(g, PROFILE, NOW, S, E, detour_factor=0.5, predictor=stub)
    with pytest.raises(rg.RoadGraphError, match="no road node within"):
        ro.optimize_routes(g, PROFILE, NOW, (LON0 + 1, LAT0), E, predictor=stub)


# ----------------------------------------------------------------------------- one-way roads
def test_one_way_respected_in_both_directions():
    g = graph(
        way(1, [(S, 0, 0), (10, 2, 0), (E, 4, 0)], "residential", 30, oneway="yes"),       # short, S -> E only
        way(2, [(S, 0, 0), (20, 2, 2), (E, 4, 0)], "primary", 50),                          # longer, two-way
    )
    fwd = ro.optimize_routes(g, PROFILE, NOW, S, E, n_alternatives=0, predictor=stub)
    back = ro.optimize_routes(g, PROFILE, NOW, E, S, n_alternatives=0, predictor=stub)
    assert 10 in fwd.recommendations["eco"].nodes                      # slow short oneway is the frugal choice forward
    assert all(10 not in r.nodes for r in back.candidates)             # never driven against the one-way
    assert back.recommendations["fastest"].nodes == [E, 20, S]
    assert all(g.edges.loc[e, "direction"] == "forward" or g.edges.loc[e, "osm_way_id"] != 1
               for r in fwd.candidates for e in r.edge_index)


def test_only_one_way_against_direction_means_no_route():
    g = graph(way(1, [(S, 0, 0), (E, 4, 0)], oneway="yes"))
    assert ro.optimize_routes(g, PROFILE, NOW, S, E, n_alternatives=0, predictor=stub).recommendations["fastest"].nodes == [S, E]
    with pytest.raises(ro.NoRouteError):
        ro.optimize_routes(g, PROFILE, NOW, E, S, predictor=stub)


# ----------------------------------------------------------------------------- recommendations & ranking
def test_fastest_and_eco_differ_on_a_tradeoff():
    res = ro.optimize_routes(three_corridors(), PROFILE, NOW, S, E, predictor=stub)
    fast, eco, bal = (res.recommendations[p] for p in ("fastest", "eco", "balanced"))
    assert fast.name != eco.name and 30 in fast.nodes and 10 in eco.nodes     # trunk is quickest, residential frugal
    t = {r.name: r.totals for r in res.candidates}
    assert t[fast.name]["travel_time_min"] == min(x["travel_time_min"] for x in t.values())
    assert t[eco.name]["fuel_l"] == min(x["fuel_l"] for x in t.values())
    assert t[eco.name]["co2_kg"] == min(x["co2_kg"] for x in t.values())
    assert bal.totals["travel_time_min"] >= fast.totals["travel_time_min"] - 1e-9
    assert bal.totals["fuel_l"] >= eco.totals["fuel_l"] - 1e-9


def mesh():
    """The three corridors plus cross-links, so many different simple paths exist between 1 and 2."""
    return graph(
        way(1, [(S, 0, 0), (10, 1, 0), (11, 2, 0), (12, 3, 0), (E, 4, 0)], "residential", 30),
        way(2, [(S, 0, 0), (20, 1, 1), (21, 3, 1), (E, 4, 0)], "primary", 50),
        way(3, [(S, 0, 0), (30, 1, 3), (31, 3, 3), (E, 4, 0)], "trunk", 120),
        way(4, [(10, 1, 0), (20, 1, 1)], "tertiary", 40),
        way(5, [(12, 3, 0), (21, 3, 1)], "tertiary", 40),
        way(6, [(20, 1, 1), (30, 1, 3)], "secondary", 60),
        way(7, [(21, 3, 1), (31, 3, 3)], "secondary", 60),
    )


@pytest.mark.parametrize("pref", ["fastest", "eco", "balanced"])
def test_recommendation_matches_brute_force_optimum(pref):
    g = mesh()
    res = ro.optimize_routes(g, PROFILE, NOW, S, E, predictor=stub)
    paths = all_simple_paths(g, S, E)
    assert len(paths) > 10                                              # a real search space, not just the 3 optima
    scored = {str(i): es.score_edges(g, PROFILE, NOW, p, pref, stub) for i, p in enumerate(paths)}
    mine = res.recommendations[pref].score
    ranked = sc.rank_routes({"opt": mine, **scored}, pref)
    assert ranked.set_index("route").loc["opt", "score"] == pytest.approx(ranked["score"].min(), rel=1e-9)
    key = {"fastest": "travel_time_min", "eco": "fuel_l"}.get(pref)
    if key:
        assert mine.totals[key] == pytest.approx(min(x.totals[key] for x in scored.values()), rel=1e-9)


def test_rankings_sorted_and_recommendation_is_rank_one():
    res = ro.optimize_routes(three_corridors(), PROFILE, NOW, S, E, predictor=stub)
    for pref, df in res.rankings.items():
        assert df["score"].is_monotonic_increasing and df["rank"].iloc[0] == 1
        assert res.recommendations[pref].name == df["route"].iloc[0]
    assert set(res.rankings) == {"fastest", "eco", "balanced"}


def test_candidate_scores_equal_adapter_scores_on_the_path():
    g = three_corridors()
    res = ro.optimize_routes(g, PROFILE, NOW, S, E, predictor=stub)
    for r in res.candidates:
        again = es.score_edges(g, PROFILE, NOW, r.edge_index, "balanced", stub)
        assert r.totals["fuel_l"] == pytest.approx(again.totals["fuel_l"], rel=1e-12)
        assert r.totals["travel_time_min"] == pytest.approx(again.totals["travel_time_min"], rel=1e-12)


# ----------------------------------------------------------------------------- alternatives
def valid_path(g, r, src, dst):
    e = g.edges
    assert r.nodes[0] == src and r.nodes[-1] == dst
    for (a, b), ei in zip(zip(r.nodes[:-1], r.nodes[1:]), r.edge_index):
        assert (e.loc[ei, "u"], e.loc[ei, "v"]) == (a, b)
    assert len(set(r.nodes)) == len(r.nodes)                  # simple path


def test_alternatives_distinct_valid_and_within_limits():
    g = three_corridors()
    res = ro.optimize_routes(g, PROFILE, NOW, S, E, n_alternatives=3, detour_factor=3.0, max_overlap=0.5, predictor=stub)
    keys = [tuple(r.edge_index) for r in res.candidates]
    assert len(keys) == len(set(keys)) and len(res.candidates) >= 3
    for r in res.candidates:
        valid_path(g, r, S, E)
    t_min = min(r.totals["travel_time_min"] for r in res.candidates)
    f_min = min(r.totals["fuel_l"] for r in res.candidates)
    for r in res.candidates:
        if "alternative" in r.labels:
            assert r.totals["travel_time_min"] <= 3.0 * t_min + 1e-9 and r.totals["fuel_l"] <= 3.0 * f_min + 1e-9


def test_alternatives_found_beyond_the_three_optima():
    g = graph(*[way(i + 1, [(S, 0, 0), (100 + i, 2, i + 1), (E, 4, 0)], "residential", 30 + 5 * i) for i in range(5)])
    res = ro.optimize_routes(g, PROFILE, NOW, S, E, n_alternatives=2, detour_factor=3.0, max_overlap=0.5, predictor=stub)
    labelled = [r for r in res.candidates if "alternative" in r.labels]
    assert len(labelled) == 2 and len(res.candidates) == 3


def test_zero_alternatives_returns_only_optima():
    res = ro.optimize_routes(three_corridors(), PROFILE, NOW, S, E, n_alternatives=0, predictor=stub)
    assert all("alternative" not in r.labels for r in res.candidates) and 1 <= len(res.candidates) <= 3


def test_overlap_and_detour_limits_filter_alternatives():
    g = three_corridors()
    strict = ro.optimize_routes(g, PROFILE, NOW, S, E, n_alternatives=5, detour_factor=1.0, predictor=stub)
    assert all("alternative" not in r.labels for r in strict.candidates)       # nothing is within 1.0x of both optima


def test_single_corridor_has_one_candidate_labelled_with_all_strategies():
    g = graph(way(1, [(S, 0, 0), (10, 2, 0), (E, 4, 0)], "primary", 50))
    res = ro.optimize_routes(g, PROFILE, NOW, S, E, predictor=stub)
    assert len(res.candidates) == 1 and set(res.candidates[0].labels) == {"fastest", "eco", "balanced"}
    assert {r.name for r in res.recommendations.values()} == {"fastest"}


def test_locations_snapped_and_summary_table():
    g = three_corridors()
    res = ro.optimize_routes(g, PROFILE, NOW, (LON0 + 0.00003, LAT0), (LON0 + 4 * STEP, LAT0 + 0.00002), predictor=stub)
    assert (res.origin, res.destination) == (S, E)
    s = res.summary()
    assert {"route", "labels", "distance_km", "travel_time_min", "fuel_l", "co2_kg", "recommended_for"} <= set(s.columns)
    assert s["recommended_for"].str.contains("fastest").any()


def test_live_traffic_changes_the_fastest_route():
    g = three_corridors()
    live = pd.DataFrame([{"osm_way_id": 3, "status": "ok", "current_speed_kmph": 4.0, "free_flow_speed_kmph": 120.0,
                          "speed_ratio": 0.03, "road_closure": False,
                          "fetched_at_utc": NOW.tz_convert("UTC") - pd.Timedelta(minutes=1)}])
    g.attach_live(live, now=NOW)                                   # the trunk is jammed
    res = ro.optimize_routes(g, PROFILE, NOW, S, E, predictor=stub)
    assert 30 not in res.recommendations["fastest"].nodes


# ----------------------------------------------------------------------------- real model
@pytest.mark.skipif(not vi.DEFAULT_MODEL_PATH.is_file(), reason="trained VED model not present")
def test_real_model_end_to_end():
    g = three_corridors()
    res = ro.optimize_routes(g, PROFILE, NOW, S, E)
    for r in res.candidates:
        assert r.totals["complete"] and np.isfinite(r.totals["fuel_l"]) and r.totals["fuel_l"] > 0
    t = [r.totals for r in res.candidates]
    assert res.recommendations["fastest"].totals["travel_time_min"] == pytest.approx(min(x["travel_time_min"] for x in t))
    assert res.recommendations["eco"].totals["fuel_l"] == pytest.approx(min(x["fuel_l"] for x in t))
