"""Tests for src/routing/road_graph.py - synthetic ways around Bengaluru; nothing is read from or written to data/."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import shapely

from src.routing import road_graph as rg
from src.routing import segment_features as sf

LON0, LAT0, STEP = 77.60, 12.90, 0.001          # 0.001 deg ~ 110 m north-south


def way(wid, nodes, highway="residential", oneway=None, tags=None, status="complete", geometry="auto", **extra):
    """nodes: list of (node_id, dx, dy) in STEP units from the origin."""
    coords = [(LON0 + dx * STEP, LAT0 + dy * STEP) for _, dx, dy in nodes]
    geom = shapely.to_wkb(shapely.linestrings(coords)) if geometry == "auto" else geometry
    return {"osm_way_id": wid, "highway": highway, "oneway": oneway, "access": None, "lanes": None, "name": None,
            "tags": tags if tags is not None else [("highway", highway)], "node_refs": np.array([n for n, _, _ in nodes]),
            "geometry": geom, "geometry_status": status, **extra}


def graph(*ways, **kw):
    return rg.build_road_graph(pd.DataFrame(list(ways)), **kw)


A, B, C, D = (1, 0, 0), (2, 1, 0), (3, 2, 0), (4, 3, 0)


def pairs(g):
    return {(int(u), int(v)) for u, v in zip(g.edges["u"], g.edges["v"])}


# ----------------------------------------------------------------------------- basic structure & attributes
def test_two_way_road_split_into_directed_edges():
    g = graph(way(10, [A, B, C]))
    assert g.n_nodes == 3 and g.n_edges == 4
    assert pairs(g) == {(1, 2), (2, 1), (2, 3), (3, 2)}
    e = g.edges.iloc[0]
    assert e["highway"] == "residential" and e["osm_way_id"] == 10
    assert e["length_m"] == pytest.approx(rg.haversine_m(LON0, LAT0, LON0 + STEP, LAT0), rel=1e-6)
    assert 100 < e["length_m"] < 115                       # 0.001 deg of longitude at 12.9N ~ 108 m


def test_attributes_from_tags_and_columns():
    g = graph(way(10, [A, B], highway="primary", tags=[("highway", "primary"), ("maxspeed", "50"), ("name", "MG Road")],
                  lanes="3"))
    e = g.edges.iloc[0]
    assert e["maxspeed_kmh"] == 50.0 and e["lanes"] == 3.0 and e["name"] == "MG Road"


def test_ways_connect_at_shared_midway_node():
    # way 1 runs A-B-C, way 2 crosses it at B (a mid-way node) -> B must be a junction
    g = graph(way(1, [A, B, C]), way(2, [(5, 1, -1), B, (6, 1, 1)]))
    assert g.find_connected_path(5, 3) is not None
    assert g.find_connected_path(1, 6) is not None


# ----------------------------------------------------------------------------- one-way restrictions
@pytest.mark.parametrize("val", ["yes", "true", "1"])
def test_oneway_forward(val):
    g = graph(way(1, [A, B, C], oneway=val))
    assert pairs(g) == {(1, 2), (2, 3)}
    assert g.find_connected_path(1, 3) is not None and g.find_connected_path(3, 1) is None


@pytest.mark.parametrize("val", ["-1", "reverse"])
def test_oneway_reverse_direction(val):
    g = graph(way(1, [A, B, C], oneway=val))
    assert pairs(g) == {(3, 2), (2, 1)}
    assert g.find_connected_path(3, 1) is not None and g.find_connected_path(1, 3) is None
    assert set(g.edges["direction"]) == {"reverse"}


def test_oneway_no_overrides_implied_motorway():
    assert pairs(graph(way(1, [A, B], highway="motorway"))) == {(1, 2)}                 # implied one-way
    assert pairs(graph(way(1, [A, B], highway="motorway", oneway="no"))) == {(1, 2), (2, 1)}


def test_roundabout_implied_oneway():
    ring = [(1, 0, 0), (2, 1, 0), (3, 1, 1), (4, 0, 1), (1, 0, 0)]
    g = graph(way(1, ring, tags=[("highway", "residential"), ("junction", "roundabout")]))
    assert pairs(g) == {(1, 2), (2, 3), (3, 4), (4, 1)}
    assert g.find_connected_path(2, 1) is not None and g.edges_between(2, 1) == []
    assert g.largest_scc_share() == 1.0


def test_time_dependent_oneway_excluded_and_counted():
    g = graph(way(1, [A, B], oneway="reversible"), way(2, [B, C]))
    assert pairs(g) == {(2, 3), (3, 2)} and g.stats["skipped"]["time_dependent_oneway"] == 1


def test_oneway_mode_function():
    assert rg.oneway_mode(None, "residential") == "both"
    assert rg.oneway_mode(np.nan, "residential") == "both"
    assert rg.oneway_mode("YES", "residential") == "forward"
    assert rg.oneway_mode("alternating", "residential") == "excluded"


# ----------------------------------------------------------------------------- disconnected & connectivity
def test_disconnected_roads_have_no_path():
    g = graph(way(1, [A, B]), way(2, [(7, 10, 10), (8, 11, 10)]))
    assert g.find_connected_path(1, 8) is None
    assert g.reachable_from(1) == {1, 2}
    assert g.largest_scc_share() == pytest.approx(0.5)


def test_oneway_dead_end_breaks_return_path_and_scc():
    g = graph(way(1, [A, B], oneway="yes"))
    assert g.find_connected_path(1, 2) is not None and g.find_connected_path(2, 1) is None
    assert g.largest_scc_share() == pytest.approx(0.5)


def test_path_edges_and_length():
    g = graph(way(1, [A, B, C, D]))
    p = g.find_connected_path(1, 4)
    assert p.nodes == [1, 2, 3, 4] and len(p.edge_index) == 3
    assert p.length_m == pytest.approx(g.path_edges(p)["length_m"].sum())
    assert g.find_connected_path(2, 2).nodes == [2]
    with pytest.raises(rg.RoadGraphError, match="unknown node"):
        g.find_connected_path(1, 999)


def test_snapping_respects_direction_at_one_way_dead_ends():
    g = graph(way(1, [A, B, C], oneway="yes"))                     # 1 -> 2 -> 3, node 3 has no outgoing edge
    end = (LON0 + 2 * STEP, LAT0)
    assert g.nearest_node(*end, max_distance_m=50, direction="in")[0] == 3
    with pytest.raises(rg.RoadGraphError):
        g.nearest_node(*end, max_distance_m=10, direction="out")      # 3 is not a valid place to START
    assert g.nearest_node(LON0, LAT0, max_distance_m=10, direction="out")[0] == 1
    with pytest.raises(rg.RoadGraphError):
        g.nearest_node(LON0, LAT0, max_distance_m=10, direction="in")  # 1 is not a valid place to END
    assert g.nearest_node(LON0, LAT0, max_distance_m=10, direction="any")[0] == 1
    with pytest.raises(rg.RoadGraphError, match="direction"):
        g.nearest_node(LON0, LAT0, direction="sideways")
    p = g.find_connected_path_between_locations((LON0, LAT0), end, max_snap_m=10)
    assert p.nodes == [1, 2, 3]


def test_path_between_locations_snaps_to_roads():
    g = graph(way(1, [A, B, C, D]))
    p = g.find_connected_path_between_locations((LON0 + 0.00005, LAT0 + 0.00005), (LON0 + 3 * STEP, LAT0 + 0.00002))
    assert p.nodes == [1, 2, 3, 4]
    with pytest.raises(rg.RoadGraphError, match="no road node within"):
        g.nearest_node(LON0 + 1.0, LAT0)
    with pytest.raises(rg.RoadGraphError, match="invalid location"):
        g.nearest_node(np.nan, LAT0)


# ----------------------------------------------------------------------------- parallel roads
def test_parallel_roads_kept_as_distinct_edges():
    detour = [A, (9, 0.5, 0.5), B]                                       # longer parallel way between the same nodes
    g = graph(way(1, [A, B], highway="residential"), way(2, detour, highway="primary"))
    direct = g.edges_between(1, 2)
    assert len(direct) == 1                                              # only way 1 joins 1->2 directly
    g2 = graph(way(1, [A, B]), way(2, [A, B], highway="primary"))        # two ways, same node pair
    ids = g2.edges_between(1, 2)
    assert len(ids) == 2 and set(g2.edges.loc[ids, "osm_way_id"]) == {1, 2}
    assert len(g2.successors(1)) == 2


def test_parallel_roads_different_oneway():
    g = graph(way(1, [A, B]), way(2, [A, B], oneway="-1", highway="tertiary"))
    assert len(g.edges_between(1, 2)) == 1 and len(g.edges_between(2, 1)) == 2


# ----------------------------------------------------------------------------- invalid geometry & filtering
def bad_wkb_ways():
    return [
        way(1, [A, B], status="incomplete"),
        way(2, [A, B], geometry=None),
        way(3, [A, B], geometry=b"garbage"),
        way(4, [A, B, C], geometry=shapely.to_wkb(shapely.linestrings([(LON0, LAT0), (LON0 + STEP, LAT0)]))),   # 3 nodes, 2 points
        way(5, [A, B], geometry=shapely.to_wkb(shapely.linestrings([(LON0, LAT0), (500.0, 12.0)]))),               # lon out of range
        way(6, [A, B], geometry=shapely.to_wkb(shapely.linestrings([(LON0, LAT0), (np.nan, 12.0)]))),
        way(7, [A], geometry=None),                                                                                            # one node
    ]


def test_invalid_geometries_skipped_not_crashing():
    g = graph(*bad_wkb_ways(), way(99, [(20, 5, 5), (21, 6, 5)]))
    assert pairs(g) == {(20, 21), (21, 20)}
    s = g.stats["skipped"]
    assert s["incomplete_geometry"] == 1 and s["missing_geometry"] == 1 and s["undecodable_geometry"] == 1
    assert s["node_geometry_mismatch"] == 1 and s["invalid_coordinates"] >= 1 and s["fewer_than_2_nodes"] == 1


def test_non_drivable_access_and_duplicates_skipped():
    priv = way(2, [A, B])
    priv["access"] = "private"
    g = graph(way(1, [A, B], highway="footway"), priv, way(3, [B, C]), way(3, [C, D]))
    assert pairs(g) == {(2, 3), (3, 2)}
    assert g.stats["skipped"] == {"not_drivable_highway": 1, "access_restricted": 1, "duplicate_way_id": 1}


def test_consecutive_duplicate_node_dropped_and_zero_length_counted():
    g = graph(way(1, [A, A, B]))
    assert pairs(g) == {(1, 2), (2, 1)} and g.stats["skipped"]["self_loop_edge"] == 1
    g2 = graph(way(2, [(1, 0, 0), (2, 0, 0)]))                       # distinct nodes at the same place
    assert g2.stats["zero_length_edges"] == 2


def test_node_coordinate_conflict_counted():
    g = graph(way(1, [A, B]), way(2, [(2, 5, 5), C]))                # node 2 given two different positions
    assert g.stats["node_coordinate_conflicts"] == 1


def test_builder_input_validation():
    with pytest.raises(rg.RoadGraphError):
        rg.build_road_graph({"a": 1})
    with pytest.raises(rg.RoadGraphError, match="lacks required columns"):
        rg.build_road_graph(pd.DataFrame({"osm_way_id": [1]}))
    g = rg.build_road_graph(pd.DataFrame(columns=["osm_way_id", "highway", "node_refs", "geometry"]))
    assert g.n_nodes == 0 and g.n_edges == 0 and g.largest_scc_share() == 0.0
    with pytest.raises(rg.RoadGraphError, match="no routable nodes"):
        g.nearest_node(LON0, LAT0)


# ----------------------------------------------------------------------------- live traffic
NOW = pd.Timestamp("2026-11-13 09:30", tz="Asia/Kolkata")


def live(**over):
    row = {"osm_way_id": 1, "status": "ok", "current_speed_kmph": 22.0, "free_flow_speed_kmph": 45.0, "speed_ratio": 0.49,
           "road_closure": False, "fetched_at_utc": NOW.tz_convert("UTC") - pd.Timedelta(minutes=2)}
    row.update(over)
    return pd.DataFrame([row])


def test_live_readings_attached_to_all_edges_of_way_only():
    g = graph(way(1, [A, B, C]), way(2, [C, D]), live=live(), now=NOW)
    e = g.edges
    assert e.loc[e["osm_way_id"] == 1, "live_available"].all()
    assert (e.loc[e["osm_way_id"] == 1, "current_speed_kmph"] == 22.0).all()
    w2 = e[e["osm_way_id"] == 2]
    assert not w2["live_available"].any() and w2["current_speed_kmph"].isna().all() and w2["speed_ratio"].isna().all()


def test_no_live_never_invented():
    g = graph(way(1, [A, B]))
    assert not g.edges["live_available"].any() and g.edges["current_speed_kmph"].isna().all()


@pytest.mark.parametrize("over", [{"status": "error"}, {"road_closure": True},
                                  {"fetched_at_utc": NOW.tz_convert("UTC") - pd.Timedelta(hours=5)}])
def test_unusable_live_not_attached(over):
    g = graph(way(1, [A, B]), live=live(**over), now=NOW)
    assert not g.edges["live_available"].any()


# ----------------------------------------------------------------------------- compatibility
def test_edge_table_feeds_segment_features():
    g = graph(way(1, [A, B], highway="primary", tags=[("highway", "primary"), ("maxspeed", "60")]))
    p = g.find_connected_path(1, 2)
    pe = g.path_edges(p)
    assert {"osm_way_id", "highway", "length_m", "lanes"} <= set(pe.columns)
    assert sf.osm_attributes(pe.rename(columns={"maxspeed_kmh": "maxspeed"}))["maxspeed_kmh"].iloc[0] == 60.0


# ----------------------------------------------------------------------------- loader (tmp parquet only)
def test_load_osm_ways_bbox_and_highway_filter(tmp_path):
    rows = []
    for w, (x, y) in {1: (0, 0), 2: (500, 500)}.items():
        r = way(w, [(w * 10, x, y), (w * 10 + 1, x + 1, y)])
        r["bbox"] = {"xmin": LON0 + x * STEP, "ymin": LAT0 + y * STEP, "xmax": LON0 + (x + 1) * STEP, "ymax": LAT0 + y * STEP}
        rows.append(r)
    f = way(3, [(30, 0, 0), (31, 1, 0)], highway="footway")
    f["bbox"] = rows[0]["bbox"]
    rows.append(f)
    nb = way(4, [(40, 0, 0), (41, 1, 0)], status="incomplete")
    nb["bbox"] = None                                   # the real extract has NULL bbox for incomplete ways
    rows.append(nb)
    pd.DataFrame(rows).to_parquet(tmp_path / "part-00000.parquet")
    near = rg.load_osm_ways(tmp_path, bbox=(LON0 - 0.01, LAT0 - 0.01, LON0 + 0.01, LAT0 + 0.01))
    assert near["osm_way_id"].tolist() == [1]
    assert len(rg.load_osm_ways(tmp_path)) == 3
    assert rg.build_road_graph(near).n_edges == 2
    with pytest.raises(FileNotFoundError):
        rg.load_osm_ways(tmp_path / "nowhere")
