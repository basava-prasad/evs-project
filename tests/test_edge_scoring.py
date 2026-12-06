"""Tests for src/routing/edge_scoring.py: graph edges -> scoring, and split-invariance of fuel / CO2."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import shapely

from src.models import ved_inference as vi
from src.routing import edge_scoring as es
from src.routing import road_graph as rg
from src.routing import scoring as sc

LON0, LAT0, STEP = 77.60, 12.90, 0.001
NOW = pd.Timestamp("2026-11-13 09:30", tz="Asia/Kolkata")
PROFILE = {"powertrain": "ICE", "vehicle_class": "Car", "transmission_group": "AUTOMATIC",
           "weight_lb": 3500.0, "displacement_l": 2.0, "n_cylinders": 4.0, "turbo": 0.0}


def way(wid, nodes, highway="primary", oneway=None, tags=None):
    coords = [(LON0 + dx * STEP, LAT0 + dy * STEP) for _, dx, dy in nodes]
    return {"osm_way_id": wid, "highway": highway, "oneway": oneway, "access": None, "lanes": None, "name": None,
            "tags": tags if tags is not None else [("highway", highway), ("maxspeed", "60")],
            "node_refs": np.array([n for n, _, _ in nodes]), "geometry": shapely.to_wkb(shapely.linestrings(coords)),
            "geometry_status": "complete"}


def graph(*ways, live=None):
    return rg.build_road_graph(pd.DataFrame(list(ways)), live=live, now=NOW)


def live(wid=1, **over):
    row = {"osm_way_id": wid, "status": "ok", "current_speed_kmph": 24.0, "free_flow_speed_kmph": 50.0,
           "speed_ratio": 0.48, "road_closure": False,
           "fetched_at_utc": NOW.tz_convert("UTC") - pd.Timedelta(minutes=1)}
    row.update(over)
    return pd.DataFrame([row])


def rate_by_speed(df):
    """Deterministic stand-in for the model: depends only on way features (like the real model)."""
    return 1.0 + 0.05 * df["speed_mean_kmh"].to_numpy()


LINE = [(i + 1, i, 0) for i in range(5)]               # nodes 1..5 along a latitude line, 4 edges per direction


# ----------------------------------------------------------------------------- adapter basics
def test_one_row_per_edge_with_original_way_id_and_edge_length():
    g = graph(way(7, LINE, oneway="yes"), way(8, [(5, 4, 0), (6, 5, 0)], oneway="yes"))
    f = es.edge_feature_table(g, PROFILE, NOW)
    assert len(f) == g.n_edges == 5                                    # edges are NOT collapsed per way
    assert set(f["osm_way_id"]) == {7, 8} and (f["osm_way_id"] == g.edges["osm_way_id"].to_numpy()).all()
    np.testing.assert_allclose(f["length_m"], g.edges["length_m"])    # each edge keeps its own length
    assert (f["edge_index"] == np.arange(5)).all()
    assert {"speed_mean_kmh", "accel_std", "weight_lb", "powertrain", "live_available"} <= set(f.columns)


def test_features_match_scoring_requirements():
    f = es.edge_feature_table(graph(way(1, LINE)), PROFILE, NOW)
    out = sc.score_segments(f, predictor=lambda d: rate_by_speed(d))
    assert out["valid"].all()


def test_live_reading_attached_by_original_way_id_to_all_its_edges():
    g = graph(way(1, LINE, oneway="yes"), way(2, [(5, 4, 0), (6, 5, 0)], oneway="yes"), live=live(wid=1))
    f = es.edge_feature_table(g, PROFILE, NOW)
    w1, w2 = f[f["osm_way_id"] == 1], f[f["osm_way_id"] == 2]
    assert w1["live_available"].all() and (w1["speed_mean_kmh"] == 24.0).all() and (w1["speed_source"] == "live_tomtom").all()
    assert not w2["live_available"].any() and (w2["speed_source"] == "osm_maxspeed").all()
    assert (w2["speed_mean_kmh"] == 60.0).all() and w2["speed_ratio"].isna().all()   # not invented


def test_edge_selection_by_path_positions_and_repeats():
    g = graph(way(1, LINE, oneway="yes"))
    p = g.find_connected_path(1, 5)
    assert len(es.edge_feature_table(g, PROFILE, NOW, p)) == 4
    assert es.edge_feature_table(g, PROFILE, NOW, [2, 0, 2])["edge_index"].tolist() == [2, 0, 2]
    with pytest.raises(es.EdgeScoringError):
        es.edge_feature_table(g, PROFILE, NOW, [99])
    with pytest.raises(es.EdgeScoringError, match="no edges"):
        es.edge_feature_table(g, PROFILE, NOW, [])


# ----------------------------------------------------------------------------- split invariance
@pytest.mark.parametrize("lv", [None, live(wid=1)])
def test_whole_way_equals_sum_of_edges(lv):
    split = graph(way(1, LINE, oneway="yes"), live=lv)                  # 4 edges
    whole = graph(way(1, [(1, 0, 0), (5, 4, 0)], oneway="yes"), live=lv)  # same road, 1 edge
    a = es.score_edges(split, PROFILE, NOW, split.find_connected_path(1, 5), predictor=rate_by_speed)
    b = es.score_edges(whole, PROFILE, NOW, whole.find_connected_path(1, 5), predictor=rate_by_speed)
    assert a.totals["n_segments"] == 4 and b.totals["n_segments"] == 1
    for k in ("distance_km", "travel_time_min", "fuel_l", "co2_kg", "fuel_l_per_100km"):
        assert a.totals[k] == pytest.approx(b.totals[k], rel=1e-6), k


def test_sum_of_edges_equals_whole_way_from_total_length_exactly():
    g = graph(way(1, LINE, oneway="yes"), live=live(wid=1))
    r = es.score_edges(g, PROFILE, NOW, g.find_connected_path(1, 5), predictor=rate_by_speed)
    total_len = r.segments["length_m"].sum()
    whole = pd.DataFrame({"length_m": [total_len], "speed_mean_kmh": [24.0]})
    w = sc.score_segments(whole, predictor=lambda d: np.array([rate_by_speed(whole.iloc[:1].assign())[0]]))
    assert r.segments["fuel_l"].sum() == pytest.approx(w["fuel_l"].iloc[0], rel=1e-12)
    assert r.segments["co2_g"].sum() == pytest.approx(w["co2_g"].iloc[0], rel=1e-12)
    assert r.segments["travel_time_s"].sum() == pytest.approx(w["travel_time_s"].iloc[0], rel=1e-12)


def test_model_called_once_per_way_not_per_edge():
    g = graph(way(1, LINE, oneway="yes"), way(2, [(5, 4, 0), (6, 5, 0)], oneway="yes"))
    seen = []

    def spy(df):
        seen.append(len(df))
        return rate_by_speed(df)

    es.score_edges(g, PROFILE, NOW, predictor=spy)
    assert seen == [2]                                                  # 5 edges, 2 ways


def test_different_ways_keep_their_own_rates():
    g = graph(way(1, LINE, oneway="yes"), way(2, [(5, 4, 0), (6, 5, 0)], oneway="yes"), live=live(wid=1))
    r = es.score_edges(g, PROFILE, NOW, predictor=rate_by_speed).segments
    assert r.loc[r["osm_way_id"] == 1, "fuel_rate_lph"].nunique() == 1
    assert r.loc[r["osm_way_id"] == 1, "fuel_rate_lph"].iloc[0] == pytest.approx(1.0 + 0.05 * 24)
    assert r.loc[r["osm_way_id"] == 2, "fuel_rate_lph"].iloc[0] == pytest.approx(1.0 + 0.05 * 60)


@pytest.mark.skipif(not vi.DEFAULT_MODEL_PATH.is_file(), reason="trained VED model not present")
@pytest.mark.parametrize("lv", [None, live(wid=1), live(wid=1, current_speed_kmph=0.0)])
def test_split_invariance_with_real_model(lv):
    split = graph(way(1, LINE, oneway="yes"), live=lv)
    whole = graph(way(1, [(1, 0, 0), (5, 4, 0)], oneway="yes"), live=lv)
    a = es.score_edges(split, PROFILE, NOW, split.find_connected_path(1, 5))
    b = es.score_edges(whole, PROFILE, NOW, whole.find_connected_path(1, 5))
    for k in ("fuel_l", "co2_kg", "travel_time_min"):
        assert np.isfinite(a.totals[k]) and a.totals[k] == pytest.approx(b.totals[k], rel=1e-6), k


# ----------------------------------------------------------------------------- zero speed
def test_zero_speed_edges_finite_flagged_and_counted():
    g = graph(way(1, LINE, oneway="yes"), live=live(wid=1, current_speed_kmph=0.0))
    f = es.edge_feature_table(g, PROFILE, NOW)
    assert (f["speed_mean_kmh"] == 0).all() and f["live_available"].all()          # real standstill kept, not dropped
    r = es.score_edges(g, PROFILE, NOW, predictor=rate_by_speed)
    assert r.segments["speed_floored"].all() and r.totals["n_speed_floored"] == 4
    assert np.isfinite(r.segments[["travel_time_s", "fuel_l", "co2_g"]].to_numpy()).all()
    expected_t = r.segments["length_m"].sum() / (sc.MIN_SPEED_KMH / 3.6)
    assert r.totals["travel_time_min"] * 60 == pytest.approx(expected_t)
    assert r.totals["complete"] and r.totals["avg_speed_kmh"] == pytest.approx(sc.MIN_SPEED_KMH)


def test_standstill_costs_more_than_free_flow_not_less():
    jam = es.score_edges(graph(way(1, LINE, oneway="yes"), live=live(wid=1, current_speed_kmph=0.0)),
                         PROFILE, NOW, predictor=lambda d: np.full(len(d), 1.5))
    free = es.score_edges(graph(way(1, LINE, oneway="yes")), PROFILE, NOW, predictor=lambda d: np.full(len(d), 6.0))
    assert jam.totals["travel_time_min"] > 10 * free.totals["travel_time_min"]
    assert jam.totals["fuel_l"] > free.totals["fuel_l"]


def test_zero_length_edge_scores_zero_without_error():
    g = graph(way(1, [(1, 0, 0), (2, 0, 0), (3, 1, 0)], oneway="yes"))             # nodes 1,2 at the same place
    r = es.score_edges(g, PROFILE, NOW, predictor=rate_by_speed)
    assert r.segments["fuel_l"].iloc[0] == 0 and r.totals["complete"]


# ----------------------------------------------------------------------------- error paths
def test_bad_predictor_output_rejected():
    g = graph(way(1, LINE, oneway="yes"))
    with pytest.raises(es.EdgeScoringError, match="shape"):
        es.score_edges(g, PROFILE, NOW, predictor=lambda d: np.array([1.0, 2.0, 3.0]))
    with pytest.raises(sc.ScoringInputError):
        es.score_edges(g, PROFILE, NOW, predictor=lambda d: np.full(len(d), np.nan))


def test_incomplete_vehicle_profile_rejected():
    with pytest.raises(ValueError, match="vehicle profile lacks"):
        es.score_edges(graph(way(1, LINE)), {"powertrain": "ICE"}, NOW, predictor=rate_by_speed)
