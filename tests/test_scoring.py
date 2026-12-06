"""Tests for src/routing/scoring.py (synthetic segments; a stub predictor for exact arithmetic)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import ved_inference as vi
from src.routing import scoring as sc
from src.routing import segment_features as sf

PROFILE = {"powertrain": "ICE", "vehicle_class": "Car", "transmission_group": "AUTOMATIC",
           "weight_lb": 3500.0, "displacement_l": 2.0, "n_cylinders": 4.0, "turbo": 0.0}


def const_rate(rate):
    return lambda df: np.full(len(df), float(rate))


def segs(lengths, speeds, **extra):
    return pd.DataFrame({"length_m": lengths, "speed_mean_kmh": speeds, **extra})


# ----------------------------------------------------------------------------- arithmetic
def test_time_fuel_co2_arithmetic():
    out = sc.score_segments(segs([1000.0], [36.0]), predictor=const_rate(6.0))
    assert out["travel_time_s"].iloc[0] == pytest.approx(100.0)               # 1 km at 36 km/h
    assert out["fuel_l"].iloc[0] == pytest.approx(6.0 * 100 / 3600)
    assert out["co2_g"].iloc[0] == pytest.approx(6.0 * 100 / 3600 * sc.CO2_G_PER_L_GASOLINE)
    assert bool(out["valid"].iloc[0]) and not bool(out["speed_floored"].iloc[0])


def test_emission_factor_documented_value():
    assert sc.CO2_G_PER_L_GASOLINE == pytest.approx(8887 / 3.78541, rel=1e-3)


def test_input_not_modified():
    s = segs([500.0], [30.0])
    before = s.copy()
    sc.score_segments(s, predictor=const_rate(3))
    pd.testing.assert_frame_equal(s, before)


def test_route_totals():
    r = sc.score_route(segs([1000.0, 2000.0], [36.0, 72.0]), "balanced", predictor=const_rate(6.0))
    t = r.totals
    assert t["complete"] and t["n_segments"] == 2
    assert t["distance_km"] == pytest.approx(3.0) and t["travel_time_min"] == pytest.approx(200 / 60)
    assert t["avg_speed_kmh"] == pytest.approx(3.0 / (200 / 3600))
    assert t["fuel_l"] == pytest.approx(6.0 * 200 / 3600)
    assert t["fuel_l_per_100km"] == pytest.approx(t["fuel_l"] / 3.0 * 100)
    assert t["co2_kg"] == pytest.approx(t["fuel_l"] * sc.CO2_G_PER_L_GASOLINE / 1000)
    assert t["co2_g_per_km"] == pytest.approx(t["co2_kg"] * 1000 / 3.0)
    assert r.segments["cost_share"].sum() == pytest.approx(1.0)


def test_live_distance_share():
    s = segs([1000.0, 3000.0], [30.0, 30.0], live_available=[True, False])
    assert sc.score_route(s, predictor=const_rate(5)).totals["live_distance_share"] == pytest.approx(0.25)


# ----------------------------------------------------------------------------- zero speed / missing / invalid
def test_zero_speed_floored_not_infinite():
    out = sc.score_segments(segs([100.0], [0.0]), predictor=const_rate(1.0))
    assert out["travel_time_s"].iloc[0] == pytest.approx(100 / (sc.MIN_SPEED_KMH / 3.6))
    assert np.isfinite(out["fuel_l"].iloc[0]) and bool(out["speed_floored"].iloc[0])


def test_zero_length_segment_is_valid_zero():
    out = sc.score_segments(segs([0.0], [30.0]), predictor=const_rate(5))
    assert out["travel_time_s"].iloc[0] == 0 and out["fuel_l"].iloc[0] == 0 and bool(out["valid"].iloc[0])


@pytest.mark.parametrize("length,speed", [(np.nan, 30.0), (-5.0, 30.0), (np.inf, 30.0), (100.0, np.nan), (100.0, -1.0)])
def test_invalid_rows_raise_by_default(length, speed):
    with pytest.raises(sc.ScoringInputError, match="invalid"):
        sc.score_route(segs([100.0, length], [30.0, speed]), predictor=const_rate(2))


def test_invalid_rows_flagged_and_totals_not_partial():
    r = sc.score_route(segs([100.0, np.nan, 200.0], [30.0, 30.0, 30.0]), "eco", predictor=const_rate(2), on_invalid="flag")
    assert r.segments["valid"].tolist() == [True, False, True]
    assert np.isnan(r.segments.loc[1, "fuel_l"]) and r.segments.loc[0, "fuel_l"] > 0
    assert not r.totals["complete"] and r.totals["n_invalid_segments"] == 1
    assert np.isnan(r.totals["fuel_l"]) and np.isnan(r.totals["travel_time_min"])
    assert r.segments["cost_share"].isna().all()


def test_non_numeric_values_are_invalid_not_crash():
    s = segs([100.0, "abc"], [30.0, 30.0])
    with pytest.raises(sc.ScoringInputError):
        sc.score_segments(s, predictor=const_rate(1))


def test_bad_predictions_invalid():
    with pytest.raises(sc.ScoringInputError):
        sc.score_segments(segs([100.0], [30.0]), predictor=lambda d: np.array([np.nan]))
    with pytest.raises(sc.ScoringInputError):
        sc.score_segments(segs([100.0], [30.0]), predictor=lambda d: np.array([-1.0]))
    with pytest.raises(sc.ScoringInputError, match="shape"):
        sc.score_segments(segs([100.0, 100.0], [30.0, 30.0]), predictor=lambda d: np.array([1.0]))


def test_structural_input_errors():
    with pytest.raises(sc.ScoringInputError):
        sc.score_segments({"length_m": [1]})
    with pytest.raises(sc.ScoringInputError, match="no rows"):
        sc.score_segments(segs([], []))
    with pytest.raises(sc.ScoringInputError, match="length_m"):
        sc.score_segments(pd.DataFrame({"speed_mean_kmh": [30.0]}))
    with pytest.raises(ValueError, match="on_invalid"):
        sc.score_segments(segs([1.0], [1.0]), predictor=const_rate(1), on_invalid="ignore")


# ----------------------------------------------------------------------------- preferences / ranking
@pytest.mark.parametrize("raw,key", [("Fastest", "fastest"), ("Eco-Friendly", "eco"), (" balanced ", "balanced"), ("ECO", "eco")])
def test_preference_names(raw, key):
    assert sc.normalise_preference(raw) == key


def test_unknown_preference_rejected():
    with pytest.raises(ValueError, match="unknown preference"):
        sc.score_route(segs([100.0], [30.0]), "cheapest", predictor=const_rate(1))
    with pytest.raises(ValueError):
        sc.rank_routes({"a": {}}, "nope")


def _totals(time_min, fuel_l, complete=True):
    return {"complete": complete, "travel_time_min": time_min, "fuel_l": fuel_l, "co2_kg": fuel_l * 2.348, "distance_km": 5.0}


def test_preferences_pick_different_routes():
    routes = {"fast_thirsty": _totals(10, 1.0), "slow_frugal": _totals(14, 0.6), "middle": _totals(11, 0.7)}
    assert sc.rank_routes(routes, "Fastest")["route"].iloc[0] == "fast_thirsty"
    assert sc.rank_routes(routes, "Eco-Friendly")["route"].iloc[0] == "slow_frugal"
    bal = sc.rank_routes(routes, "Balanced")
    assert bal["route"].iloc[0] == "middle" and bal["rank"].tolist() == [1, 2, 3]


def test_single_route_scores_weight_sum_and_incomplete_last():
    one = sc.rank_routes({"a": _totals(10, 1.0)}, "balanced")
    assert one["score"].iloc[0] == pytest.approx(1.0)
    r = sc.rank_routes({"bad": _totals(np.nan, np.nan, complete=False), "ok": _totals(20, 2.0)}, "fastest")
    assert r["route"].tolist() == ["ok", "bad"] and np.isnan(r["rank"].iloc[1])
    assert sc.rank_routes({"bad": _totals(np.nan, np.nan, complete=False)}, "eco")["score"].isna().all()
    with pytest.raises(sc.ScoringInputError):
        sc.rank_routes({}, "eco")


def test_rank_accepts_route_scores():
    a = sc.score_route(segs([1000.0], [60.0]), "fastest", predictor=const_rate(5))
    b = sc.score_route(segs([1000.0], [20.0]), "fastest", predictor=const_rate(2))
    assert sc.rank_routes({"a": a, "b": b}, "fastest")["route"].iloc[0] == "a"


# ----------------------------------------------------------------------------- integration with the real VED model
@pytest.mark.skipif(not vi.DEFAULT_MODEL_PATH.is_file(), reason="trained VED model not present")
def test_end_to_end_with_real_model():
    now = pd.Timestamp("2026-11-13 09:30", tz="Asia/Kolkata")
    osm = pd.DataFrame({"osm_way_id": [1, 2], "highway": ["primary", "residential"], "maxspeed": ["60", None],
                        "length_m": [1500.0, 800.0]})
    feats = sf.build_segment_features(osm, PROFILE, now)
    r = sc.score_route(feats, "balanced")
    t = r.totals
    assert t["complete"] and t["distance_km"] == pytest.approx(2.3)
    assert 0 < t["fuel_l_per_100km"] < 60 and t["co2_kg"] > 0
    assert (r.segments["fuel_rate_lph"] >= 0).all()
