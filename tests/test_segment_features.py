"""Tests for src/routing/segment_features.py (synthetic data only; nothing is written to data/)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import ved_inference as vi
from src.models.ved_models import FEATURES_CAT, FEATURES_NUM
from src.routing import segment_features as sf

NOW = pd.Timestamp("2026-11-13 09:30", tz="Asia/Kolkata")
PROFILE = {"powertrain": "ICE", "vehicle_class": "Car", "transmission_group": "AUTOMATIC",
           "weight_lb": 3500.0, "displacement_l": 2.0, "n_cylinders": 4.0, "turbo": 0.0}


def osm_df():
    return pd.DataFrame({
        "osm_way_id": [1, 2, 3, 4, 5],
        "highway": ["primary", "residential", "footway", "trunk", None],
        "maxspeed": ["60", None, None, "none", None],
        "lanes": ["2", None, None, "3", None],
    })


def live_df(**over):
    row = {"osm_way_id": 1, "status": "ok", "current_speed_kmph": 22.0, "free_flow_speed_kmph": 45.0,
           "speed_ratio": 0.49, "road_closure": False,
           "fetched_at_utc": NOW.tz_convert("UTC") - pd.Timedelta(minutes=2)}
    row.update(over)
    return pd.DataFrame([row])


def test_all_model_features_generated_and_valid():
    f = sf.build_segment_features(osm_df(), PROFILE, NOW, live_df())
    for c in vi.DRIVING_FEATURES + list(PROFILE):
        assert c in f.columns
    bundle = {"features_numeric": FEATURES_NUM, "features_categorical": FEATURES_CAT}
    X = vi.validate_features(f, bundle)                    # passes the inference validator unchanged
    assert list(X.columns) == FEATURES_NUM + FEATURES_CAT


def test_non_drivable_dropped_and_option():
    assert 3 not in set(sf.build_segment_features(osm_df(), PROFILE, NOW)["osm_way_id"])
    assert 3 in set(sf.build_segment_features(osm_df(), PROFILE, NOW, include_non_drivable=True)["osm_way_id"])


def test_live_speed_used_and_labelled():
    f = sf.build_segment_features(osm_df(), PROFILE, NOW, live_df()).set_index("osm_way_id")
    assert f.loc[1, "speed_mean_kmh"] == 22.0 and f.loc[1, "speed_source"] == "live_tomtom"
    assert bool(f.loc[1, "live_available"])
    assert f.loc[1, "speed_ratio"] == pytest.approx(0.49)
    assert f.loc[1, "live_age_s"] == pytest.approx(120, abs=1)


def test_missing_live_never_invented():
    f = sf.build_segment_features(osm_df(), PROFILE, NOW, live=None).set_index("osm_way_id")
    assert not f["live_available"].any()
    assert f["speed_ratio"].isna().all() and f["live_age_s"].isna().all()
    assert f.loc[1, "speed_source"] == "osm_maxspeed" and f.loc[1, "speed_mean_kmh"] == 60.0
    assert f.loc[2, "speed_source"] == "highway_default"
    assert f.loc[2, "speed_mean_kmh"] == sf.HIGHWAY_DEFAULT_KMH["residential"]
    assert f.loc[4, "speed_source"] == "highway_default"        # maxspeed 'none' is not a number
    assert 5 not in f.index                                      # unknown highway type is not assumed drivable
    g = sf.build_segment_features(osm_df(), PROFILE, NOW, include_non_drivable=True).set_index("osm_way_id")
    assert g.loc[5, "speed_mean_kmh"] == sf.FALLBACK_DEFAULT_KMH


def test_empty_live_frame_is_safe():
    f = sf.build_segment_features(osm_df(), PROFILE, NOW, live=live_df().iloc[0:0])
    assert not f["live_available"].any()


@pytest.mark.parametrize("over", [
    {"status": "error"}, {"road_closure": True}, {"current_speed_kmph": np.nan}, {"current_speed_kmph": -3.0},
    {"fetched_at_utc": NOW.tz_convert("UTC") - pd.Timedelta(hours=3)},          # stale
    {"fetched_at_utc": NOW.tz_convert("UTC") + pd.Timedelta(hours=1)},          # from the future
    {"fetched_at_utc": pd.NaT},
])
def test_unusable_live_rows_ignored(over):
    f = sf.build_segment_features(osm_df(), PROFILE, NOW, live_df(**over)).set_index("osm_way_id")
    assert not bool(f.loc[1, "live_available"]) and f.loc[1, "speed_source"] == "osm_maxspeed"
    assert np.isnan(f.loc[1, "speed_ratio"])


def test_zero_speed_live_reading_is_a_real_standstill():
    f = sf.build_segment_features(osm_df(), PROFILE, NOW, live_df(current_speed_kmph=0.0)).set_index("osm_way_id")
    assert bool(f.loc[1, "live_available"]) and f.loc[1, "speed_mean_kmh"] == 0.0 and f.loc[1, "frac_stopped"] == 1.0


def test_latest_reading_per_way_wins():
    old = live_df(current_speed_kmph=10.0, fetched_at_utc=NOW.tz_convert("UTC") - pd.Timedelta(minutes=10))
    new = live_df(current_speed_kmph=30.0)
    f = sf.build_segment_features(osm_df(), PROFILE, NOW, pd.concat([new, old])).set_index("osm_way_id")
    assert f.loc[1, "speed_mean_kmh"] == 30.0


def test_future_departure_still_rejects_old_readings():
    depart = NOW + pd.Timedelta(hours=2)
    stale = live_df(fetched_at_utc=NOW.tz_convert("UTC") - pd.Timedelta(minutes=20))
    assert not sf.build_segment_features(osm_df(), PROFILE, depart, stale, now=NOW)["live_available"].any()
    fresh = sf.build_segment_features(osm_df(), PROFILE, depart, live_df(), now=NOW).set_index("osm_way_id")
    assert bool(fresh.loc[1, "live_available"]) and fresh.loc[1, "hour"] == pytest.approx(11.5)


def test_departure_fields_and_timezone():
    utc = pd.Timestamp("2026-11-13 04:00", tz="UTC")              # 09:30 IST, a Friday
    f = sf.build_segment_features(osm_df(), PROFILE, utc)
    assert (f["hour"] == 9.5).all() and (f["dow"] == 4).all() and (f["month"] == 11).all()


def test_vehicle_spec_added_and_validated():
    f = sf.build_segment_features(osm_df(), PROFILE, NOW)
    assert (f["weight_lb"] == 3500.0).all() and (f["powertrain"] == "ICE").all()
    with pytest.raises(ValueError, match="vehicle profile lacks"):
        sf.build_segment_features(osm_df(), {"powertrain": "ICE"}, NOW)


def test_estimated_features_monotone_and_bounded():
    e = sf.estimate_window_features(np.array([0, 3, 10, 30, 60, 100, 500.0]))
    assert e["frac_stopped"].between(0, 1).all() and (e["speed_max_kmh"] >= e["speed_mean_kmh"]).all()
    assert e["frac_stopped"].iloc[0] == 1.0 and e["frac_stopped"].is_monotonic_decreasing
    assert e["speed_mean_kmh"].iloc[-1] == sf.MAX_SPEED_KMH           # clamped, not extrapolated
    assert e["speed_std_kmh"].iloc[-1] == pytest.approx(sf._SPEED_PROFILE[-1, 1])


@pytest.mark.parametrize("raw,exp", [("50", 50.0), ("30 mph", 48.28), ("40 km/h", 40.0), ("none", np.nan),
                                     ("IN:urban", np.nan), (None, np.nan), ("0", np.nan), ("999", np.nan)])
def test_parse_maxspeed(raw, exp):
    got = sf.parse_maxspeed(raw)
    assert (np.isnan(got) and np.isnan(exp)) or got == pytest.approx(exp, abs=0.01)


def test_maxspeed_read_from_osm_tags_column():
    osm = pd.DataFrame({"osm_way_id": [9], "highway": ["primary"],
                        "tags": [[("highway", "primary"), ("maxspeed", "45")]]})
    assert sf.osm_attributes(osm)["maxspeed_kmh"].iloc[0] == 45.0


def test_missing_required_columns():
    with pytest.raises(ValueError, match="osm_way_id"):
        sf.osm_attributes(pd.DataFrame({"highway": ["primary"]}))
    with pytest.raises(ValueError, match="current_speed_kmph"):
        sf.usable_live_speeds(pd.DataFrame({"osm_way_id": [1]}))


@pytest.mark.skipif(not vi.DEFAULT_MODEL_PATH.is_file(), reason="trained VED model not present")
def test_end_to_end_with_real_model():
    f = sf.build_segment_features(osm_df(), PROFILE, NOW, live_df())
    pred = vi.predict_rate(f)
    assert pred.shape == (len(f),) and np.isfinite(pred).all() and (pred >= 0).all()
