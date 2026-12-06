"""VED pipeline tests. All data is synthetic; nothing reads or writes the real data/ folders."""
import numpy as np
import pandas as pd
import pytest

from src.data import ved_clean as C
from src.data import ved_ingest as I
from src.features import ved_features as F
from src.models import ved_models as M


def vehicles():
    return pd.DataFrame({
        "veh_id": [1, 2, 3, 4], "powertrain": ["ICE", "HEV", "PHEV", "EV"],
        "vehicle_class": ["Car", pd.NA, "Car", "Car"], "transmission_group": ["AUTOMATIC", pd.NA, "CVT", pd.NA],
        "weight_lb": [3000.0, 3500.0, np.nan, 3500.0], "displacement_l": [2.0, 1.8, 1.4, np.nan],
        "n_cylinders": [4.0, 4.0, 4.0, np.nan], "turbo": [False, False, False, False],
    })


def raw_samples(veh=1, trip=10, seconds=60, hz=2, **over):
    n = seconds * hz
    ts = (np.arange(n) * (1000 // hz)).astype("int64")
    df = pd.DataFrame({
        "day_num": 100.5, "veh_id": veh, "trip": trip, "ts_ms": ts,
        "speed_kmh": np.linspace(0, 60, n).astype("float32"), "maf_gs": np.float32(10.0), "rpm": np.float32(1500),
        "abs_load_pct": np.float32(30), "oat_c": np.float32(20), "fuel_rate_lph": np.float32("nan"),
        "hv_current_a": np.float32("nan"), "hv_voltage_v": np.float32("nan"), "hv_soc_pct": np.float32("nan"),
        "ac_kw": np.float32("nan"), "ac_w": np.float32("nan"), "heater_w": np.float32("nan"),
        "lat": np.float32(42.2), "lon": np.float32(-83.7),
        "stft1": np.float32("nan"), "stft2": np.float32("nan"), "ltft1": np.float32("nan"), "ltft2": np.float32("nan"),
    })
    for k, v in over.items():
        df[k] = v
    return df


# ------------------------------------------------------------------ static tables / ingestion helpers
def test_daynum_mapping_and_week_start(tmp_path):
    assert I.daynum_to_datetime([1.0])[0] == pd.Timestamp("2017-11-01")
    assert I.daynum_to_datetime([218.5])[0] == pd.Timestamp("2018-06-06 12:00")
    assert I.week_start(tmp_path / "VED_180606_week.csv").isoformat() == "2018-06-06"


def test_transmission_group_and_no_data_handling():
    assert I._transmission_group("5-SP AUTOMATIC") == "AUTOMATIC"
    assert I._transmission_group("CVT") == "CVT"
    assert I._transmission_group("6-SP AWD MANUAL") == "MANUAL"
    assert pd.isna(I._transmission_group(None))


def test_audit_week_flags_unmapped_vehicle_and_counts_zeros(tmp_path):
    df = pd.concat([raw_samples(veh=1), raw_samples(veh=99, trip=11)], ignore_index=True)
    a = I.audit_week(df, _fake_csv(tmp_path), vehicles())
    assert a["unmapped_vehicles"] == [99]
    assert a["columns"]["speed_kmh"]["zeros"] >= 2 and a["exact_duplicate_rows"] == 0


def _fake_csv(tmp_path):
    p = tmp_path / "VED_180606_week.csv"
    p.write_text("x")
    return p


# ------------------------------------------------------------------ cleaning
def test_zero_fuel_is_preserved_and_not_masked():
    df = raw_samples(veh=3, fuel_rate_lph=np.float32(0.0), rpm=np.float32(0.0), speed_kmh=np.float32(0.0))
    out, masked = C.clean_samples(df, vehicles())
    assert (out["fuel_rate_lph"] == 0).all() and out["fuel_rate_lph"].notna().all()
    assert (out["speed_kmh"] == 0).all()
    assert "fuel_rate_lph" not in masked and "speed_kmh" not in masked


def test_out_of_range_values_become_nan_not_row_drops():
    df = raw_samples(veh=1)
    df.loc[0, "abs_load_pct"] = 22463.0
    df.loc[1, "oat_c"] = -40.0
    df.loc[2, "fuel_rate_lph"] = 83.6
    out, masked = C.clean_samples(df, vehicles())
    assert len(out) == len(df)
    assert pd.isna(out.loc[0, "abs_load_pct"]) and pd.isna(out.loc[1, "oat_c"]) and pd.isna(out.loc[2, "fuel_rate_lph"])
    assert masked["abs_load_pct"] == 1 and masked["oat_c"] == 1 and masked["fuel_rate_lph"] == 1


def test_fuel_proxy_only_for_engine_vehicles_and_matches_formula():
    ice, ev = raw_samples(veh=1, maf_gs=np.float32(14.7 * 745 / 3600 * 5.0)), raw_samples(veh=4, maf_gs=np.float32(10.0))
    o1, _ = C.clean_samples(ice, vehicles())
    o2, _ = C.clean_samples(ev, vehicles())
    assert np.allclose(o1["fuel_lph_maf"], 5.0, rtol=1e-4)
    assert o2["fuel_lph_maf"].isna().all()


def test_battery_power_sign_and_zero_current():
    df = raw_samples(veh=4, hv_voltage_v=np.float32(300.0), hv_current_a=np.float32(-100.0))   # discharging 30 kW
    df.loc[0, "hv_current_a"] = 0.0
    df.loc[1, "hv_current_a"] = 100.0                                                            # regen
    df.loc[2, "hv_voltage_v"] = 0.0                                                              # impossible voltage
    out, _ = C.clean_samples(df, vehicles())
    assert out.loc[5, "batt_kw"] == pytest.approx(30.0)
    assert out.loc[0, "batt_kw"] == 0.0                                                           # zero kept
    assert out.loc[1, "batt_kw"] == pytest.approx(-30.0)
    assert pd.isna(out.loc[2, "batt_kw"])


# ------------------------------------------------------------------ features
def test_acceleration_is_correct_and_does_not_cross_trips():
    rows = []
    for trip, a in ((1, 1.0), (2, -2.0)):
        t = np.arange(30)
        rows.append(pd.DataFrame({"veh_id": 1, "trip": trip, "sec": t, "speed_kmh": (20 / 3.6 + a * t) * 3.6 if a > 0 else (80 / 3.6 + a * t) * 3.6,
                                  "day_num": 1.0}))
    g = F.add_acceleration(pd.concat(rows, ignore_index=True))
    t1, t2 = g[g.trip == 1], g[g.trip == 2]
    assert np.allclose(t1["accel"].iloc[1:-1], 1.0, atol=1e-3)
    assert np.allclose(t2["accel"].iloc[1:-1], -2.0, atol=1e-3)
    assert t1["accel"].iloc[[0, -1]].isna().all() and t2["accel"].iloc[[0, -1]].isna().all()   # no bleed across trips


def test_impossible_acceleration_is_masked():
    g = pd.DataFrame({"veh_id": 1, "trip": 1, "sec": [0, 1, 2, 3], "speed_kmh": [0.0, 0.0, 100.0, 100.0], "day_num": 1.0})
    out = F.add_acceleration(g)
    assert out["accel_masked"].sum() == 2 and out["accel"].isna().all()


def test_windows_require_coverage_and_carry_targets():
    clean, _ = C.clean_samples(raw_samples(veh=1, seconds=60), vehicles())
    g1 = F.to_1hz(clean)
    w = F.to_windows(g1)
    assert len(w) >= 4 and w["n_sec"].min() >= F.MIN_SECONDS
    assert w["fuel_lph_maf"].notna().all()
    assert w["batt_kw"].isna().all()                                   # ICE has no battery data
    sparse = g1[g1["sec"] % 3 == 0]                                    # 4 of 10 seconds -> below coverage
    assert len(F.to_windows(sparse)) == 0


def test_merge_specs_keeps_row_count_and_rejects_unknown_vehicle():
    clean, _ = C.clean_samples(raw_samples(veh=1, seconds=40), vehicles())
    w = F.to_windows(F.to_1hz(clean))
    m = F.merge_specs(w, vehicles())
    assert len(m) == len(w) and (m["powertrain"].astype(str) == "ICE").all()
    with pytest.raises(ValueError):
        F.merge_specs(w.assign(veh_id=77), vehicles())


# ------------------------------------------------------------------ splits / leakage
def synthetic_windows(n_veh=24, per_veh=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(1, n_veh + 1):
        pt = ["ICE", "HEV", "PHEV"][v % 3]
        for i in range(per_veh):
            rows.append({"veh_id": v, "trip": v * 100 + i // 10, "n_sec": 10, "distance_m": 100.0,
                         "start_time": pd.Timestamp("2018-01-01") + pd.Timedelta(days=int(rng.integers(0, 300)), minutes=i),
                         "powertrain": pt, "y": rng.random()})
    d = pd.DataFrame(rows)
    return d.sort_values("start_time").reset_index(drop=True)


@pytest.mark.parametrize("scheme", M.SCHEMES)
def test_splits_have_no_leakage(scheme):
    d = synthetic_windows()
    s = M.make_split(d, scheme)
    M.assert_no_leakage(d, s, scheme)
    assert {"train", "val", "test"} <= set(s.unique())


def test_vehicle_chrono_is_disjoint_in_both_dimensions():
    d = synthetic_windows()
    s = M.make_split(d, "vehicle_chrono")
    tr, te = d[s == "train"], d[s == "test"]
    assert not set(tr.veh_id) & set(te.veh_id)
    assert tr.start_time.max() < te.start_time.min()


def test_vehicle_assignment_is_deterministic_and_stratified():
    d = synthetic_windows()
    a, b = M.assign_vehicle_groups(d, seed=1), M.assign_vehicle_groups(d, seed=1)
    assert a == b
    pts = d.drop_duplicates("veh_id").set_index("veh_id")["powertrain"]
    for pt in ("ICE", "HEV", "PHEV"):
        groups = {a[v] for v in pts.index[pts == pt]}
        assert groups == {"train", "val", "test"}


def test_leakage_check_catches_a_bad_split():
    d = synthetic_windows()
    bad = pd.Series("train", index=d.index)
    bad[d.index[:50]] = "test"          # same vehicles in train and test
    bad[d.index[50:100]] = "val"
    with pytest.raises(AssertionError):
        M.assert_no_leakage(d, bad, "vehicle")


# ------------------------------------------------------------------ metrics
def test_metrics_perfect_and_constant_predictions():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = M.metrics(y, y)
    assert m["mae"] == 0 and m["rmse"] == 0 and m["r2"] == 1
    assert M.metrics(y, np.full(4, y.mean()))["r2"] == pytest.approx(0.0)
    assert M.metrics([1.0], [1.0])["r2"] is None


def test_trip_level_aggregates_per_100km():
    rows = []
    for trip in range(5):
        rows.append(pd.DataFrame({"veh_id": [1], "trip": [trip], "n_sec": [10], "distance_m": [1000.0], "y": [6.0 + trip], "powertrain": ["ICE"]}))
    d = pd.concat(rows, ignore_index=True)
    d = pd.concat([d] * 4, ignore_index=True)   # 4 km per trip
    m = M.trip_level(d, d["y"].to_numpy())
    assert m["mae"] == 0


def test_end_to_end_small_model_run(tmp_path):
    """Learnable synthetic signal: fuel rate grows with speed. Real models must beat the mean baseline on unseen vehicles."""
    rng = np.random.default_rng(1)
    d = synthetic_windows(n_veh=24, per_veh=120)
    for c in M.FEATURES_NUM:
        d[c] = rng.normal(size=len(d))
    d["speed_mean_kmh"] = rng.uniform(0, 100, len(d))
    for c in M.FEATURES_CAT:
        if c not in d:
            d[c] = "Car"
    d["y"] = 0.05 * d["speed_mean_kmh"] + rng.normal(0, 0.2, len(d))
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.dummy import DummyRegressor
    models = {"baseline_mean": DummyRegressor(), "random_forest": RandomForestRegressor(n_estimators=20, min_samples_leaf=5, random_state=0)}
    res = M.evaluate_models(d, M.make_split(d, "vehicle"), "fuel_maf", "vehicle", models=models, save_dir=tmp_path, progress=lambda *_: None)
    assert res["status"] == "ok" and res["best_model_by_val_rmse"] == "random_forest"
    assert res["models"]["random_forest"]["test"]["r2"] > 0.8
    assert res["models"]["baseline_mean"]["test"]["r2"] < 0.05
    assert list(tmp_path.glob("*.joblib"))
