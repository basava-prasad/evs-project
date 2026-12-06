"""ML dataset preparation: schema validation, cleaning, leakage-free features, time-based split, live-store integration.

All data here is synthetic and lives in tmp_path. Nothing reads or writes the real data/ folders and no network is used.
"""
import hashlib
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.data import traffic_cleaning as C
from src.data import traffic_schema as S
from src.data.live_traffic import history as H
from src.features import splits as SP
from src.features import traffic_features as F
from src.features import traffic_pipeline as P

ROADS = list(S.KAGGLE_ROAD_AREA)


# =========================================================================== synthetic data builders
def kaggle_raw(n_days=120, seed=0, start="2022-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    base = {r: 30 + 1.5 * i for i, r in enumerate(ROADS)}                    # location effect only
    for d in pd.date_range(start, periods=n_days):
        for r in rng.choice(ROADS, size=10, replace=False):
            vol = int(rng.integers(5_000, 60_000))
            rows.append({"Date": d.strftime("%Y-%m-%d"), "Area Name": S.KAGGLE_ROAD_AREA[r], "Road/Intersection Name": r,
                         "Traffic Volume": vol, "Average Speed": float(max(20.0, rng.normal(base[r], 6))),
                         "Travel Time Index": float(rng.uniform(1.0, 1.5)), "Congestion Level": float(rng.uniform(5, 100)),
                         "Road Capacity Utilization": float(rng.uniform(20, 100)), "Incident Reports": int(rng.integers(0, 5)),
                         "Environmental Impact": 0.002 * vol + 50, "Public Transport Usage": float(rng.uniform(10, 80)),
                         "Traffic Signal Compliance": float(rng.uniform(60, 100)), "Parking Usage": float(rng.uniform(50, 100)),
                         "Pedestrian and Cyclist Count": int(rng.integers(66, 243)),
                         "Weather Conditions": str(rng.choice(["Clear", "Rain", "Fog", "Windy", "Overcast"])),
                         "Roadwork and Construction Activity": str(rng.choice(["Yes", "No"]))})
    return pd.DataFrame(rows)


def tiny_clean_kaggle():
    return C.clean_kaggle(kaggle_raw(60))[0]


T0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
LOCS = ["loc-a", "loc-b", "loc-c"]


def live_reading(loc, when, ratio, free=50.0, status="ok", run_id="r"):
    cur = ratio * free
    d = {"location": loc, "location_id": loc, "status": status, "fetched_at": when.isoformat(timespec="seconds"),
         "area": "A", "kind": "road", "osm_way_id": 1, "osm_name": "R", "highway": "primary", "lat": 12.95, "lon": 77.6}
    if status == "ok":
        d.update(current_speed_kmph=cur, free_flow_speed_kmph=free, current_travel_time_s=100.0, free_flow_travel_time_s=50.0,
                 confidence=0.95, road_closure=False, frc="FRC2", segment_points=3, congestion_index=1 - ratio, speed_ratio=ratio,
                 delay_s=50.0, congestion_level="light")
    return d


def write_live_run(root, when, ratio_fn=lambda loc, when: 0.7, locs=LOCS):
    reg = pd.DataFrame({"location_id": locs, "location": locs, "area": "A", "kind": "road"})
    rows = [live_reading(l, when + timedelta(seconds=i), ratio_fn(l, when)) for i, l in enumerate(locs)]
    df = H.to_run_frame(pd.DataFrame(rows), reg, H.new_run_id(), when)
    return H.write_run(df, df.run_id.iloc[0], when, root)


def seed_live_store(root, days=20, per_day=4, locs=LOCS, ratio_fn=None, start=T0):
    pd.DataFrame({"location_id": locs}).to_csv(root / "query_points.csv", index=False) if (root.mkdir(parents=True, exist_ok=True) or True) else None
    rng = np.random.default_rng(1)
    fn = ratio_fn or (lambda loc, when: float(np.clip(0.75 + 0.1 * np.sin(when.hour / 24 * 2 * np.pi) + rng.normal(0, 0.03), 0.2, 1.1)))
    for d in range(days):
        for k in range(per_day):
            write_live_run(root, start + timedelta(days=d, hours=k * 24 // per_day), fn, locs)


def digests(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in H.run_files(root)}


# =========================================================================== 1. Kaggle schema validation
def test_valid_kaggle_frame_passes():
    rep = S.validate_kaggle_raw(kaggle_raw(40))
    assert rep.passed and not rep.errors


@pytest.mark.parametrize("mutate,check", [
    (lambda d: d.drop(columns=["Average Speed"]), "required_columns"),
    (lambda d: d.assign(**{"Average Speed": d["Average Speed"].where(d.index != 3)}), "nulls"),
    (lambda d: d.assign(**{"Average Speed": d["Average Speed"].where(d.index != 3, 999.0)}), "range"),
    (lambda d: d.assign(**{"Weather Conditions": d["Weather Conditions"].where(d.index != 3, "Snow")}), "allowed_values"),
    (lambda d: d.assign(Date=d["Date"].where(d.index != 3, "05/01/2022")), "date_format"),
    (lambda d: pd.concat([d, d.iloc[[0]]], ignore_index=True), "unique_key"),
    (lambda d: d.assign(**{"Area Name": d["Area Name"].where(d.index != 3, "Whitefield")}), "road_area_consistent"),
    (lambda d: d.assign(**{"Road/Intersection Name": d["Road/Intersection Name"].where(d.index != 3, "Nowhere Road")}), "known_roads"),
    (lambda d: d.assign(**{"Incident Reports": d["Incident Reports"].astype(float).where(d.index != 3, 1.5)}), "integer"),
])
def test_kaggle_validator_catches_each_defect(mutate, check):
    rep = S.validate_kaggle_raw(mutate(kaggle_raw(40)))
    assert not rep.passed and check in {i["check"] for i in rep.errors}


def test_kaggle_validator_warns_about_saturation_floor_and_sparse_panel():
    d = kaggle_raw(40)
    d["Congestion Level"] = 100.0
    d["Average Speed"] = 20.0
    checks = {i["check"] for i in S.validate_kaggle_raw(d).warnings}
    assert {"saturation", "floor", "panel_completeness"} <= checks


# =========================================================================== 2. live schema validation
def live_frame(n=6):
    root_rows = []
    reg = pd.DataFrame({"location_id": LOCS, "location": LOCS})
    for i in range(n):
        when = T0 + timedelta(hours=i)
        rows = [live_reading(l, when + timedelta(seconds=j), 0.7) for j, l in enumerate(LOCS)]
        root_rows.append(H.to_run_frame(pd.DataFrame(rows), reg, "rid", when))
    return pd.concat(root_rows, ignore_index=True)


NOW = pd.Timestamp("2026-06-01", tz="UTC")


def test_live_validator_accepts_good_readings():
    rep, valid, _ = S.validate_live_runs(live_frame(), set(LOCS), now=NOW)
    assert rep.passed and valid.all()


@pytest.mark.parametrize("col,val,why", [
    ("fetched_at_utc", "2200-01-01T00:00:00+00:00", "future"),
    ("current_speed_kmph", 999.0, "outside 0-200"),
    ("free_flow_speed_kmph", 0.0, "free-flow"),
    ("schema_version", 7, "schema_version"),
    ("lon", 10.0, "outside the Bengaluru"),
    ("location_id", "unknown-loc", "not in query_points"),
    ("speed_ratio", 0.1, "does not equal"),
    ("confidence", 3.0, "confidence"),
    ("congestion_level", "gridlock", "congestion_level"),
])
def test_live_validator_flags_bad_rows_without_touching_others(col, val, why):
    df = live_frame()
    df.loc[2, col] = val
    rep, valid, reason = S.validate_live_runs(df, set(LOCS), now=NOW)
    assert not valid[2] and why in reason[2] and valid.drop(2).all()


def test_live_validator_schema_level_failures():
    rep, valid, _ = S.validate_live_runs(live_frame().drop(columns=["speed_ratio"]), set(LOCS), now=NOW)
    assert not rep.passed and not valid.any()
    df = pd.concat([live_frame(), live_frame().iloc[[0]]], ignore_index=True)       # exact duplicate reading
    rep, valid, reason = S.validate_live_runs(df, set(LOCS), now=NOW)
    assert not valid.iloc[-1] and "duplicate" in reason.iloc[-1]
    failed = live_frame()
    failed.loc[0, "status"] = "TomTomRequestError"
    rep, valid, _ = S.validate_live_runs(failed, set(LOCS), now=NOW)
    assert any(i["check"] == "failed_reading" for i in rep.warnings) and rep.passed


# =========================================================================== 3. cleaning
def test_clean_kaggle_types_flags_and_does_not_mutate_input():
    raw = kaggle_raw(30)
    snapshot = raw.copy(deep=True)
    clean, act = C.clean_kaggle(raw)
    pd.testing.assert_frame_equal(raw, snapshot)                                    # input untouched
    assert {"date", "location", "location_id", "average_speed", "roadwork"} <= set(clean.columns)
    assert clean["roadwork"].dtype == bool and str(clean["date"].dtype).startswith("datetime64")
    assert clean["date"].is_monotonic_increasing and clean["location_id"].str.match(r"^[a-z0-9-]+$").all()
    assert act["environmental_impact_vs_volume"]["max_abs_residual"] < 1e-6 and act["rows_in"] == act["rows_out"]
    capped = clean[clean.flag_congestion_capped]
    assert (capped.congestion_level == 100).all()                                   # flagged values are kept, not "fixed"


def test_clean_kaggle_drops_duplicate_keys():
    raw = pd.concat([kaggle_raw(10), kaggle_raw(10).iloc[[0]]], ignore_index=True)
    clean, act = C.clean_kaggle(raw)
    assert act["duplicate_date_location_dropped"] == 1 and not clean.duplicated(["date", "location_id"]).any()


def test_clean_live_keeps_only_valid_ok_readings_and_counts_the_rest():
    df = live_frame()
    df.loc[0, "status"] = "TomTomRequestError"
    df.loc[1, "current_speed_kmph"] = 999.0
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    rep, valid, reason = S.validate_live_runs(df, set(LOCS), now=NOW)
    clean, act = C.clean_live(df, valid, reason)
    assert act["failed_readings"] == 1 and act["quarantined_invalid_ok_readings"] >= 1 and len(clean) == len(df) - 3
    assert clean["fetched_at_utc"].is_monotonic_increasing and not clean.duplicated(["location_id", "fetched_at_utc"]).any()


# =========================================================================== 4. time split + leakage checks
def test_cutoffs_split_and_keep_a_timestamp_together():
    t = pd.Series(pd.date_range("2024-01-01", periods=100)).repeat(3).reset_index(drop=True)   # 3 rows per day
    cut = SP.compute_cutoffs(t, 0.7, 0.15)
    label = SP.assign_split(t, cut)
    assert (label == "train").sum() == 210 and (label == "val").sum() == 45 and (label == "test").sum() == 45
    assert label.groupby(t).nunique().max() == 1                                    # one date never straddles two splits
    df = pd.DataFrame({"t": t})
    SP.check_no_leakage(SP.split_frame(df, "t", cut), "t")


def test_purge_gap_removes_rows_between_splits():
    t = pd.Series(pd.date_range("2024-01-01", periods=100))
    cut = SP.compute_cutoffs(t, 0.7, 0.15, gap=pd.Timedelta(days=3))
    label = SP.assign_split(t, cut)
    assert (label == "purged").sum() == 6                                           # 3 days after train and 3 after val
    parts = SP.split_frame(pd.DataFrame({"t": t}), "t", cut)
    SP.check_no_leakage(parts, "t", cut.gap)
    assert parts["val"].t.min() - parts["train"].t.max() > pd.Timedelta(days=3)


def test_leakage_checker_rejects_bad_splits():
    d = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=30)})
    good = SP.split_frame(d, "t", SP.compute_cutoffs(d.t))
    SP.check_no_leakage(good, "t")
    with pytest.raises(SP.SplitLeakageError):                                       # random (shuffled) split
        sh = d.sample(frac=1, random_state=0)
        SP.check_no_leakage({"train": sh.iloc[:20], "val": sh.iloc[20:25], "test": sh.iloc[25:]}, "t")
    with pytest.raises(SP.SplitLeakageError):                                       # a timestamp (and its rows) in two splits
        SP.check_no_leakage({"train": d.iloc[:20], "val": d.iloc[19:25], "test": d.iloc[25:]}, "t")
    with pytest.raises(SP.SplitLeakageError):                                       # empty split
        SP.check_no_leakage({"train": d.iloc[:20], "val": d.iloc[20:], "test": d.iloc[:0]}, "t")
    with pytest.raises(SP.SplitLeakageError):                                       # gap violated
        SP.check_no_leakage(good, "t", gap=pd.Timedelta(days=10))
    with pytest.raises(ValueError):
        SP.compute_cutoffs(pd.Series(pd.date_range("2024-01-01", periods=2)))


# =========================================================================== 5. features never see the future
def _hist_cols():
    return ["prev_speed", "days_since_prev", "road_mean_speed_to_date", "n_prev_obs"]


def test_kaggle_history_features_equal_a_recomputation_from_strictly_earlier_rows():
    clean = tiny_clean_kaggle()
    feats = F.build_kaggle_features(clean)
    for _, r in feats.sample(60, random_state=1).iterrows():
        past = clean[(clean.location_id == r.location_id) & (clean.date < r.date)].sort_values("date")
        if past.empty:
            assert pd.isna(r.prev_speed) and r.n_prev_obs == 0
            continue
        assert r.prev_speed == pytest.approx(past.average_speed.iloc[-1])
        assert r.road_mean_speed_to_date == pytest.approx(past.average_speed.mean())
        assert r.n_prev_obs == len(past) and r.days_since_prev == (r.date - past.date.iloc[-1]).days


def test_changing_the_future_never_changes_earlier_features_kaggle():
    clean = tiny_clean_kaggle()
    base = F.build_kaggle_features(clean)
    cut = clean.date.sort_values().iloc[len(clean) // 2]
    tampered = clean.copy()
    tampered.loc[tampered.date > cut, "average_speed"] += 1000                       # rewrite the future
    after = F.build_kaggle_features(tampered)
    key = ["date", "location_id"]
    a = base[base.date <= cut].set_index(key)[_hist_cols()]
    b = after[after.date <= cut].set_index(key)[_hist_cols()]
    pd.testing.assert_frame_equal(a, b)


def _live_clean(days=3, per_day=24, ratio_fn=None):
    rows = []
    rng = np.random.default_rng(3)
    for d in range(days):
        for k in range(per_day):
            when = T0 + timedelta(days=d, hours=k * 24 / per_day)
            for j, loc in enumerate(LOCS):
                r = ratio_fn(loc, when) if ratio_fn else float(np.clip(0.7 + rng.normal(0, 0.05), 0.2, 1.1))
                rows.append({**live_reading(loc, when + timedelta(seconds=j), r), "fetched_at_utc": pd.Timestamp(when + timedelta(seconds=j)),
                             "collected_at_utc": pd.Timestamp(when), "speed_ratio": r, "free_flow_speed_kmph": 50.0})
    return pd.DataFrame(rows)


LIVE_HIST = ["speed_ratio_lag1", "speed_ratio_roll2h_mean", "speed_ratio_roll2h_n", "speed_ratio_lag_1day", "minutes_since_prev"]


def test_live_history_features_use_only_earlier_readings():
    clean = _live_clean()
    feats = F.build_live_features(clean)
    for _, r in feats.sample(80, random_state=2).iterrows():
        past = clean[(clean.location_id == r.location_id) & (clean.fetched_at_utc < r.fetched_at_utc)].sort_values("fetched_at_utc")
        if past.empty:
            assert pd.isna(r.speed_ratio_lag1) and r.speed_ratio_roll2h_n == 0
            continue
        gap_min = (r.fetched_at_utc - past.fetched_at_utc.iloc[-1]).total_seconds() / 60
        assert r.minutes_since_prev == pytest.approx(gap_min)
        window = past[past.fetched_at_utc > r.fetched_at_utc - pd.Timedelta(F.ROLL_WINDOW)]
        assert r.speed_ratio_roll2h_n == len(window)
        if len(window):
            assert r.speed_ratio_roll2h_mean == pytest.approx(window.speed_ratio.mean())
        if not pd.isna(r.speed_ratio_lag_1day):                                      # the day lag is a reading ~24 h earlier
            day = clean[(clean.location_id == r.location_id) & ((clean.fetched_at_utc - (r.fetched_at_utc - pd.Timedelta(days=1))).abs() <= F.DAY_LAG_TOLERANCE)]
            assert r.speed_ratio_lag_1day in set(day.speed_ratio)


def test_changing_the_future_never_changes_earlier_features_live():
    clean = _live_clean()
    base = F.build_live_features(clean)
    cut = clean.fetched_at_utc.sort_values().iloc[len(clean) // 2]
    tampered = clean.copy()
    tampered.loc[tampered.fetched_at_utc > cut, "speed_ratio"] = 9.99
    after = F.build_live_features(tampered)
    key = ["fetched_at_utc", "location_id"]
    pd.testing.assert_frame_equal(base[base.fetched_at_utc <= cut].set_index(key)[LIVE_HIST],
                                  after[after.fetched_at_utc <= cut].set_index(key)[LIVE_HIST])


def test_live_lag_is_dropped_when_the_previous_reading_is_too_old():
    clean = _live_clean(days=2, per_day=2)                                           # 12 h apart > MAX_LAG_GAP_MIN
    feats = F.build_live_features(clean)
    assert feats.speed_ratio_lag1.isna().all() and feats.minutes_since_prev.dropna().gt(F.MAX_LAG_GAP_MIN).all()


# =========================================================================== 6. screening and baselines
def test_screening_keeps_signal_drops_noise_and_uses_only_the_frame_it_is_given():
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n), "grp": rng.choice(list("abc"), n)})
    df["y"] = 2 * df.signal + df.grp.map({"a": 0, "b": 1, "c": 3}) + rng.normal(size=n)
    out = F.screen_features(df, {"signal": "num", "noise": "num", "grp": "cat"}, "y").set_index("feature")
    assert out.loc["signal", "selected"] and out.loc["grp", "selected"] and not out.loc["noise", "selected"]
    thin = F.screen_features(df.head(10), {"signal": "num"}, "y")
    assert not thin.selected.any() and "not enough" in thin.reason.iloc[0]


def test_drop_redundant_removes_nested_categorical():
    df = pd.DataFrame({"location_id": list("abcdabcd"), "area": ["x", "x", "y", "y"] * 2})
    keep, dropped = F.drop_redundant(["location_id", "area"], df)
    assert keep == ["location_id"] and "area" in dropped


def test_reference_baselines_use_train_statistics_only():
    parts = {"train": pd.DataFrame({"g": ["a", "b"] * 5, "y": [1.0, 3.0] * 5}),
             "val": pd.DataFrame({"g": ["a", "b"], "y": [1.0, 3.0]}), "test": pd.DataFrame({"g": ["a", "c"], "y": [1.0, 5.0]})}
    b = F.reference_baselines(parts, "y", "g")
    assert b["train_mean_by_g"]["val"]["mae"] == 0 and b["train_mean"]["val"]["mae"] == 1.0
    assert b["train_mean_by_g"]["test"]["mae"] == pytest.approx(1.5)                 # unseen group "c" falls back to the train mean (2.0)


# =========================================================================== 7. Kaggle pipeline end to end
def test_prepare_kaggle_end_to_end(tmp_path):
    raw = tmp_path / "raw.csv"
    kaggle_raw(200).to_csv(raw, index=False)
    sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    res = P.prepare_kaggle(raw, tmp_path / "ml", tmp_path / "clean.parquet")
    assert res["status"] == "ready" and hashlib.sha256(raw.read_bytes()).hexdigest() == sha        # raw file untouched
    parts = {k: pd.read_parquet(tmp_path / "ml" / f"{k}.parquet") for k in ("train", "val", "test")}
    SP.check_no_leakage(parts, "date")
    assert parts["train"].date.max() < parts["val"].date.min() and parts["val"].date.max() < parts["test"].date.min()
    cols = set(parts["train"].columns)
    assert res["target"] == "average_speed" and "average_speed" in cols
    assert not cols & set(F.KAGGLE_LEAKAGE), "leakage columns must not be in the ML tables"
    assert not cols & {"weather", "day_of_week", "month"}, "noise features fail screening on this data"
    m = json.loads((tmp_path / "ml" / "manifest.json").read_text())
    assert m["split"]["cutoffs"]["train_end"] and m["features"]["forecast_selected"] and "reference_baselines" in m
    assert "C:\\" not in json.dumps(m)                                                                # no machine-specific paths
    again = P.prepare_kaggle(raw, tmp_path / "ml2", tmp_path / "clean2.parquet")
    for k in ("train", "val", "test"):                                                                  # deterministic
        pd.testing.assert_frame_equal(parts[k], pd.read_parquet(tmp_path / "ml2" / f"{k}.parquet"))
    assert again["split"]["cutoffs"] == res["split"]["cutoffs"]


def test_prepare_kaggle_stops_on_invalid_data(tmp_path):
    bad = kaggle_raw(20)
    bad.loc[0, "Weather Conditions"] = "Snow"
    raw = tmp_path / "bad.csv"
    bad.to_csv(raw, index=False)
    res = P.prepare_kaggle(raw, tmp_path / "ml", tmp_path / "clean.parquet")
    assert res["status"] == "validation_failed" and not (tmp_path / "ml").exists()


# =========================================================================== 8. live pipeline: safe integration of future readings
def prep_live(root, out, **kw):
    kw = {"min_days": 14, "min_cycles": 20, **kw}
    return P.prepare_live(root, out, **kw)


def test_live_no_data_and_insufficient_data(tmp_path):
    root, out = tmp_path / "live", tmp_path / "out"
    root.mkdir()
    assert prep_live(root, out)["status"] == "no_data"
    seed_live_store(root, days=3)
    res = prep_live(root, out)
    assert res["status"] == "insufficient_for_split" and (out / "features_all.parquet").exists()
    assert not (out / "train.parquet").exists() and not (out / "split_manifest.json").exists()      # nothing to train on yet


def test_live_split_is_time_ordered_target_free_and_leakage_free(tmp_path):
    root, out = tmp_path / "live", tmp_path / "out"
    seed_live_store(root, days=20, per_day=12)                                                       # 2-hour cadence: inside the lag guard
    before = digests(root)
    res = prep_live(root, out)
    assert res["status"] == "ready" and digests(root) == before                                      # store only read
    parts = {k: pd.read_parquet(out / f"{k}.parquet") for k in ("train", "val", "test")}
    SP.check_no_leakage(parts, "collected_at_utc")
    cols = set(parts["train"].columns)
    assert res["target"] == "speed_ratio" and "speed_ratio" in cols
    assert not cols & set(F.LIVE_LEAKAGE), "leakage columns must not be in the ML tables"
    assert {"speed_ratio_lag1", "hour_sin", "free_flow_speed_kmph"} <= cols


def test_live_cutoffs_are_frozen_and_new_readings_only_grow_the_test_set(tmp_path):
    root, out = tmp_path / "live", tmp_path / "out"
    seed_live_store(root, days=20)
    r1 = prep_live(root, out)
    train1, val1 = pd.read_parquet(out / "train.parquet"), pd.read_parquet(out / "val.parquet")
    n_test1 = len(pd.read_parquet(out / "test.parquet"))
    cut1 = json.loads((out / "split_manifest.json").read_text())

    for d in range(20, 26):                                                                          # the scheduler keeps appending
        for k in range(4):
            write_live_run(root, T0 + timedelta(days=d, hours=k * 6))
    r2 = prep_live(root, out)
    assert json.loads((out / "split_manifest.json").read_text())["train_end"] == cut1["train_end"]
    assert r2["split"]["cutoffs"] == r1["split"]["cutoffs"] and "frozen" in r2["split"]["policy"]
    pd.testing.assert_frame_equal(train1, pd.read_parquet(out / "train.parquet"))                    # train and val are unchanged
    pd.testing.assert_frame_equal(val1, pd.read_parquet(out / "val.parquet"))
    assert len(pd.read_parquet(out / "test.parquet")) > n_test1                                      # only test grew

    r3 = prep_live(root, out, refreeze=True)                                                         # explicit opt-in recomputes
    assert r3["split"]["cutoffs"]["train_end"] > r1["split"]["cutoffs"]["train_end"] and r3["split"]["policy"] == "newly frozen"


def test_live_integration_survives_corrupt_partial_and_invalid_files(tmp_path):
    root, out = tmp_path / "live", tmp_path / "out"
    seed_live_store(root, days=20)
    good = prep_live(root, out)["data"]["readings"]
    folder = root / "tomtom_flow" / "date=2026-02-01"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run_20260201T000000Z_corrupt.parquet").write_bytes(b"this is not parquet")           # corrupt run file
    (folder / "run_20260201T010000Z_partial.parquet.tmp").write_bytes(b"half written")             # collector mid-write: must be ignored
    old_schema = write_live_run(root, T0 + timedelta(days=30))                                       # valid file, but rewrite with a bad schema version
    df = pd.read_parquet(old_schema)
    df["schema_version"] = 99
    old_schema.unlink()
    df.to_parquet(folder / "run_20260201T020000Z_oldschema.parquet", index=False)
    wrong_cols = pd.DataFrame({"foo": [1]})
    wrong_cols.to_parquet(folder / "run_20260201T030000Z_wrongcols.parquet", index=False)
    before = digests(root)
    res = prep_live(root, out)
    assert res["status"] == "ready" and res["data"]["readings"] == good                              # none of the bad data got in
    reasons = {q["file"]: q["reason"] for q in res["files_quarantined"]}
    assert "run_20260201T000000Z_corrupt.parquet" in reasons and "run_20260201T030000Z_wrongcols.parquet" in reasons
    assert res["cleaning"]["quarantined_invalid_ok_readings"] == len(LOCS)                           # schema_version 99 rows
    assert digests(root) == before                                                                   # nothing deleted or modified
    assert not any("partial" in k for k in reasons)                                                  # .tmp never read


def test_live_failed_readings_are_excluded_but_counted(tmp_path):
    root, out = tmp_path / "live", tmp_path / "out"
    seed_live_store(root, days=3)
    reg = pd.DataFrame({"location_id": LOCS, "location": LOCS, "area": "A", "kind": "road"})
    rows = [live_reading("loc-a", T0 + timedelta(days=4), 0.7), live_reading("loc-b", T0 + timedelta(days=4, seconds=1), 0.7, status="TomTomRequestError")]
    df = H.to_run_frame(pd.DataFrame(rows), reg, "rid", T0 + timedelta(days=4))
    H.write_run(df, "rid", T0 + timedelta(days=4), root)
    res = prep_live(root, out)
    assert res["cleaning"]["failed_readings"] == 1 and res["data"]["readings"] == 3 * 3 * 4 + 1


def test_live_features_too_sparse_for_the_lag_guard_are_left_out_not_faked(tmp_path):
    root, out = tmp_path / "live", tmp_path / "out"
    seed_live_store(root, days=20, per_day=4)                                                        # 6 h apart > 180 min guard
    res = prep_live(root, out)
    train = pd.read_parquet(out / "train.parquet")
    assert res["status"] == "ready" and "speed_ratio_lag1" not in train.columns and "speed_ratio_lag1" in res["features"]["candidates"]
    assert "speed_ratio_lag_1day" in train.columns                                                   # the same-time-yesterday lag still exists
