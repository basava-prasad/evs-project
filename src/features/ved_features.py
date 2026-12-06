"""VED feature engineering: 1 Hz resampling, acceleration, fixed-length driving windows, vehicle-spec merge.

Everything is computed *within* a (vehicle, trip), never across trips or vehicles, and uses only information
inside the window. MAF / RPM / engine load are NOT features (they are the physical cause of the target and are
not known when planning a route).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.ved_clean import MAX_ACCEL_MS2
from src.data.ved_ingest import DAY1

WINDOW_S = 10
MIN_SECONDS = 8                    # a window needs >= 8 of its 10 seconds observed
SENSOR_MEAN_COLS = ["speed_kmh", "oat_c", "fuel_lph_maf", "fuel_rate_lph", "batt_kw"]
TARGETS = ["fuel_lph_maf", "fuel_rate_lph", "batt_kw"]
SPEC_NUMERIC = ["weight_lb", "displacement_l", "n_cylinders", "turbo"]
SPEC_CATEGORICAL = ["powertrain", "vehicle_class", "transmission_group"]
DRIVING_FEATURES = ["speed_mean_kmh", "speed_max_kmh", "speed_std_kmh", "accel_mean", "accel_pos_mean",
                    "accel_neg_mean", "accel_std", "frac_stopped", "pos_power_proxy", "oat_c", "hour", "dow", "month"]


def to_1hz(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the irregular 0.1-2.4 s raw sampling into 1-second bins and derive acceleration (m/s^2)."""
    d = df.sort_values(["veh_id", "trip", "ts_ms"], kind="stable")
    d = d.assign(sec=(d["ts_ms"] // 1000).astype("int32"))
    agg = {c: "mean" for c in SENSOR_MEAN_COLS if c in d}
    agg["day_num"] = "first"
    g = d.groupby(["veh_id", "trip", "sec"], sort=False).agg(agg).reset_index()
    return add_acceleration(g)


def add_acceleration(g: pd.DataFrame) -> pd.DataFrame:
    """Central-difference acceleration; NaN where neighbouring seconds are missing or |a| is physically implausible."""
    keys = [g["veh_id"], g["trip"]]
    v = g["speed_kmh"] / 3.6
    nxt_v, prv_v = v.groupby(keys).shift(-1), v.groupby(keys).shift(1)
    nxt_s, prv_s = g["sec"].groupby(keys).shift(-1), g["sec"].groupby(keys).shift(1)
    span = nxt_s - prv_s
    acc = ((nxt_v - prv_v) / span).where(span.between(1, 4))   # at most one missing second around the point
    bad = acc.abs() > MAX_ACCEL_MS2
    return g.assign(accel=acc.mask(bad).astype("float32"), accel_masked=bad.to_numpy())


def to_windows(g1: pd.DataFrame, window_s: int = WINDOW_S, min_seconds: int = MIN_SECONDS) -> pd.DataFrame:
    """Aggregate 1 Hz rows into non-overlapping fixed windows inside each trip."""
    d = g1.assign(win=(g1["sec"] // window_s).astype("int32"))
    d["v"] = d["speed_kmh"]
    d["a_pos"] = d["accel"].clip(lower=0)
    d["a_neg"] = d["accel"].clip(upper=0)
    d["stopped"] = (d["speed_kmh"] < 1).astype("float32").where(d["speed_kmh"].notna())
    d["pp"] = (d["speed_kmh"] / 3.6 * d["accel"]).clip(lower=0)   # v*a while accelerating ~ tractive power per unit mass
    out = d.groupby(["veh_id", "trip", "win"], sort=False).agg(
        n_sec=("sec", "size"), n_speed=("speed_kmh", "count"), n_acc=("accel", "count"),
        speed_mean_kmh=("v", "mean"), speed_max_kmh=("v", "max"), speed_std_kmh=("v", "std"),
        accel_mean=("accel", "mean"), accel_pos_mean=("a_pos", "mean"), accel_neg_mean=("a_neg", "mean"),
        accel_std=("accel", "std"), frac_stopped=("stopped", "mean"), pos_power_proxy=("pp", "mean"),
        oat_c=("oat_c", "mean"), day_num=("day_num", "first"), sec0=("sec", "min"),
        n_fuel_maf=("fuel_lph_maf", "count"), fuel_lph_maf=("fuel_lph_maf", "mean"),
        n_fuel_meas=("fuel_rate_lph", "count"), fuel_rate_lph=("fuel_rate_lph", "mean"),
        n_batt=("batt_kw", "count"), batt_kw=("batt_kw", "mean"),
    ).reset_index()
    out = out[(out["n_speed"] >= min_seconds) & (out["n_acc"] >= min_seconds - 2)].copy()
    for tgt, n in (("fuel_lph_maf", "n_fuel_maf"), ("fuel_rate_lph", "n_fuel_meas"), ("batt_kw", "n_batt")):
        out.loc[out[n] < min_seconds, tgt] = np.nan   # a target is valid only when most of the window has it
    out = out.drop(columns=["n_fuel_maf", "n_fuel_meas", "n_batt", "n_speed", "n_acc"])
    t = (pd.Timestamp(DAY1) + pd.to_timedelta(out["day_num"].astype("float64") - 1.0, unit="D")
         + pd.to_timedelta(out["sec0"], unit="s"))
    out["start_time"] = t
    out["hour"] = (t.dt.hour + t.dt.minute / 60.0).astype("float32")
    out["dow"] = t.dt.dayofweek.astype("int8")
    out["month"] = t.dt.month.astype("int8")
    out["distance_m"] = (out["speed_mean_kmh"] / 3.6 * out["n_sec"]).astype("float32")
    for c in out.columns:
        if out[c].dtype == "float64" and c != "day_num":
            out[c] = out[c].astype("float32")
    return out.drop(columns=["sec0"])


def merge_specs(win: pd.DataFrame, vehicles: pd.DataFrame) -> pd.DataFrame:
    """Left-join static vehicle specs. Row count must not change and every vehicle must be mapped."""
    cols = ["veh_id", "powertrain", "vehicle_class", "transmission_group", "weight_lb", "displacement_l", "n_cylinders", "turbo"]
    spec = vehicles[cols].copy()
    spec["turbo"] = spec["turbo"].astype("float32")
    n = len(win)
    m = win.merge(spec, on="veh_id", how="left", validate="many_to_one")
    assert len(m) == n, "vehicle merge changed the row count"
    if m["powertrain"].isna().any():
        raise ValueError("windows with vehicles missing from the static tables")
    for c in ("powertrain", "vehicle_class", "transmission_group"):
        m[c] = m[c].astype("object").where(m[c].notna(), "UNKNOWN").astype("category")
    return m
