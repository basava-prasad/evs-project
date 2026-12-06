"""Feature engineering, leakage register, target choice and feature screening for the traffic datasets.

Every history feature (lags, rolling/expanding statistics) is computed from rows strictly *earlier* than the row it
describes (``shift`` / ``closed="left"``), so it is available at prediction time and cannot contain the future.
Statistical screening is fitted on the TRAIN split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# =========================================================================== Kaggle (daily, per road)
KAGGLE_TARGET = "average_speed"
KAGGLE_TARGET_WHY = ("Average speed is what an emission/eco-route model needs (fuel use and emissions depend on speed), it is "
                     "continuous and only floored at 20 km/h in 4% of rows, unlike congestion_level / road_capacity_utilization / "
                     "travel_time_index, which are capped (43% / 74% / 59% of rows) and are themselves outcomes of the traffic state.")
# Columns that must NOT be features for predicting the target, with the reason.
KAGGLE_LEAKAGE = {
    "environmental_impact": "exactly 0.002 * traffic_volume + 50 (max residual 0.0): a deterministic copy of volume, and an outcome",
    "congestion_level": "simultaneous outcome of the traffic state (derived from volume/speed), capped at 100",
    "travel_time_index": "simultaneous outcome: travel time relative to free flow is a transform of speed, capped at 1.5",
    "road_capacity_utilization": "simultaneous outcome of volume vs capacity, capped at 100",
}
# Known before the day happens (calendar, location, forecast weather, planned roadwork) + past-only history.
KAGGLE_FORECAST_CANDIDATES = {
    "location_id": "cat", "area": "cat", "day_of_week": "cat", "month": "cat", "is_weekend": "bool",
    "doy_sin": "num", "doy_cos": "num", "weather": "cat", "roadwork": "bool",
    "prev_speed": "num", "days_since_prev": "num", "road_mean_speed_to_date": "num", "n_prev_obs": "num",
}
# Same-day sensor readings: usable only if they are available at inference time (nowcasting), never for forecasting.
KAGGLE_NOWCAST_CANDIDATES = {
    "traffic_volume": "num", "incident_reports": "num", "pedestrian_cyclist_count": "num",
    "public_transport_usage": "num", "traffic_signal_compliance": "num", "parking_usage": "num",
}


def build_kaggle_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and past-only history features to the cleaned Kaggle frame (rows keep their order)."""
    df = clean.sort_values(["location_id", "date"]).copy()
    df["day_of_week"] = df["date"].dt.dayofweek.astype(str)
    df["month"] = df["date"].dt.month.astype(str)
    df["is_weekend"] = df["date"].dt.dayofweek >= 5
    doy = df["date"].dt.dayofyear
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    g = df.groupby("location_id", sort=False)
    df["prev_speed"] = g[KAGGLE_TARGET].shift(1)                                     # previous *observed* day of this road
    df["days_since_prev"] = (df["date"] - g["date"].shift(1)).dt.days.astype(float)
    df["road_mean_speed_to_date"] = g[KAGGLE_TARGET].transform(lambda s: s.shift(1).expanding().mean())
    df["n_prev_obs"] = g.cumcount().astype(float)
    return df.sort_values(["date", "location_id"]).reset_index(drop=True)


# =========================================================================== TomTom live (per cycle, per location)
LIVE_TARGET = "speed_ratio"
LIVE_TARGET_WHY = ("speed_ratio = current speed / free-flow speed: scale-free across roads, and current speed in km/h is recovered as "
                   "speed_ratio x free_flow_speed_kmph. Congestion index, delay and congestion level are transforms of it.")
LIVE_LEAKAGE = {
    "current_speed_kmph": "the target restated in km/h",
    "congestion_index": "= 1 - speed_ratio (the target)",
    "congestion_level": "a binned transform of the target",
    "delay_s": "derived from current travel time, which is measured together with the target",
    "current_travel_time_s": "measured in the same TomTom response as the target",
    "free_flow_travel_time_s": "redundant with free_flow_speed_kmph (same segment length)",
    "confidence": "a property of this very measurement, unknown before it is taken",
    "road_closure": "same-time flag from the response; not known in advance",
    "segment_points": "geometry detail of the response, not a traffic signal",
}
LIVE_FORECAST_CANDIDATES = {
    "location_id": "cat", "kind": "cat", "highway": "cat", "frc": "cat", "free_flow_speed_kmph": "num",
    "hour_sin": "num", "hour_cos": "num", "day_of_week": "cat", "is_weekend": "bool",
    "minutes_since_prev": "num", "speed_ratio_lag1": "num", "speed_ratio_roll2h_mean": "num", "speed_ratio_roll2h_n": "num",
    "speed_ratio_lag_1day": "num",
}
MAX_LAG_GAP_MIN = 180.0          # a "previous reading" older than this is not a short-term lag: set to NaN
ROLL_WINDOW = "130min"           # 3 readings at the 40-minute cadence, tolerant of scheduler jitter
DAY_LAG_TOLERANCE = pd.Timedelta(minutes=60)


def build_live_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Time-of-day and past-only history features per location. ``clean`` must be sorted/validated (see traffic_cleaning)."""
    df = clean.sort_values(["location_id", "fetched_at_utc"]).copy()
    ist = df["fetched_at_utc"].dt.tz_convert("Asia/Kolkata")
    mod = ist.dt.hour * 60 + ist.dt.minute
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * mod / 1440), np.cos(2 * np.pi * mod / 1440)
    df["day_of_week"] = ist.dt.dayofweek.astype(str)
    df["is_weekend"] = ist.dt.dayofweek >= 5
    g = df.groupby("location_id", sort=False)
    prev_t = g["fetched_at_utc"].shift(1)
    df["minutes_since_prev"] = (df["fetched_at_utc"] - prev_t).dt.total_seconds() / 60.0
    lag1 = g[LIVE_TARGET].shift(1)
    df["speed_ratio_lag1"] = lag1.where(df["minutes_since_prev"] <= MAX_LAG_GAP_MIN)
    roll_mean, roll_n = [], []
    for _, grp in g:                                           # time-based window that EXCLUDES the current row (closed="left")
        s = grp.set_index("fetched_at_utc")[LIVE_TARGET]
        r = s.rolling(ROLL_WINDOW, closed="left", min_periods=0)        # empty window -> count 0, mean NaN
        roll_mean.append(pd.Series(r.mean().to_numpy(), index=grp.index))
        roll_n.append(pd.Series(r.count().to_numpy(), index=grp.index))
    df["speed_ratio_roll2h_mean"] = pd.concat(roll_mean).reindex(df.index)
    df["speed_ratio_roll2h_n"] = pd.concat(roll_n).reindex(df.index)
    # same time yesterday: nearest reading within +-60 min of (t - 24 h); always strictly earlier than t
    parts = []
    for loc, grp in df.groupby("location_id", sort=False):
        left = pd.DataFrame({"_t": grp["fetched_at_utc"] - pd.Timedelta(days=1), "_ix": grp.index}).sort_values("_t")
        right = grp[["fetched_at_utc", LIVE_TARGET]].rename(columns={"fetched_at_utc": "_rt", LIVE_TARGET: "_v"}).sort_values("_rt")
        m = pd.merge_asof(left, right, left_on="_t", right_on="_rt", direction="nearest", tolerance=DAY_LAG_TOLERANCE)
        parts.append(m.set_index("_ix")["_v"])
    df["speed_ratio_lag_1day"] = pd.concat(parts).reindex(df.index)
    return df.sort_values(["fetched_at_utc", "location_id"]).reset_index(drop=True)


# =========================================================================== screening (fit on TRAIN only)
def screen_features(train: pd.DataFrame, candidates: dict[str, str], target: str, alpha: float = 0.01,
                    min_effect: float = 0.01, min_rows: int = 30) -> pd.DataFrame:
    """Association of each candidate with the target on the training split.

    numeric: Spearman |rho| (effect = rho^2, so it is comparable); categorical/bool: Kruskal-Wallis, effect = epsilon^2.
    A feature is selected when it is significant after a Bonferroni correction (p < alpha / n_features) AND its effect >= min_effect.
    """
    rows = []
    m = max(1, len(candidates))
    y_all = train[target]
    for f, kind in candidates.items():
        x = train[f]
        ok = x.notna() & y_all.notna()
        n = int(ok.sum())
        rec = {"feature": f, "type": kind, "n": n, "effect": np.nan, "p_value": np.nan, "selected": False, "reason": ""}
        if n < min_rows or x[ok].nunique() < 2:
            rec["reason"] = f"not enough usable training rows ({n}) or no variation"
        elif kind == "num":
            rho, p = stats.spearmanr(x[ok].astype(float), y_all[ok])
            rec["effect"], rec["p_value"] = float(rho) ** 2, float(p)
        else:
            groups = [g.to_numpy() for _, g in y_all[ok].groupby(x[ok].astype(str)) if len(g) >= 5]
            if len(groups) < 2:
                rec["reason"] = "fewer than 2 groups with >= 5 rows"
            else:
                h, p = stats.kruskal(*groups)
                k, N = len(groups), sum(len(g) for g in groups)
                rec["effect"], rec["p_value"] = max(0.0, (h - k + 1) / (N - k)), float(p)
        if not rec["reason"]:
            sig = rec["p_value"] < alpha / m
            big = rec["effect"] >= min_effect
            rec["selected"] = bool(sig and big)
            rec["reason"] = ("kept: significant and effect >= %.2f" % min_effect) if rec["selected"] else \
                ("dropped: " + ("not significant after Bonferroni" if not sig else f"effect {rec['effect']:.4f} < {min_effect}"))
        rows.append(rec)
    return pd.DataFrame(rows)


def drop_redundant(selected: list[str], df: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """Remove categoricals that are fully determined by another selected categorical (e.g. area given location_id)."""
    dropped: dict[str, str] = {}
    keep = list(selected)
    cats = [f for f in selected if df[f].dtype == object or str(df[f].dtype) in ("string", "category")]
    for a in cats:
        for b in cats:
            if a != b and a in keep and b in keep and df.groupby(b)[a].nunique().max() == 1 and df[a].nunique() < df[b].nunique():
                keep.remove(a)
                dropped[a] = f"redundant: fully determined by {b}"
    return keep, dropped


def reference_baselines(parts: dict[str, pd.DataFrame], target: str, group: str) -> dict:
    """Constant and per-group-mean predictors fitted on TRAIN only. These are reference points, not models."""
    tr = parts["train"]
    g_mean, by = float(tr[target].mean()), tr.groupby(group)[target].mean()
    out = {}
    for split in ("val", "test"):
        d = parts[split]
        for name, pred in (("train_mean", pd.Series(g_mean, index=d.index)), (f"train_mean_by_{group}", d[group].map(by).fillna(g_mean))):
            err = d[target] - pred
            ss_tot = float(((d[target] - d[target].mean()) ** 2).sum())
            out.setdefault(name, {})[split] = {"mae": round(float(err.abs().mean()), 4), "rmse": round(float(np.sqrt((err ** 2).mean())), 4),
                                               "r2": round(1 - float((err ** 2).sum()) / ss_tot, 4) if ss_tot else None}
    return out
