"""Traffic-speed models trained on the collected TomTom live readings.

Target: ``speed_ratio`` = current speed / free-flow speed (1 = free flow). Two questions are answered separately,
because they need different tests:

* **Monitored roads** - predict a later time on one of the 15 measured roads (chronological train/val/test split,
  frozen by ``prepare-ml``). Features may include the road's identity and its own past readings.
* **Other roads** - the router needs a speed for roads that were never measured. These "city" models use only
  features every road has (time, road class, free-flow speed, position) and are tested by leaving one location out.

Road-closure readings are excluded from training. The deployed model is whichever candidate (including the plain
hour-of-day profile) scored best on the relevant test, so a complex model is only used when it earns it.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import traffic_cleaning as C
from src.data import traffic_schema as S
from src.data.live_traffic import history as H
from src.features import splits as SP
from src.features import traffic_features as F
from src.features import traffic_pipeline as P
from src.utils.paths import MODELS_DIR

MODEL_DIR = MODELS_DIR / "trained" / "traffic"
CITY_MODEL_PATH = MODEL_DIR / "speed_ratio_city.joblib"
SEED = 42
RATIO_MIN, RATIO_MAX = 0.15, 1.0
TARGET = F.LIVE_TARGET
CITY_FEATURES = ["hour_sin", "hour_cos", "dow", "is_weekend", "road_class", "free_flow_speed_kmph", "lat", "lon"]
MONITORED_EXTRA = ["minutes_since_prev", "speed_ratio_lag1", "speed_ratio_roll2h_mean", "speed_ratio_roll2h_n",
                   "speed_ratio_lag_1day"]
# Road classes observed by the collector are 3 (trunk), 2 (primary) and 1 (secondary).
ROAD_CLASS = {"motorway": 3, "motorway_link": 3, "trunk": 3, "trunk_link": 3, "primary": 2, "primary_link": 2,
              "secondary": 1, "secondary_link": 1, "tertiary": 1, "tertiary_link": 1}


def time_features(when: pd.Timestamp) -> dict:
    """Time inputs for one departure time (Asia/Kolkata)."""
    t = pd.Timestamp(when)
    t = t.tz_convert("Asia/Kolkata") if t.tzinfo is not None else t
    mod = t.hour * 60 + t.minute
    return {"hour_sin": float(np.sin(2 * np.pi * mod / 1440)), "hour_cos": float(np.cos(2 * np.pi * mod / 1440)),
            "dow": int(t.dayofweek), "is_weekend": int(t.dayofweek >= 5), "hour": int(t.hour)}


class HourProfile:
    """Baseline: mean ratio by (road class, hour of day), smoothed over neighbouring hours so gaps are filled."""

    def __init__(self, by_class: bool = True, shrink: float = 10.0):
        self.by_class, self.shrink = by_class, shrink

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "HourProfile":
        hour = _hour_of(X)
        y = np.asarray(y, dtype="float64")
        self.global_ = float(y.mean())
        kernel = {-2: 0.25, -1: 0.6, 0: 1.0, 1: 0.6, 2: 0.25}

        def curve(mask: np.ndarray, prior: np.ndarray) -> np.ndarray:
            s = np.bincount(hour[mask], weights=y[mask], minlength=24).astype("float64")
            n = np.bincount(hour[mask], minlength=24).astype("float64")
            ss = sum(w * np.roll(s, k) for k, w in kernel.items())
            nn = sum(w * np.roll(n, k) for k, w in kernel.items())
            return (ss + self.shrink * prior) / (nn + self.shrink)

        every = np.ones(len(y), dtype=bool)
        self.all_ = curve(every, np.full(24, self.global_))
        cls = X["road_class"].to_numpy()
        self.class_ = {int(c): curve(cls == c, self.all_) for c in np.unique(cls)} if self.by_class else {}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        hour = _hour_of(X)
        out = self.all_[hour]
        for c, cur in self.class_.items():
            m = X["road_class"].to_numpy() == c
            out[m] = cur[hour[m]]
        return out


class ConstantMean:
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class LocationHourProfile:
    """Baseline for monitored roads: each location's own mean, shifted by the city-wide hour-of-day pattern."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LocationHourProfile":
        y = np.asarray(y, dtype="float64")
        self.hour_ = HourProfile(by_class=False).fit(X, y)
        resid = pd.Series(y - self.hour_.predict(X)).groupby(X["location_id"].to_numpy())
        self.offset_ = (resid.sum() / (resid.count() + 5.0)).to_dict()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.hour_.predict(X) + X["location_id"].map(self.offset_).fillna(0.0).to_numpy()


def _hour_of(X: pd.DataFrame) -> np.ndarray:
    angle = np.arctan2(X["hour_sin"].to_numpy(), X["hour_cos"].to_numpy())
    return (np.floor((angle / (2 * np.pi) * 24) % 24 + 1e-6).astype(int)) % 24


def _pipeline(model, numeric: list[str], categorical: list[str], scale: bool = False) -> Pipeline:
    num = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num.append(("scale", StandardScaler()))
    steps = [("num", Pipeline(num), numeric)]
    if categorical:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    return Pipeline([("prep", ColumnTransformer(steps)), ("model", model)])


def candidates(numeric: list[str], categorical: list[str]) -> dict:
    from xgboost import XGBRegressor

    p = lambda m, scale=False: _pipeline(m, numeric, categorical, scale)  # noqa: E731
    return {
        "ridge": p(Ridge(alpha=3.0), scale=True),
        "random_forest": p(RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.6, n_jobs=-1,
                                                 random_state=SEED)),
        "extra_trees": p(ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)),
        "hist_gb": p(HistGradientBoostingRegressor(learning_rate=0.03, max_iter=300, max_leaf_nodes=15,
                                                   min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)),
        "xgboost": p(XGBRegressor(n_estimators=350, learning_rate=0.025, max_depth=4, min_child_weight=10,
                                  subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, random_state=SEED, n_jobs=4)),
    }


def metrics(y: np.ndarray, pred: np.ndarray, free_flow: np.ndarray | None = None) -> dict:
    y, pred = np.asarray(y, "float64"), np.clip(np.asarray(pred, "float64"), RATIO_MIN, RATIO_MAX)
    err = y - pred
    ss = float(((y - y.mean()) ** 2).sum())
    out = {"n": int(len(y)), "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
           "r2": 1 - float((err ** 2).sum()) / ss if ss > 0 else None}
    if free_flow is not None:
        out["mae_kmh"] = float(np.abs(err * np.asarray(free_flow, "float64")).mean())
    return out


# ----------------------------------------------------------------------------- data
def load_training_frame(root: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """All valid, successful, non-closure readings with features. Run files are only read."""
    root = root or H.live_root()
    readings, quarantined, store = P.read_live_store(root)
    reg = root / "query_points.csv"
    known = set(pd.read_csv(reg).location_id) if reg.exists() else None
    _, valid, reason = S.validate_live_runs(readings, known)
    clean, actions = C.clean_live(readings, valid, reason)
    feats = F.build_live_features(clean)
    extra = clean[["location_id", "fetched_at_utc", "road_closure", "lat", "lon"]]
    df = feats.drop(columns=[c for c in ("road_closure", "lat", "lon") if c in feats.columns]).merge(
        extra, on=["location_id", "fetched_at_utc"], how="left", validate="one_to_one")
    info = {**store, **actions, "quarantined_files": len(quarantined)}
    df = df[~df["road_closure"].astype(bool)].reset_index(drop=True)
    ist = df["fetched_at_utc"].dt.tz_convert("Asia/Kolkata")
    df["dow"], df["is_weekend"] = ist.dt.dayofweek, (ist.dt.dayofweek >= 5).astype(int)
    df["road_class"] = df["highway"].map(ROAD_CLASS).fillna(1).astype(int)
    info.update(rows_for_training=len(df), locations=int(df.location_id.nunique()),
                days=int(ist.dt.date.nunique()), first_reading_ist=str(ist.min())[:16], last_reading_ist=str(ist.max())[:16],
                hours_never_observed=sorted(set(range(24)) - set(int(h) for h in ist.dt.hour)),
                mean_speed_ratio=float(df[TARGET].mean()))
    return df, info


def _evaluate(models: dict, parts: dict[str, pd.DataFrame]) -> dict:
    """Fit on train, score val; refit on train+val, score test."""
    out = {}
    tv = pd.concat([parts["train"], parts["val"]])
    for name, make in models.items():
        m = make()
        m.fit(parts["train"], parts["train"][TARGET].to_numpy())
        val = metrics(parts["val"][TARGET], m.predict(parts["val"]), parts["val"]["free_flow_speed_kmph"])
        m = make()
        m.fit(tv, tv[TARGET].to_numpy())
        test = metrics(parts["test"][TARGET], m.predict(parts["test"]), parts["test"]["free_flow_speed_kmph"])
        out[name] = {"val": val, "test": test}
    return out


def _leave_location_out(models: dict, df: pd.DataFrame) -> dict:
    out = {}
    for name, make in models.items():
        preds = np.full(len(df), np.nan)
        for loc in df["location_id"].unique():
            hold = (df["location_id"] == loc).to_numpy()
            m = make()
            m.fit(df[~hold], df.loc[~hold, TARGET].to_numpy())
            preds[hold] = m.predict(df[hold])
        out[name] = metrics(df[TARGET], preds, df["free_flow_speed_kmph"])
    return out


def _factories(features: list[str], categorical: list[str], baselines: dict) -> dict:
    numeric = [f for f in features if f not in categorical]
    out = dict(baselines)
    for name in candidates(numeric, categorical):
        out[name] = lambda n=name: candidates(numeric, categorical)[n]
    return out


def train_traffic(out_dir: Path = MODEL_DIR, root: Path | None = None, split_dir: Path | None = None) -> dict:
    split_dir = split_dir or P.ML_DIR / "tomtom_live"
    history_rows = None
    if root is None:                                  # refresh the consolidated history table with the new run files
        history_rows = len(H.build_history()[0])
    prep = P.prepare_live(root=root, out_dir=split_dir)
    df, info = load_training_frame(root)
    info["history_rows"] = history_rows
    if prep.get("status") != "ready":
        raise ValueError(f"live data not ready for a time split: {prep.get('status_detail', prep.get('status'))}")
    cut = SP.Cutoffs.from_json(prep["split"]["cutoffs"])
    parts = SP.split_frame(df, "collected_at_utc", cut)
    SP.check_no_leakage(parts, "collected_at_utc", cut.gap)

    monitored = _factories(CITY_FEATURES + MONITORED_EXTRA + ["location_id"], ["location_id"],
                           {"baseline_mean": ConstantMean, "baseline_hour_profile": lambda: HourProfile(),
                            "baseline_location_hour": LocationHourProfile})
    city = _factories(CITY_FEATURES, [], {"baseline_mean": ConstantMean, "baseline_hour_profile": lambda: HourProfile()})
    res_monitored = _evaluate(monitored, parts)
    res_city_time = _evaluate(city, parts)
    res_city_lolo = _leave_location_out(city, df)

    best_monitored = min(res_monitored, key=lambda k: res_monitored[k]["val"]["rmse"])
    # deployment choice for the router: lowest combined error on unseen time (val) and unseen location
    score = {k: res_city_time[k]["val"]["rmse"] + res_city_lolo[k]["rmse"] for k in city}
    best_city = min(score, key=score.get)
    final = city[best_city]()
    final.fit(df, df[TARGET].to_numpy())
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "name": best_city, "features": CITY_FEATURES, "target": TARGET,
                 "trained_rows": len(df), "last_reading_ist": info["last_reading_ist"]},
                out_dir / CITY_MODEL_PATH.name, compress=3)
    fm = monitored[best_monitored]()
    fm.fit(df, df[TARGET].to_numpy())
    joblib.dump({"model": fm, "name": best_monitored, "features": CITY_FEATURES + MONITORED_EXTRA + ["location_id"],
                 "target": TARGET, "trained_rows": len(df)}, out_dir / "speed_ratio_monitored.joblib", compress=3)
    return {"data": info, "split": prep["split"]["summary"], "monitored": res_monitored, "city_time": res_city_time,
            "city_leave_location_out": res_city_lolo, "best_monitored": best_monitored, "deployed_city_model": best_city}


# ----------------------------------------------------------------------------- inference
def load_city_model(path: Path = CITY_MODEL_PATH) -> dict | None:
    return joblib.load(path) if Path(path).is_file() else None


def predict_ratio(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    return np.clip(bundle["model"].predict(frame[bundle["features"]]), RATIO_MIN, RATIO_MAX)
