"""VED model training / evaluation with leakage-safe splits.

Splitting schemes (every one keeps whole trips together because a split is either by vehicle or by time):
  vehicle         train / val / test contain DISJOINT vehicles (all dates)      -> "can it handle a car it never saw?"
  chrono          train < val < test in time (all vehicles)                     -> "can it handle future weeks?"
  vehicle_chrono  disjoint vehicles AND strictly later dates                    -> strictest, headline scheme

Model selection uses the validation split only; the test split is scored once per model for reporting.
Models are trained on the train split alone (they are NOT refit on train+val), so reported test numbers
describe exactly the saved models.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.ved_features import DRIVING_FEATURES, SPEC_CATEGORICAL, SPEC_NUMERIC
from src.utils.paths import MODELS_DIR

MODEL_DIR = MODELS_DIR / "trained" / "ved"
SEED = 42
SCHEMES = ("vehicle", "chrono", "vehicle_chrono")
TASKS = {
    "fuel_maf": {"target": "fuel_lph_maf", "powertrains": ["ICE", "HEV", "PHEV"], "unit": "L/h",
                 "trip_unit": "L/100km", "desc": "fuel rate derived from MAF (proxy, ICE/HEV/PHEV)"},
    "fuel_measured": {"target": "fuel_rate_lph", "powertrains": ["PHEV", "ICE"], "unit": "L/h",
                      "trip_unit": "L/100km", "desc": "MEASURED fuel rate (13 vehicles; includes valid zero-fuel EV-mode windows)"},
    "ev_power": {"target": "batt_kw", "powertrains": ["EV", "PHEV"], "unit": "kW",
                 "trip_unit": "kWh/100km", "desc": "HV battery power -V*I (EV/PHEV; negative = regeneration)"},
}
FEATURES_NUM = list(DRIVING_FEATURES) + SPEC_NUMERIC
FEATURES_CAT = SPEC_CATEGORICAL
MAX_TRAIN_ROWS = 400_000


# ----------------------------------------------------------------------------- task data & splits
def task_frame(win: pd.DataFrame, task: str) -> pd.DataFrame:
    cfg = TASKS[task]
    d = win[win["powertrain"].astype(str).isin(cfg["powertrains"]) & win[cfg["target"]].notna()].copy()
    d["y"] = d[cfg["target"]].astype("float64")
    return d.sort_values("start_time").reset_index(drop=True)


def assign_vehicle_groups(d: pd.DataFrame, seed: int = SEED, frac_val: float = 0.15, frac_test: float = 0.15) -> dict[int, str]:
    """Random vehicle -> train/val/test assignment, stratified by powertrain so rare types appear in every split."""
    rng = np.random.default_rng(seed)
    out: dict[int, str] = {}
    veh_pt = d.drop_duplicates("veh_id").set_index("veh_id")["powertrain"].astype(str)
    for pt, ids in veh_pt.groupby(veh_pt):
        ids = np.array(sorted(ids.index))
        rng.shuffle(ids)
        n = len(ids)
        if n < 3:                                   # cannot fill 3 splits: keep for training only, flagged in the report
            out.update({int(i): "train" for i in ids})
            continue
        n_test = max(1, round(n * frac_test))
        n_val = max(1, round(n * frac_val))
        for i in ids[:n_test]:
            out[int(i)] = "test"
        for i in ids[n_test:n_test + n_val]:
            out[int(i)] = "val"
        for i in ids[n_test + n_val:]:
            out[int(i)] = "train"
    return out


def time_cutoffs(times: pd.Series, train_frac: float = 0.70, val_frac: float = 0.15) -> tuple[pd.Timestamp, pd.Timestamp]:
    days = pd.Series(times.dt.normalize().unique()).sort_values().reset_index(drop=True)
    i1 = int(len(days) * train_frac)
    i2 = int(len(days) * (train_frac + val_frac))
    return days[min(i1, len(days) - 1)], days[min(i2, len(days) - 1)]   # train: < c1 ; val: [c1,c2) ; test: >= c2


def make_split(d: pd.DataFrame, scheme: str, seed: int = SEED) -> pd.Series:
    """Return a Series of 'train'/'val'/'test'/'drop' aligned with d."""
    if scheme not in SCHEMES:
        raise ValueError(scheme)
    label = pd.Series("drop", index=d.index, dtype=object)
    if scheme in ("vehicle", "vehicle_chrono"):
        vg = d["veh_id"].map(assign_vehicle_groups(d, seed))
    if scheme in ("chrono", "vehicle_chrono"):
        c1, c2 = time_cutoffs(d["start_time"])
        tg = pd.Series("test", index=d.index, dtype=object)
        tg[d["start_time"] < c2] = "val"
        tg[d["start_time"] < c1] = "train"
    if scheme == "vehicle":
        label = vg.astype(object)
    elif scheme == "chrono":
        label = tg
    else:
        label = pd.Series(np.where(vg == tg, vg, "drop"), index=d.index, dtype=object)
    return label


def assert_no_leakage(d: pd.DataFrame, split: pd.Series, scheme: str) -> None:
    sets = {k: d.loc[split == k] for k in ("train", "val", "test")}
    if scheme in ("vehicle", "vehicle_chrono"):
        v = {k: set(s["veh_id"]) for k, s in sets.items()}
        assert not (v["train"] & v["val"]) and not (v["train"] & v["test"]) and not (v["val"] & v["test"]), "vehicle leakage"
    if scheme in ("chrono", "vehicle_chrono"):
        assert sets["train"]["start_time"].max() < sets["val"]["start_time"].min(), "time leakage train/val"
        assert sets["val"]["start_time"].max() < sets["test"]["start_time"].min(), "time leakage val/test"


# ----------------------------------------------------------------------------- models
def make_preprocessor() -> ColumnTransformer:
    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, FEATURES_NUM), ("cat", cat, FEATURES_CAT)])


def make_models(n_jobs: int = -1) -> dict:
    from xgboost import XGBRegressor
    return {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=60, max_depth=18, min_samples_leaf=30, max_features=0.5,
                                               n_jobs=n_jobs, random_state=SEED),
        "hist_gb": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50,
                                                 early_stopping=False, random_state=SEED),
        "xgboost": XGBRegressor(n_estimators=400, learning_rate=0.08, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                                min_child_weight=20, tree_method="hist", n_jobs=n_jobs, random_state=SEED),
    }


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 2:
        return {"n": int(len(y)), "mae": None, "rmse": None, "r2": None}
    return {"n": int(len(y)), "mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": float(r2_score(y, p)) if np.var(y) > 0 else None}


def trip_level(d: pd.DataFrame, pred: np.ndarray, min_km: float = 2.0) -> dict:
    """Trip consumption per 100 km (L or kWh) from window rates: sum(rate * seconds / 3600) / km * 100."""
    t = d.assign(pred=pred)
    t["act_amount"] = t["y"] * t["n_sec"] / 3600.0
    t["pred_amount"] = t["pred"] * t["n_sec"] / 3600.0
    t["km"] = t["distance_m"] / 1000.0
    g = t.groupby(["veh_id", "trip"]).agg(a=("act_amount", "sum"), p=("pred_amount", "sum"), km=("km", "sum"), n=("n_sec", "sum"))
    g = g[g["km"] >= min_km]
    if len(g) < 3:
        return {"n": int(len(g)), "mae": None, "rmse": None, "r2": None}
    return metrics(g["a"] / g["km"] * 100, g["p"] / g["km"] * 100)


def evaluate_models(d: pd.DataFrame, split: pd.Series, task: str, scheme: str, models: dict | None = None,
                    save_dir: Path | None = None, progress=print) -> dict:
    assert_no_leakage(d, split, scheme)
    tr, va, te = (d[split == k] for k in ("train", "val", "test"))
    if min(len(tr), len(va), len(te)) == 0:
        return {"status": "skipped", "reason": f"empty split sizes train={len(tr)} val={len(va)} test={len(te)}"}
    tr_fit = tr.sample(MAX_TRAIN_ROWS, random_state=SEED) if len(tr) > MAX_TRAIN_ROWS else tr
    pre = make_preprocessor().fit(tr_fit[FEATURES_NUM + FEATURES_CAT])
    X = {k: pre.transform(s[FEATURES_NUM + FEATURES_CAT]) for k, s in (("train", tr_fit), ("val", va), ("test", te))}
    models = models or make_models()
    res = {"status": "ok", "task": task, "scheme": scheme, "target": TASKS[task]["target"],
           "sizes": {"train_rows": int(len(tr)), "train_rows_used": int(len(tr_fit)), "val_rows": int(len(va)), "test_rows": int(len(te)),
                     "dropped_rows": int((split == "drop").sum())},
           "vehicles": {k: int(s["veh_id"].nunique()) for k, s in (("train", tr), ("val", va), ("test", te))},
           "test_vehicles_by_powertrain": te.drop_duplicates("veh_id")["powertrain"].astype(str).value_counts().to_dict(),
           "periods": {k: [str(s["start_time"].min()), str(s["start_time"].max())] for k, s in (("train", tr), ("val", va), ("test", te))},
           "target_mean_std": {k: [float(s["y"].mean()), float(s["y"].std())] for k, s in (("train", tr), ("val", va), ("test", te))},
           "target_zero_share": {k: float((s["y"] == 0).mean()) for k, s in (("train", tr), ("val", va), ("test", te))},
           "models": {}}
    fitted = {}
    for name, m in models.items():
        t0 = time.time()
        m.fit(X["train"], tr_fit["y"].to_numpy())
        pv, pt = m.predict(X["val"]), m.predict(X["test"])
        entry = {"val": metrics(va["y"], pv), "test": metrics(te["y"], pt), "test_trip_per_100km": trip_level(te, pt),
                 "fit_seconds": round(time.time() - t0, 1)}
        # per-powertrain and per-vehicle test breakdown (an aggregate R2 can hide vehicles the model fails on)
        tp = te.assign(pred=pt)
        entry["test_by_powertrain"] = {k: metrics(g["y"], g["pred"]) for k, g in tp.groupby(tp["powertrain"].astype(str))}
        pv_mae = {int(v): float(mean_absolute_error(g["y"], g["pred"])) for v, g in tp.groupby("veh_id")}
        entry["test_per_vehicle_mae_median"] = float(np.median(list(pv_mae.values())))
        entry["_pv_mae"] = pv_mae
        res["models"][name] = entry
        fitted[name] = m
        progress(f"    {task}/{scheme} {name:14s} val RMSE {entry['val']['rmse']:.3f}  test MAE {entry['test']['mae']:.3f} RMSE {entry['test']['rmse']:.3f} R2 {entry['test']['r2']}")
    base = res["models"]["baseline_mean"]["_pv_mae"]
    for name, e in res["models"].items():
        pv = e.pop("_pv_mae")
        e["test_vehicles_better_than_baseline"] = [int(sum(pv[v] < base[v] for v in pv)), int(len(pv))]
    cand = {k: v for k, v in res["models"].items() if k != "baseline_mean"}
    best = min(cand, key=lambda k: cand[k]["val"]["rmse"])        # chosen on VALIDATION only
    res["best_model_by_val_rmse"] = best
    if hasattr(fitted[best], "feature_importances_"):
        names = list(pre.get_feature_names_out())
        imp = sorted(zip(names, fitted[best].feature_importances_), key=lambda x: -x[1])[:10]
        res["best_model_top_features"] = [[n, float(v)] for n, v in imp]
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"preprocessor": pre, "model": fitted[best], "model_name": best, "task": task, "scheme": scheme,
                     "features_numeric": FEATURES_NUM, "features_categorical": FEATURES_CAT, "target": TASKS[task]["target"],
                     "unit": TASKS[task]["unit"], "seed": SEED}, save_dir / f"{task}__{scheme}__{best}.joblib")
    return res


def run_all(win: pd.DataFrame, tasks=None, schemes=SCHEMES, save_dir: Path | None = MODEL_DIR, progress=print) -> dict:
    out = {"seed": SEED, "max_train_rows": MAX_TRAIN_ROWS, "tasks": {}}
    for task in (tasks or TASKS):
        d = task_frame(win, task)
        out["tasks"][task] = {"description": TASKS[task]["desc"], "unit": TASKS[task]["unit"], "trip_unit": TASKS[task]["trip_unit"],
                              "rows": int(len(d)), "vehicles": int(d["veh_id"].nunique()),
                              "vehicles_by_powertrain": d.drop_duplicates("veh_id")["powertrain"].astype(str).value_counts().to_dict(),
                              "schemes": {}}
        for scheme in schemes:
            progress(f"  [{task} | {scheme}]")
            split = make_split(d, scheme)
            out["tasks"][task]["schemes"][scheme] = evaluate_models(d, split, task, scheme, save_dir=save_dir, progress=progress)
    return out


def save_metrics(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
