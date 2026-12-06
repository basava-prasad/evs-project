"""Gridded CO2-emission model (CHETNA-Road, Bengaluru 2021) used as the route "pollution exposure" layer.

Target: tonnes of CO2 per grid cell per day. Features: position, calendar, and the length of each road class inside
the cell (from the OSM road graph). Two honest tests:

* **later months** (train Jan-Sep, validate Oct, test Nov-Dec) against "this cell's training mean";
* **unseen areas** (blocks of cells held out) against the overall mean - this is what filling cells with no data needs.

The exposure grid used for routing keeps the dataset's own values (month x weekday climatology) wherever it has them;
the spatial model is only used for cells where the dataset is empty.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from src.utils.paths import MODELS_DIR, RAW_DIR

CO2_FILE = RAW_DIR / "air_quality" / "co2_emission.nc"
MODEL_DIR = MODELS_DIR / "trained" / "co2_grid"
EXPOSURE_FILE = MODEL_DIR / "exposure_grid.npz"
SEED = 42
CLASS_GROUPS = {"road_major": ("motorway", "motorway_link", "trunk", "trunk_link"), "road_primary": ("primary", "primary_link"),
                "road_secondary": ("secondary", "secondary_link"), "road_tertiary": ("tertiary", "tertiary_link"),
                "road_residential": ("residential", "living_street", "unclassified", "road"), "road_service": ("service",)}
SPATIAL = ["lat", "lon", *CLASS_GROUPS, "road_total_3x3"]
TEMPORAL = ["month", "dow", "doy_sin", "doy_cos"]


def read_grid(path: Path = CO2_FILE) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """(co2[time, lat, lon] with NaN for empty cells, lat, lon, dates). The file is only read."""
    import netCDF4

    with netCDF4.Dataset(path) as d:
        co2 = np.ma.filled(np.ma.masked_invalid(d["co2"][:]).astype("float64"), np.nan)
        lat, lon = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
        dates = pd.to_datetime("2021-01-01") + pd.to_timedelta(np.asarray(d["time"][:]), unit="D")
    return co2, lat, lon, pd.DatetimeIndex(dates)


def road_features(ways: pd.DataFrame, lat: np.ndarray, lon: np.ndarray) -> pd.DataFrame:
    """Kilometres of road per class in every grid cell (rows ordered lat-major), from way midpoints and lengths."""
    dlat, dlon = float(np.diff(lat).mean()), float(np.diff(lon).mean())
    i = np.round((ways["lat"].to_numpy() - lat[0]) / dlat).astype(int)
    j = np.round((ways["lon"].to_numpy() - lon[0]) / dlon).astype(int)
    inside = (i >= 0) & (i < len(lat)) & (j >= 0) & (j < len(lon))
    out = {}
    for name, classes in CLASS_GROUPS.items():
        m = inside & ways["highway"].isin(classes).to_numpy()
        g = np.zeros((len(lat), len(lon)))
        np.add.at(g, (i[m], j[m]), ways["length_m"].to_numpy()[m] / 1000.0)
        out[name] = g
    total = sum(out.values())
    pad = np.pad(total, 1)
    out["road_total_3x3"] = sum(pad[1 + a:pad.shape[0] - 1 + a, 1 + b:pad.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1))
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return pd.DataFrame({"lat": la.ravel(), "lon": lo.ravel(), **{k: v.ravel() for k, v in out.items()}})


def _metrics(y, p) -> dict:
    err = y - p
    return {"n": int(len(y)), "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "r2": 1 - float((err ** 2).sum() / ((y - y.mean()) ** 2).sum())}


def _models() -> dict:
    from xgboost import XGBRegressor

    return {"ridge": lambda: Ridge(alpha=1.0),
            "random_forest": lambda: RandomForestRegressor(n_estimators=60, min_samples_leaf=20, max_samples=0.5,
                                                           max_features=0.6, n_jobs=-1, random_state=SEED),
            "hist_gb": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=SEED),
            "xgboost": lambda: XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=7, subsample=0.8,
                                            colsample_bytree=0.8, n_jobs=-1, random_state=SEED)}


def train_grid(ways: pd.DataFrame, out_dir: Path = MODEL_DIR, co2_file: Path = CO2_FILE, sample: int = 150_000) -> dict:
    co2, lat, lon, dates = read_grid(co2_file)
    cells = road_features(ways, lat, lon)
    nt, nc = len(dates), len(cells)
    y = co2.reshape(nt, nc)
    t_idx, c_idx = np.nonzero(np.isfinite(y))
    target = y[t_idx, c_idx]
    doy = dates.dayofyear.to_numpy()
    cal = pd.DataFrame({"month": dates.month, "dow": dates.dayofweek, "doy_sin": np.sin(2 * np.pi * doy / 365),
                        "doy_cos": np.cos(2 * np.pi * doy / 365)})
    rng = np.random.default_rng(SEED)

    def frame(rows: np.ndarray, cols: list[str]) -> pd.DataFrame:
        X = cells.iloc[c_idx[rows]].reset_index(drop=True)
        return pd.concat([X, cal.iloc[t_idx[rows]].reset_index(drop=True)], axis=1)[cols]

    def draw(rows: np.ndarray, n: int) -> np.ndarray:
        return rows if len(rows) <= n else np.sort(rng.choice(rows, n, replace=False))

    month = dates.month.to_numpy()[t_idx]
    tr, va, te = np.flatnonzero(month <= 9), np.flatnonzero(month == 10), np.flatnonzero(month >= 11)
    cols = SPATIAL + TEMPORAL
    cell_sum = np.bincount(c_idx[tr], weights=target[tr], minlength=nc)
    cell_n = np.bincount(c_idx[tr], minlength=nc)
    cell_mean = np.where(cell_n > 0, cell_sum / np.maximum(cell_n, 1), target[tr].mean())
    temporal = {"baseline_cell_mean": {"val": _metrics(target[va], cell_mean[c_idx[va]]),
                                       "test": _metrics(target[te], cell_mean[c_idx[te]])}}
    tr_s = draw(tr, sample)
    Xtr, Xva, Xte = frame(tr_s, cols), frame(va, cols), frame(te, cols)
    for name, make in _models().items():
        m = make().fit(Xtr, target[tr_s])
        temporal[name] = {"val": _metrics(target[va], m.predict(Xva)), "test": _metrics(target[te], m.predict(Xte))}

    # unseen areas: 8x8-cell blocks held out
    i, j = np.divmod(c_idx, len(lon))
    block = (i // 8) * 100 + (j // 8)
    keep = draw(np.arange(len(target)), sample)
    Xs, ys, gs = frame(keep, SPATIAL), target[keep], block[keep]
    spatial = {}
    folds = list(GroupKFold(n_splits=5).split(Xs, ys, gs))
    base = np.empty(len(ys))
    for a, b in folds:
        base[b] = ys[a].mean()
    spatial["baseline_mean"] = _metrics(ys, base)
    for name, make in _models().items():
        pred = np.empty(len(ys))
        for a, b in folds:
            pred[b] = make().fit(Xs.iloc[a], ys[a]).predict(Xs.iloc[b])
        spatial[name] = _metrics(ys, pred)
    best_spatial = min((k for k in spatial if not k.startswith("baseline")), key=lambda k: spatial[k]["rmse"])
    best_temporal = min(temporal, key=lambda k: temporal[k]["val"]["rmse"])

    filler = _models()[best_spatial]().fit(Xs, ys)
    filled = np.clip(filler.predict(cells[SPATIAL]), 0, None)
    has_road = (cells["road_total_3x3"] > 0).to_numpy()
    grid = np.empty((12, 7, nc), dtype="float32")
    months, dows = dates.month.to_numpy(), dates.dayofweek.to_numpy()
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN cells are expected
        for m in range(1, 13):
            for d in range(7):
                clim = np.nanmean(y[(months == m) & (dows == d)], axis=0)
                grid[m - 1, d] = np.where(np.isfinite(clim), clim, np.where(has_road, filled, 0.0))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / EXPOSURE_FILE.name, grid=grid.reshape(12, 7, len(lat), len(lon)), lat=lat, lon=lon,
                        scale=float(np.nanpercentile(y, 95)))
    joblib.dump({"model": filler, "name": best_spatial, "features": SPATIAL}, out_dir / "co2_spatial.joblib", compress=3)
    return {"data": {"days": nt, "cells": nc, "cell_days_with_data": int(len(target)),
                     "empty_share": float(1 - len(target) / y.size), "mean_t_per_day": float(target.mean()),
                     "training_rows_sampled": int(len(tr_s))},
            "later_months": temporal, "unseen_areas": spatial, "best_later_months_by_val": best_temporal,
            "spatial_fill_model": best_spatial}


class Exposure:
    """Look up the emission density (tonnes CO2 per cell per day), normalised to 0..1, at any position."""

    def __init__(self, path: Path = EXPOSURE_FILE):
        z = np.load(path)
        self.grid, self.lat, self.lon, self.scale = z["grid"], z["lat"], z["lon"], float(z["scale"])

    def lookup(self, lon: np.ndarray, lat: np.ndarray, month: int, dow: int) -> np.ndarray:
        i = np.round((lat - self.lat[0]) / np.diff(self.lat).mean()).astype(int)
        j = np.round((lon - self.lon[0]) / np.diff(self.lon).mean()).astype(int)
        inside = (i >= 0) & (i < len(self.lat)) & (j >= 0) & (j < len(self.lon))
        out = np.zeros(len(lon))
        out[inside] = self.grid[month - 1, dow][i[inside], j[inside]]
        return np.clip(out / self.scale, 0.0, 1.0)
