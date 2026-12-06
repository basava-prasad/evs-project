"""VED fuel-rate inference: load a saved model bundle once, validate inputs, predict L/h.

The bundles in ``models/trained/ved/*.joblib`` are written by ``src.models.ved_models.evaluate_models``; they are
only *read* here (nothing is retrained or rewritten). Each bundle holds the fitted preprocessor, the model and the
exact feature lists (numeric + categorical) the preprocessor was fitted on.

Typical use::

    profile = get_vehicle_profile(veh_id=2)                    # from the VED static tables
    X = with_vehicle_profile(driving_features_df, profile)     # adds weight_lb, powertrain, ...
    fuel_lph = predict_rate(X)                                 # np.ndarray, litres per hour
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.ved_features import DRIVING_FEATURES, SPEC_CATEGORICAL, SPEC_NUMERIC
from src.utils.paths import MODELS_DIR, PROCESSED_DIR

# Default: best unseen-vehicle model for the MAF-derived fuel rate (ICE/HEV/PHEV).
DEFAULT_MODEL_PATH = MODELS_DIR / "trained" / "ved" / "fuel_maf__vehicle__hist_gb.joblib"
DEFAULT_VEHICLES_PATH = PROCESSED_DIR / "fuel_consumption" / "ved" / "ved_vehicles.parquet"
FUEL_TARGET = "fuel_lph_maf"
REQUIRED_BUNDLE_KEYS = ("preprocessor", "model", "features_numeric", "features_categorical", "target", "unit")
UNKNOWN_CATEGORY = "UNKNOWN"          # same fill value used when the training windows were built (merge_specs)

# Physically plausible inclusive ranges; values outside are rejected rather than silently predicted on.
VALUE_RANGES: dict[str, tuple[float, float]] = {
    "speed_mean_kmh": (0, 250), "speed_max_kmh": (0, 250), "speed_std_kmh": (0, 150),
    "frac_stopped": (0, 1), "hour": (0, 24), "dow": (0, 6), "month": (1, 12),
    "oat_c": (-60, 60), "weight_lb": (500, 30000), "displacement_l": (0, 12), "n_cylinders": (0, 16),
    "turbo": (0, 1),
}


class InferenceInputError(ValueError):
    """The feature frame is unusable (missing columns, wrong types, non-finite or implausible values)."""


# ----------------------------------------------------------------------------- model loading (cached)
@lru_cache(maxsize=8)
def _load_bundle_cached(resolved: str) -> dict:
    bundle = joblib.load(resolved)
    if not isinstance(bundle, dict):
        raise ValueError(f"{resolved}: not a VED model bundle (expected dict, got {type(bundle).__name__})")
    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"{resolved}: bundle is missing keys {missing}")
    return bundle


def load_model_bundle(path: str | Path | None = None) -> dict:
    """Load (once per path, then served from cache) a saved VED model bundle."""
    p = Path(path) if path is not None else DEFAULT_MODEL_PATH
    if not p.is_file():
        raise FileNotFoundError(f"VED model file not found: {p}")
    return _load_bundle_cached(str(p.resolve()))


def clear_model_cache() -> None:
    _load_bundle_cached.cache_clear()
    _load_profiles_cached.cache_clear()


def expected_features(bundle: dict) -> list[str]:
    """Feature names in the exact order the preprocessor was fitted on."""
    return list(bundle["features_numeric"]) + list(bundle["features_categorical"])


# ----------------------------------------------------------------------------- vehicle profiles (VED static data)
@lru_cache(maxsize=4)
def _load_profiles_cached(resolved: str) -> pd.DataFrame:
    df = pd.read_parquet(resolved)
    cols = ["veh_id", *SPEC_CATEGORICAL, *SPEC_NUMERIC]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{resolved}: vehicle table lacks columns {missing}")
    out = df[cols].copy()
    out["turbo"] = out["turbo"].astype("float64")
    for c in SPEC_CATEGORICAL:
        out[c] = out[c].astype("object").where(out[c].notna(), UNKNOWN_CATEGORY)
    return out.drop_duplicates("veh_id").set_index("veh_id")


def load_vehicle_profiles(path: str | Path | None = None) -> pd.DataFrame:
    """VED static vehicle table (built from VED_Static_Data_*.xlsx by the VED pipeline), indexed by veh_id."""
    p = Path(path) if path is not None else DEFAULT_VEHICLES_PATH
    if not p.is_file():
        raise FileNotFoundError(f"VED vehicle table not found: {p} (run 'python main.py ved ingest' first)")
    return _load_profiles_cached(str(p.resolve()))


def get_vehicle_profile(veh_id: int, path: str | Path | None = None) -> dict:
    """Spec columns the model needs for one VED vehicle id. Raises KeyError for an unknown id."""
    prof = load_vehicle_profiles(path)
    if veh_id not in prof.index:
        raise KeyError(f"unknown VED vehicle id {veh_id!r}")
    row = prof.loc[veh_id]
    return {c: (row[c] if c in SPEC_CATEGORICAL else (None if pd.isna(row[c]) else float(row[c])))
            for c in [*SPEC_CATEGORICAL, *SPEC_NUMERIC]}


def with_vehicle_profile(driving: pd.DataFrame, profile: dict) -> pd.DataFrame:
    """Return a copy of ``driving`` with the vehicle spec columns added (same value on every row)."""
    if not isinstance(driving, pd.DataFrame):
        raise InferenceInputError(f"expected a pandas DataFrame, got {type(driving).__name__}")
    out = driving.copy()
    for k, v in profile.items():
        out[k] = np.nan if v is None else v
    return out


# ----------------------------------------------------------------------------- validation
def validate_features(features_df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Check the frame and return a *new* frame with exactly the expected columns, in the preprocessor's order."""
    if not isinstance(features_df, pd.DataFrame):
        raise InferenceInputError(f"features_df must be a pandas DataFrame, got {type(features_df).__name__}")
    if len(features_df) == 0:
        raise InferenceInputError("features_df has no rows")
    num, cat = list(bundle["features_numeric"]), list(bundle["features_categorical"])
    missing = [c for c in num + cat if c not in features_df.columns]
    if missing:
        raise InferenceInputError(f"missing required feature columns: {missing}")

    X = features_df[num + cat].copy()                 # selection also fixes the column order
    bad_type = []
    for c in num:
        s = X[c]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            X[c] = s.astype("float64")
        else:
            bad_type.append(f"{c} ({s.dtype})")
    if bad_type:
        raise InferenceInputError(f"numeric features must have a numeric dtype: {bad_type}")
    for c in cat:
        s = X[c]
        if not (pd.api.types.is_string_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object):
            raise InferenceInputError(f"categorical feature {c!r} must hold strings, got dtype {s.dtype}")
        if s.dropna().map(lambda v: not isinstance(v, str)).any():
            raise InferenceInputError(f"categorical feature {c!r} contains non-string values")
        X[c] = s.astype("object").where(s.notna(), UNKNOWN_CATEGORY)

    arr = X[num].to_numpy()
    if np.isinf(arr).any():
        cols = [c for c in num if np.isinf(X[c].to_numpy()).any()]
        raise InferenceInputError(f"infinite values in: {cols}")
    problems = []
    for c, (lo, hi) in VALUE_RANGES.items():
        if c in X.columns:
            v = X[c].dropna()
            n_bad = int(((v < lo) | (v > hi)).sum())
            if n_bad:
                problems.append(f"{c}: {n_bad} value(s) outside [{lo}, {hi}]")
    if problems:
        raise InferenceInputError("implausible values: " + "; ".join(problems))
    # NaN is allowed in numeric columns: the saved preprocessor median-imputes them (and adds missing-indicators).
    return X


# ----------------------------------------------------------------------------- prediction
def predict_rate(features_df: pd.DataFrame, model_path: str | Path | None = None) -> np.ndarray:
    """Estimated fuel consumption in L/h, one value per row of ``features_df``.

    The model predicts the MAF-derived fuel rate (an estimate, not a metered value). Predictions are clipped at 0
    because a negative fuel rate is not physical.
    """
    bundle = load_model_bundle(model_path)
    if bundle["target"] != FUEL_TARGET or bundle["unit"] != "L/h":
        raise ValueError(f"model predicts {bundle['target']} in {bundle['unit']}, not a fuel rate in L/h")
    X = validate_features(features_df, bundle)
    Z = bundle["preprocessor"].transform(X)
    pred = np.asarray(bundle["model"].predict(Z), dtype="float64")
    return np.clip(pred, 0.0, None)


__all__ = ["DRIVING_FEATURES", "InferenceInputError", "clear_model_cache", "expected_features", "get_vehicle_profile",
           "load_model_bundle", "load_vehicle_profiles", "predict_rate", "validate_features", "with_vehicle_profile"]
