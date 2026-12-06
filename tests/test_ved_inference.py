"""Tests for src/models/ved_inference.py. Nothing is written to data/ or models/ (synthetic files live in tmp_path)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder

from src.models import ved_inference as vi
from src.models.ved_models import FEATURES_CAT, FEATURES_NUM

real_model = pytest.mark.skipif(not vi.DEFAULT_MODEL_PATH.is_file() or not vi.DEFAULT_VEHICLES_PATH.is_file(),
                                reason="trained VED model / vehicle table not present")


def _rows(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({
        "speed_mean_kmh": np.linspace(20, 60, n), "speed_max_kmh": np.linspace(30, 80, n), "speed_std_kmh": [5.0] * n,
        "accel_mean": [0.0] * n, "accel_pos_mean": [0.4] * n, "accel_neg_mean": [-0.4] * n, "accel_std": [0.6] * n,
        "frac_stopped": [0.1] * n, "pos_power_proxy": [1.0] * n, "oat_c": [15.0] * n,
        "hour": [8.0] * n, "dow": [2] * n, "month": [6] * n,
        "weight_lb": [3500.0] * n, "displacement_l": [2.0] * n, "n_cylinders": [4.0] * n, "turbo": [0.0] * n,
        "powertrain": ["ICE"] * n, "vehicle_class": ["Car"] * n, "transmission_group": ["AUTOMATIC"] * n,
    })


@pytest.fixture()
def tiny_bundle(tmp_path):
    """Synthetic bundle with a deliberately different column order than _rows(), to prove ordering is enforced."""
    num, cat = ["speed_mean_kmh", "weight_lb"], ["powertrain"]
    train = pd.DataFrame({"speed_mean_kmh": [10, 20, 30, 40.0], "weight_lb": [3000, 3500, 4000, 4500.0],
                          "powertrain": ["ICE", "HEV", "ICE", "HEV"]})
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)]).fit(train)
    model = LinearRegression().fit(pre.transform(train), [1.0, 2.0, 3.0, 4.0])
    path = tmp_path / "bundle.joblib"
    joblib.dump({"preprocessor": pre, "model": model, "features_numeric": num, "features_categorical": cat,
                 "target": vi.FUEL_TARGET, "unit": "L/h"}, path)
    vi.clear_model_cache()
    yield path
    vi.clear_model_cache()


# ----------------------------------------------------------------------------- loading
def test_model_loaded_once(tiny_bundle, monkeypatch):
    calls = []
    real_load = joblib.load
    monkeypatch.setattr(vi.joblib, "load", lambda p: calls.append(p) or real_load(p))
    X = pd.DataFrame({"powertrain": ["ICE"], "weight_lb": [3200.0], "speed_mean_kmh": [25.0]})
    for _ in range(3):
        vi.predict_rate(X, tiny_bundle)
    assert len(calls) == 1
    assert vi.load_model_bundle(tiny_bundle) is vi.load_model_bundle(tiny_bundle)


def test_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        vi.load_model_bundle(tmp_path / "nope.joblib")


def test_bad_bundle_rejected(tmp_path):
    p = tmp_path / "bad.joblib"
    joblib.dump({"model": 1}, p)
    vi.clear_model_cache()
    with pytest.raises(ValueError, match="missing keys"):
        vi.load_model_bundle(p)


def test_wrong_target_rejected(tiny_bundle, tmp_path):
    b = joblib.load(tiny_bundle)
    b.update(target="batt_kw", unit="kW")
    p = tmp_path / "ev.joblib"
    joblib.dump(b, p)
    with pytest.raises(ValueError, match="not a fuel rate"):
        vi.predict_rate(pd.DataFrame({"powertrain": ["ICE"], "weight_lb": [3000.0], "speed_mean_kmh": [20.0]}), p)


# ----------------------------------------------------------------------------- ordering / validation
def test_column_order_is_enforced(tiny_bundle):
    a = pd.DataFrame({"speed_mean_kmh": [25.0, 35.0], "weight_lb": [3200.0, 4100.0], "powertrain": ["ICE", "HEV"]})
    b = a[["powertrain", "weight_lb", "speed_mean_kmh"]].assign(extra=1)     # shuffled + extra column
    np.testing.assert_allclose(vi.predict_rate(a, tiny_bundle), vi.predict_rate(b, tiny_bundle))
    X = vi.validate_features(b, vi.load_model_bundle(tiny_bundle))
    assert list(X.columns) == ["speed_mean_kmh", "weight_lb", "powertrain"]


def test_missing_columns_reported(tiny_bundle):
    X = pd.DataFrame({"speed_mean_kmh": [25.0]})
    with pytest.raises(vi.InferenceInputError, match="weight_lb.*powertrain|powertrain.*weight_lb"):
        vi.predict_rate(X, tiny_bundle)


def test_not_a_dataframe_and_empty(tiny_bundle):
    with pytest.raises(vi.InferenceInputError):
        vi.predict_rate({"speed_mean_kmh": [1]}, tiny_bundle)
    with pytest.raises(vi.InferenceInputError, match="no rows"):
        vi.predict_rate(pd.DataFrame(columns=["speed_mean_kmh", "weight_lb", "powertrain"]), tiny_bundle)


def test_wrong_types(tiny_bundle):
    X = pd.DataFrame({"speed_mean_kmh": ["fast"], "weight_lb": [3000.0], "powertrain": ["ICE"]})
    with pytest.raises(vi.InferenceInputError, match="numeric dtype"):
        vi.predict_rate(X, tiny_bundle)
    X = pd.DataFrame({"speed_mean_kmh": [20.0], "weight_lb": [3000.0], "powertrain": [3]})
    with pytest.raises(vi.InferenceInputError, match="strings"):
        vi.predict_rate(X, tiny_bundle)


@pytest.mark.parametrize("col,val", [("speed_mean_kmh", np.inf), ("speed_mean_kmh", -5.0), ("weight_lb", 10.0)])
def test_invalid_values(tiny_bundle, col, val):
    X = pd.DataFrame({"speed_mean_kmh": [20.0], "weight_lb": [3000.0], "powertrain": ["ICE"]})
    X[col] = val
    with pytest.raises(vi.InferenceInputError):
        vi.predict_rate(X, tiny_bundle)


def test_nan_numeric_imputed_and_nan_category_unknown(tiny_bundle):
    X = pd.DataFrame({"speed_mean_kmh": [np.nan], "weight_lb": [3000.0], "powertrain": [None]})
    assert np.isfinite(vi.predict_rate(X, tiny_bundle)).all()


def test_predictions_clipped_at_zero(tiny_bundle):
    X = pd.DataFrame({"speed_mean_kmh": [0.0], "weight_lb": [500.0], "powertrain": ["ICE"]})
    assert (vi.predict_rate(X, tiny_bundle) >= 0).all()


# ----------------------------------------------------------------------------- real saved model + VED static data
@real_model
def test_real_model_valid_prediction():
    bundle = vi.load_model_bundle()
    assert vi.expected_features(bundle) == FEATURES_NUM + FEATURES_CAT
    pred = vi.predict_rate(_rows(5))
    assert pred.shape == (5,) and np.isfinite(pred).all() and (pred >= 0).all()
    assert pred.max() < 60                                  # L/h sanity bound for a passenger vehicle
    shuffled = _rows(5)[list(reversed(_rows(5).columns))]
    np.testing.assert_allclose(vi.predict_rate(shuffled), pred)


@real_model
def test_real_model_missing_feature():
    with pytest.raises(vi.InferenceInputError, match="accel_std"):
        vi.predict_rate(_rows().drop(columns=["accel_std"]))


@real_model
def test_vehicle_profile_lookup():
    prof = vi.get_vehicle_profile(2)
    assert prof["powertrain"] == "ICE" and prof["displacement_l"] == 2.0 and prof["turbo"] == 1.0
    driving = _rows(2)[vi.DRIVING_FEATURES]
    X = vi.with_vehicle_profile(driving, prof)
    assert len(X) == 2 and "weight_lb" in X
    assert np.isfinite(vi.predict_rate(X)).all()
    with pytest.raises(KeyError):
        vi.get_vehicle_profile(-1)
