"""Models for the Kaggle Bangalore traffic dataset (daily average speed per road).

Reported for completeness and compared with simple baselines on the same time split. These models are NOT used for
routing: the data have no hour of day and behave like location mean plus noise (docs/ml/KAGGLE_TRAFFIC_FINDINGS.md).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import splits as SP
from src.features import traffic_features as F
from src.features import traffic_pipeline as P
from src.models import traffic_models as T
from src.utils.paths import MODELS_DIR

MODEL_DIR = MODELS_DIR / "trained" / "kaggle"


def _metrics(y, p) -> dict:
    y, p = np.asarray(y, "float64"), np.asarray(p, "float64")
    err = y - p
    return {"n": int(len(y)), "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "r2": 1 - float((err ** 2).sum() / ((y - y.mean()) ** 2).sum())}


def train_kaggle(out_dir: Path = MODEL_DIR) -> dict:
    man = P.prepare_kaggle()
    if man["status"] != "ready":
        raise ValueError(f"Kaggle data not ready: {man['status']}")
    feats = F.build_kaggle_features(pd.read_parquet(P.KAGGLE_CLEAN))
    cut = SP.Cutoffs.from_json(man["split"]["cutoffs"])
    parts = SP.split_frame(feats, "date", cut)
    SP.check_no_leakage(parts, "date", cut.gap)
    tv = pd.concat([parts["train"], parts["val"]])
    target = F.KAGGLE_TARGET
    out: dict = {"split": man["split"]["summary"], "target": target, "feature_sets": {}}
    for set_name, cand in (("forecast", F.KAGGLE_FORECAST_CANDIDATES),
                           ("nowcast", {**F.KAGGLE_FORECAST_CANDIDATES, **F.KAGGLE_NOWCAST_CANDIDATES})):
        cats = [c for c, k in cand.items() if k == "cat"]
        cols = list(cand)
        prep = lambda d: d[cols].assign(**{c: d[c].astype(str) for c in cats},  # noqa: E731
                                        **{c: d[c].astype(float) for c in cols if c not in cats})
        res = {}
        for split_name in ("val", "test"):
            fit = parts["train"] if split_name == "val" else tv
            ev = parts[split_name]
            means = fit.groupby("location_id")[target].mean()
            res.setdefault("baseline_location_mean", {})[split_name] = _metrics(
                ev[target], ev["location_id"].map(means).fillna(fit[target].mean()))
            for name, model in T.candidates([c for c in cols if c not in cats], cats).items():
                model.fit(prep(fit), fit[target])
                res.setdefault(name, {})[split_name] = _metrics(ev[target], model.predict(prep(ev)))
        best = min(res, key=lambda k: res[k]["val"]["rmse"])
        out["feature_sets"][set_name] = {"features": cols, "results": res, "best_by_val": best}
        if not best.startswith("baseline"):
            model = T.candidates([c for c in cols if c not in cats], cats)[best].fit(prep(tv), tv[target])
            out_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": model, "features": cols, "categorical": cats}, out_dir / f"speed_{set_name}.joblib",
                        compress=3)
    return out
