"""ML dataset preparation for the traffic data: validate -> clean -> features -> target -> select -> time split.

Read-only on data/raw and on the live store (data/live_traffic). Writes only derived files:
  data/processed/traffic/kaggle_traffic_clean.parquet
  data/processed/ml/kaggle_traffic/{train,val,test}.parquet + manifest.json
  data/processed/ml/tomtom_live/{features_all,train,val,test}.parquet + manifest.json + split_manifest.json
No model is trained. Reference baselines (a constant and a per-location mean, fitted on train) only show how much signal there is.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data import traffic_cleaning as C
from src.data import traffic_schema as S
from src.features import splits as SP
from src.features import traffic_features as F
from src.utils.paths import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR

KAGGLE_RAW = RAW_DIR / "traffic" / "Banglore_traffic_Dataset.csv"
KAGGLE_CLEAN = PROCESSED_DIR / "traffic" / "kaggle_traffic_clean.parquet"
ML_DIR = PROCESSED_DIR / "ml"


def _rel(path: Path | str) -> str:
    """Project-relative path (keeps reports free of machine-specific absolute paths)."""
    p = Path(path)
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def _jsonable(o):
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=_jsonable), encoding="utf-8")


def _null_rates(parts: dict[str, pd.DataFrame], cols: list[str]) -> dict:
    return {s: {c: round(float(d[c].isna().mean()), 4) for c in cols} for s, d in parts.items()}


# =========================================================================== Kaggle
def prepare_kaggle(raw_csv: Path = KAGGLE_RAW, out_dir: Path = ML_DIR / "kaggle_traffic", clean_path: Path = KAGGLE_CLEAN,
                   train_frac: float = 0.70, val_frac: float = 0.15, gap_days: int = 0) -> dict:
    raw = pd.read_csv(raw_csv)                                                # read-only
    rep = S.validate_kaggle_raw(raw)
    result: dict = {"dataset": "kaggle_bangalore_traffic", "created_utc": _now(), "source_file": _rel(raw_csv),
                    "source_sha256": _sha256(raw_csv), "validation": rep.to_dict()}
    if not rep.passed:
        result["status"] = "validation_failed"
        return result

    clean, actions = C.clean_kaggle(raw)
    _write(clean, clean_path)
    feats = F.build_kaggle_features(clean)

    gap = pd.Timedelta(days=gap_days)
    cut = SP.compute_cutoffs(feats["date"], train_frac, val_frac, gap)
    parts = SP.split_frame(feats, "date", cut)
    leak = SP.check_no_leakage(parts, "date", gap)

    forecast_screen = F.screen_features(parts["train"], F.KAGGLE_FORECAST_CANDIDATES, F.KAGGLE_TARGET)   # TRAIN only
    nowcast_screen = F.screen_features(parts["train"], F.KAGGLE_NOWCAST_CANDIDATES, F.KAGGLE_TARGET)
    fc_sel, redundant = F.drop_redundant(forecast_screen.loc[forecast_screen.selected, "feature"].tolist(), parts["train"])
    nc_sel = nowcast_screen.loc[nowcast_screen.selected, "feature"].tolist()
    cols = list(dict.fromkeys(["date", "location_id", F.KAGGLE_TARGET, *fc_sel, *nc_sel]))
    out = {k: v[cols].reset_index(drop=True) for k, v in parts.items()}
    for k, v in out.items():
        _write(v, out_dir / f"{k}.parquet")

    result.update(
        status="ready", cleaning=actions, target=F.KAGGLE_TARGET, target_why=F.KAGGLE_TARGET_WHY,
        leakage_excluded=F.KAGGLE_LEAKAGE,
        features={"forecast_selected": fc_sel, "nowcast_extra_selected": nc_sel, "dropped_redundant": redundant,
                  "forecast_screening": forecast_screen.to_dict("records"), "nowcast_screening": nowcast_screen.to_dict("records")},
        split={"key": "date", "train_frac": train_frac, "val_frac": val_frac, "gap_days": gap_days, "cutoffs": cut.to_json(),
               "summary": leak, "excluded_from_all_splits_purged": int(len(feats) - sum(len(v) for v in parts.values()))},
        null_rates=_null_rates(out, [c for c in cols if c not in ("date", "location_id")]),
        reference_baselines=F.reference_baselines(parts, F.KAGGLE_TARGET, "location_id"),
        outputs={"clean": _rel(clean_path), **{k: _rel(out_dir / f"{k}.parquet") for k in out}})
    write_manifest(out_dir / "manifest.json", result)
    return result


# =========================================================================== live TomTom
def read_live_store(root: Path) -> tuple[pd.DataFrame, list[dict], dict]:
    """Read every run file. Unreadable / wrong-schema files are quarantined (listed, never modified or deleted)."""
    from src.data.live_traffic import history as H

    files = H.run_files(root)
    frames, quarantined = [], []
    for f in files:
        try:
            d = pd.read_parquet(f)
        except Exception as exc:                                  # corrupt or still being written by another process
            quarantined.append({"file": f.name, "reason": f"unreadable parquet ({type(exc).__name__})"})
            continue
        missing = [c for c in S.LIVE_REQUIRED if c not in d.columns]
        if missing:
            quarantined.append({"file": f.name, "reason": f"missing columns {missing[:4]}"})
            continue
        frames.append(d)
    readings = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=S.LIVE_REQUIRED)
    fp = hashlib.sha256("\n".join(f.name for f in files).encode()).hexdigest()
    return readings, quarantined, {"run_files_found": len(files), "run_files_used": len(frames), "store_fingerprint": fp}


def prepare_live(root: Path | None = None, out_dir: Path = ML_DIR / "tomtom_live", min_days: float = 14.0, min_cycles: int = 20,
                 train_frac: float = 0.70, val_frac: float = 0.15, gap_minutes: float = 0.0, refreeze: bool = False) -> dict:
    from src.data.live_traffic import history as H

    root = root or H.live_root()
    readings, quarantined, store = read_live_store(root)
    reg_path = root / "query_points.csv"
    known = set(pd.read_csv(reg_path).location_id) if reg_path.exists() else None
    rep, valid, reason = S.validate_live_runs(readings, known)
    result: dict = {"dataset": "tomtom_live", "created_utc": _now(), "store": _rel(root), **store, "files_quarantined": quarantined,
                    "validation": rep.to_dict()}
    clean, actions = C.clean_live(readings, valid, reason) if len(readings) else (pd.DataFrame(), {"readings_in": 0})
    result["cleaning"] = actions
    if clean.empty:
        result["status"] = "no_data"
        write_manifest(out_dir / "manifest.json", result)
        return result

    feats = F.build_live_features(clean)
    cols_meta = ["fetched_at_utc", "collected_at_utc", "location_id"]
    cand = list(F.LIVE_FORECAST_CANDIDATES)
    keep_cols = cols_meta + [F.LIVE_TARGET, *cand]
    keep_cols = list(dict.fromkeys(keep_cols))
    _write(feats[keep_cols], out_dir / "features_all.parquet")
    span_days = (feats["fetched_at_utc"].max() - feats["fetched_at_utc"].min()).total_seconds() / 86400
    n_cycles = int(feats["collected_at_utc"].nunique())
    result.update(target=F.LIVE_TARGET, target_why=F.LIVE_TARGET_WHY, leakage_excluded=F.LIVE_LEAKAGE,
                  data={"readings": len(feats), "cycles": n_cycles, "locations": int(feats.location_id.nunique()),
                        "first_reading_utc": feats["fetched_at_utc"].min(), "last_reading_utc": feats["fetched_at_utc"].max(),
                        "span_days": round(span_days, 3), "readings_per_location": feats.location_id.value_counts().to_dict()},
                  features={"candidates": cand},
                  outputs={"features_all": _rel(out_dir / "features_all.parquet")})
    if span_days < min_days or n_cycles < min_cycles:
        result["status"] = "insufficient_for_split"
        result["status_detail"] = (f"{span_days:.2f} days / {n_cycles} cycles collected; need >= {min_days:g} days and >= {min_cycles} cycles "
                                   "before a split is frozen (validation/test would otherwise cover a few hours and miss the weekly pattern)")
        write_manifest(out_dir / "manifest.json", result)
        return result

    # --- time split on the collection-cycle time. Cutoffs are FROZEN the first time they are computed: later readings
    #     append to the test set instead of moving the train/validation boundary (which would leak old test data into training).
    frozen = out_dir / "split_manifest.json"
    gap = pd.Timedelta(minutes=gap_minutes)
    if frozen.exists() and not refreeze:
        cut = SP.Cutoffs.from_json(json.loads(frozen.read_text(encoding="utf-8")))
        policy = "frozen (loaded from split_manifest.json; new readings go to test)"
    else:
        cut = SP.compute_cutoffs(feats["collected_at_utc"], train_frac, val_frac, gap)
        write_manifest(frozen, {"frozen_at_utc": _now(), "cutoffs": cut.to_json(), **cut.to_json(), "train_frac": train_frac,
                                "val_frac": val_frac, "frozen_on_cycles": n_cycles, "frozen_on_last_reading_utc": feats["fetched_at_utc"].max()})
        policy = "newly frozen"
    parts = SP.split_frame(feats, "collected_at_utc", cut)
    try:
        leak = SP.check_no_leakage(parts, "collected_at_utc", cut.gap)
    except SP.SplitLeakageError as exc:
        result.update(status="split_not_possible", status_detail=str(exc), split={"policy": policy, "cutoffs": cut.to_json()})
        write_manifest(out_dir / "manifest.json", result)
        return result
    screen = F.screen_features(parts["train"], F.LIVE_FORECAST_CANDIDATES, F.LIVE_TARGET)        # informational, TRAIN only
    usable = [c for c in cand if parts["train"][c].notna().any()]
    out = {k: v[list(dict.fromkeys(cols_meta + [F.LIVE_TARGET, *usable]))].reset_index(drop=True) for k, v in parts.items()}
    for k, v in out.items():
        _write(v, out_dir / f"{k}.parquet")
    result.update(
        status="ready",
        features={"candidates": cand, "usable_in_train": usable,
                  "note": "Features are kept by domain rules (all are known before the reading); screening below is informational until months of data exist.",
                  "screening": screen.to_dict("records")},
        split={"key": "collected_at_utc", "policy": policy, "cutoffs": cut.to_json(), "gap_minutes": gap_minutes, "summary": leak,
               "purged": int(len(feats) - sum(len(v) for v in parts.values()))},
        null_rates=_null_rates(out, [c for c in usable]),
        reference_baselines=F.reference_baselines(parts, F.LIVE_TARGET, "location_id"),
        outputs={**result["outputs"], **{k: _rel(out_dir / f"{k}.parquet") for k in out}})
    write_manifest(out_dir / "manifest.json", result)
    return result
