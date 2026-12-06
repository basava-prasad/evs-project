"""VED pipeline orchestration: ingest -> clean -> 1 Hz -> windows -> processed datasets + summary JSON.

Outputs (all derived and regenerable; raw files are never modified):
    data/interim/fuel_consumption/ved/*.parquet            typed copy of each weekly CSV
    data/processed/fuel_consumption/ved/ved_windows_10s.parquet   modelling table (one row per 10 s driving window)
    data/processed/fuel_consumption/ved/ved_vehicles.parquet      merged static vehicle table
    data/processed/fuel_consumption/ved/ved_processing_summary.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ved_clean as C
from src.data import ved_ingest as I
from src.features import ved_features as F
from src.utils.paths import PROCESSED_DIR

VED_PROCESSED = PROCESSED_DIR / "fuel_consumption" / "ved"
WINDOWS_PATH = VED_PROCESSED / "ved_windows_10s.parquet"
VEHICLES_PATH = VED_PROCESSED / "ved_vehicles.parquet"
SUMMARY_PATH = VED_PROCESSED / "ved_processing_summary.json"
AUDIT_PATH = VED_PROCESSED / "ved_audit.json"


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    raise TypeError(type(o))


def ingest_stage(limit: int | None = None, force: bool = False, progress=print) -> dict:
    res = I.ingest(limit=limit, force=force, progress=progress)
    VED_PROCESSED.mkdir(parents=True, exist_ok=True)
    res["vehicles"].to_parquet(VEHICLES_PATH, index=False)
    audit = {"files": res["files"], "vehicle_checks": vehicle_checks(res["vehicles"], res["files"]),
             "totals": {"files": len(res["files"]), "rows": sum(a["rows"] for a in res["files"])}}
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, default=_json), encoding="utf-8")
    return res


def vehicle_checks(vehicles: pd.DataFrame, audits: list[dict]) -> dict:
    """Static-table integrity and data<->static mapping."""
    ids = vehicles["veh_id"]
    return {
        "static_vehicles": int(len(vehicles)),
        "duplicate_veh_id": int(ids.duplicated().sum()),
        "by_powertrain": vehicles["powertrain"].value_counts().to_dict(),
        "missing_weight": int(vehicles["weight_lb"].isna().sum()),
        "missing_displacement": int(vehicles["displacement_l"].isna().sum()),
        "missing_transmission": int(vehicles["transmission"].isna().sum()),
        "missing_vehicle_class": int(vehicles["vehicle_class"].isna().sum()),
        "files_with_unmapped_vehicles": [a["file"] for a in audits if a["unmapped_vehicles"]],
    }


def process_stage(limit: int | None = None, progress=print) -> dict:
    """Clean + feature-engineer every weekly parquet into one windows table."""
    t0 = time.time()
    vehicles = pd.read_parquet(VEHICLES_PATH) if VEHICLES_PATH.exists() else I.load_static_vehicles()
    files = sorted(I.VED_INTERIM.glob("VED_*_week.parquet"))
    if limit:
        files = files[:limit]
    if not files:
        raise FileNotFoundError("no interim parquet files; run the 'ingest' stage first")
    masked_total: dict[str, int] = {}
    parts, seconds_total, accel_masked, rows_total, trip_day_inconsistent = [], 0, 0, 0, 0
    for i, f in enumerate(files, 1):
        raw = pd.read_parquet(f)
        rows_total += len(raw)
        trip_day_inconsistent += int((raw.groupby(["veh_id", "trip"])["day_num"].nunique() > 1).sum())
        clean, masked = C.clean_samples(raw, vehicles)
        for k, v in masked.items():
            masked_total[k] = masked_total.get(k, 0) + v
        g1 = F.to_1hz(clean)
        seconds_total += len(g1)
        accel_masked += int(g1["accel_masked"].sum())
        w = F.to_windows(g1)
        w["week_file"] = f.stem.replace("VED_", "").replace("_week", "")
        parts.append(w)
        progress(f"[{i}/{len(files)}] {f.name}: {len(raw):,} samples -> {len(g1):,} s -> {len(w):,} windows")
    win = F.merge_specs(pd.concat(parts, ignore_index=True), vehicles)
    VED_PROCESSED.mkdir(parents=True, exist_ok=True)
    win.to_parquet(WINDOWS_PATH, index=False)
    summary = {
        "weekly_files_processed": len(files), "raw_samples": rows_total, "seconds_1hz": seconds_total,
        "windows": int(len(win)), "window_seconds": F.WINDOW_S, "min_seconds_per_window": F.MIN_SECONDS,
        "values_masked_out_of_range": masked_total, "accel_masked_gt_limit": accel_masked,
        "trips_with_inconsistent_day_num": trip_day_inconsistent,
        "targets_available": {t: int(win[t].notna().sum()) for t in F.TARGETS},
        "zero_target_windows": {t: int((win[t] == 0).sum()) for t in F.TARGETS},
        "vehicles_with_windows": int(win["veh_id"].nunique()),
        "bounds": {k: list(v) for k, v in C.BOUNDS.items()}, "batt_kw_limit": C.BATT_KW_LIMIT,
        "afr_stoich": C.AFR_STOICH, "gasoline_g_per_l": C.GASOLINE_G_PER_L, "max_accel_ms2": C.MAX_ACCEL_MS2,
        "seconds": round(time.time() - t0, 1),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=_json), encoding="utf-8")
    return summary
