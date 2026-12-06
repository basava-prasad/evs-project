"""VED (Vehicle Energy Dataset) ingestion: 54 weekly CSVs + 2 static vehicle workbooks -> typed Parquet + audit.

Raw files are only ever *read*. Outputs go to data/interim/fuel_consumption/ved/ (derived, regenerable).
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import INTERIM_DIR, RAW_DIR

VED_RAW = RAW_DIR / "fuel_consumption" / "VED"
VED_INTERIM = INTERIM_DIR / "fuel_consumption" / "ved"
DAY1 = date(2017, 11, 1)          # VED DayNum 1.0 == 2017-11-01 00:00 (verified against file names in the audit)

COLUMNS = {
    "DayNum": "day_num", "VehId": "veh_id", "Trip": "trip", "Timestamp(ms)": "ts_ms",
    "Latitude[deg]": "lat", "Longitude[deg]": "lon", "Vehicle Speed[km/h]": "speed_kmh",
    "MAF[g/sec]": "maf_gs", "Engine RPM[RPM]": "rpm", "Absolute Load[%]": "abs_load_pct",
    "OAT[DegC]": "oat_c", "Fuel Rate[L/hr]": "fuel_rate_lph",
    "Air Conditioning Power[kW]": "ac_kw", "Air Conditioning Power[Watts]": "ac_w",
    "Heater Power[Watts]": "heater_w", "HV Battery Current[A]": "hv_current_a",
    "HV Battery SOC[%]": "hv_soc_pct", "HV Battery Voltage[V]": "hv_voltage_v",
    "Short Term Fuel Trim Bank 1[%]": "stft1", "Short Term Fuel Trim Bank 2[%]": "stft2",
    "Long Term Fuel Trim Bank 1[%]": "ltft1", "Long Term Fuel Trim Bank 2[%]": "ltft2",
}
SENSOR_COLS = [c for c in COLUMNS.values() if c not in ("day_num", "veh_id", "trip", "ts_ms")]
_DTYPES = {k: ("float64" if v == "day_num" else "int64" if v in ("veh_id", "trip", "ts_ms") else "float32")
           for k, v in COLUMNS.items()}
STATIC_FILES = {"ICE&HEV": "VED_Static_Data_ICE&HEV.xlsx", "PHEV&EV": "VED_Static_Data_PHEV&EV.xlsx"}


def list_weekly_files(raw_dir: Path = VED_RAW) -> list[Path]:
    return sorted(raw_dir.glob("VED_??????_week.csv"))


def week_start(path: Path) -> date:
    m = re.search(r"VED_(\d{2})(\d{2})(\d{2})_week", path.name)
    return date(2000 + int(m[1]), int(m[2]), int(m[3]))


def daynum_to_datetime(day_num) -> pd.Series:
    return pd.Timestamp(DAY1) + pd.to_timedelta(np.asarray(day_num, dtype="float64") - 1.0, unit="D")


# ----------------------------------------------------------------------------- static vehicle tables
def load_static_vehicles(raw_dir: Path = VED_RAW) -> pd.DataFrame:
    """Merge both static workbooks into one table keyed by veh_id (one row per vehicle, no overlap allowed)."""
    ice = pd.read_excel(raw_dir / STATIC_FILES["ICE&HEV"]).rename(columns={"Vehicle Type": "powertrain"})
    ev = pd.read_excel(raw_dir / STATIC_FILES["PHEV&EV"]).rename(columns={"EngineType": "powertrain"})
    v = pd.concat([ice.assign(source_file=STATIC_FILES["ICE&HEV"]), ev.assign(source_file=STATIC_FILES["PHEV&EV"])], ignore_index=True)
    v = v.rename(columns={"VehId": "veh_id", "Vehicle Class": "vehicle_class", "Engine Configuration & Displacement": "engine_config",
                          "Transmission": "transmission", "Drive Wheels": "drive_wheels", "Generalized_Weight": "weight_lb_raw"})
    v["veh_id"] = v["veh_id"].astype("int64")
    for c in ("vehicle_class", "engine_config", "transmission", "drive_wheels"):
        v[c] = v[c].astype("string").str.strip()
        v.loc[v[c].str.upper().eq("NO DATA") | v[c].isna(), c] = pd.NA
    v["weight_lb"] = pd.to_numeric(v["weight_lb_raw"], errors="coerce")      # 'NO DATA' -> NaN (kept missing, not guessed)
    v["transmission_group"] = v["transmission"].map(_transmission_group).astype("string")
    v["n_cylinders"] = v["engine_config"].str.extract(r"^(\d+)-", expand=False).astype("float")
    v["displacement_l"] = v["engine_config"].str.extract(r"(\d+\.\d+)L", expand=False).astype("float")
    v["turbo"] = v["engine_config"].str.contains(r"T/C|TURBO", case=False, na=False)
    return v.drop(columns=["weight_lb_raw"])


def _transmission_group(t) -> object:
    if t is None or pd.isna(t):
        return pd.NA
    u = str(t).upper()
    if "CVT" in u:
        return "CVT"
    if "MANUAL" in u:
        return "MANUAL"
    if "AUTOMATIC" in u:
        return "AUTOMATIC"
    return "OTHER"


# ----------------------------------------------------------------------------- weekly files
def read_week(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=_DTYPES)
    return df.rename(columns=COLUMNS)


def audit_week(df: pd.DataFrame, path: Path, vehicles: pd.DataFrame) -> dict:
    """Facts about one weekly file. Nothing is modified."""
    start = week_start(path)
    dt = daynum_to_datetime(df["day_num"].to_numpy())
    ids = set(df["veh_id"].unique())
    known = set(vehicles["veh_id"])
    out = {
        "file": path.name, "rows": int(len(df)), "size_mb": round(path.stat().st_size / 1e6, 1),
        "vehicles": len(ids), "unmapped_vehicles": sorted(int(i) for i in ids - known),
        "trips": int(df.groupby(["veh_id", "trip"]).ngroups),
        "date_min": str(dt.min().date()), "date_max": str(dt.max().date()),
        "filename_week_start": str(start),
        "dates_within_filename_week": bool((dt.min().date() >= start) and (dt.max().date() <= start + timedelta(days=7))),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "dup_veh_trip_ts": int(df.duplicated(["veh_id", "trip", "ts_ms"]).sum()),
        "columns": {},
    }
    for c in SENSOR_COLS:
        s = df[c]
        nn = int(s.notna().sum())
        out["columns"][c] = {"non_null": nn, "zeros": int((s == 0).sum()), "negative": int((s < 0).sum()),
                             "min": float(s.min()) if nn else None, "max": float(s.max()) if nn else None}
    return out


def ingest(raw_dir: Path = VED_RAW, out_dir: Path = VED_INTERIM, limit: int | None = None, force: bool = False,
           progress=print) -> dict:
    """CSV -> one typed Parquet per week (plus audit dict). Idempotent; raw files untouched."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vehicles = load_static_vehicles(raw_dir)
    files = list_weekly_files(raw_dir)
    if limit:
        files = files[:limit]
    audits = []
    for i, p in enumerate(files, 1):
        target = out_dir / (p.stem + ".parquet")
        df = read_week(p)
        audits.append(audit_week(df, p, vehicles))
        if force or not target.exists():
            df.to_parquet(target, index=False)
        progress(f"[{i}/{len(files)}] {p.name}: {len(df):,} rows")
    return {"files": audits, "vehicles": vehicles}
