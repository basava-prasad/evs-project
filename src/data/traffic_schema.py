"""Schema validation for the two traffic datasets used for ML.

* ``validate_kaggle_raw``  - the Kaggle "Bangalore traffic" CSV as downloaded (data/raw/traffic/...).
* ``validate_live_runs``   - readings collected from TomTom (one row per reading; run-file schema, ``schema_version`` 1).

Validation never changes data. Each function returns a :class:`ValidationReport`; the live validator also returns a
per-row ``row_valid`` mask + ``row_reason`` so bad readings can be quarantined (excluded and reported, never deleted).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- report type
@dataclass
class ValidationReport:
    dataset: str
    n_rows: int = 0
    issues: list[dict[str, Any]] = field(default_factory=list)

    def add(self, level: str, check: str, message: str, column: str | None = None, count: int | None = None) -> None:
        self.issues.append({"level": level, "check": check, "column": column, "count": count, "message": message})

    @property
    def errors(self) -> list[dict]:
        return [i for i in self.issues if i["level"] == "ERROR"]

    @property
    def warnings(self) -> list[dict]:
        return [i for i in self.issues if i["level"] == "WARNING"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"dataset": self.dataset, "rows": self.n_rows, "passed": self.passed, "errors": len(self.errors),
                "warnings": len(self.warnings), "issues": self.issues}


# --------------------------------------------------------------------------- Kaggle raw spec
# column -> (kind, min, max) ; kind: "int" | "float" ; ranges are plausibility bounds, not observed ranges
KAGGLE_NUMERIC = {
    "Traffic Volume": ("int", 0, 300_000),
    "Average Speed": ("float", 0, 150),
    "Travel Time Index": ("float", 1.0, 5.0),
    "Congestion Level": ("float", 0, 100),
    "Road Capacity Utilization": ("float", 0, 100),
    "Incident Reports": ("int", 0, 1000),
    "Environmental Impact": ("float", 0, 10_000),
    "Public Transport Usage": ("float", 0, 100),
    "Traffic Signal Compliance": ("float", 0, 100),
    "Parking Usage": ("float", 0, 100),
    "Pedestrian and Cyclist Count": ("int", 0, 100_000),
}
KAGGLE_CATEGORICAL = {
    "Weather Conditions": {"Clear", "Overcast", "Fog", "Rain", "Windy"},
    "Roadwork and Construction Activity": {"Yes", "No"},
}
KAGGLE_ROAD_AREA = {   # road -> area, as observed in the file (verified by the audit); a road in two areas is an error
    "100 Feet Road": "Indiranagar", "CMH Road": "Indiranagar", "Anil Kumble Circle": "M.G. Road", "Trinity Circle": "M.G. Road",
    "Ballari Road": "Hebbal", "Hebbal Flyover": "Hebbal", "Hosur Road": "Electronic City", "Silk Board Junction": "Electronic City",
    "ITPL Main Road": "Whitefield", "Marathahalli Bridge": "Whitefield", "Jayanagar 4th Block": "Jayanagar",
    "South End Circle": "Jayanagar", "Sarjapur Road": "Koramangala", "Sony World Junction": "Koramangala",
    "Tumkur Road": "Yeshwanthpur", "Yeshwanthpur Circle": "Yeshwanthpur",
}
KAGGLE_REQUIRED = ["Date", "Area Name", "Road/Intersection Name", *KAGGLE_NUMERIC, *KAGGLE_CATEGORICAL]


def validate_kaggle_raw(df: pd.DataFrame) -> ValidationReport:
    rep = ValidationReport("kaggle_bangalore_traffic", len(df))
    missing = [c for c in KAGGLE_REQUIRED if c not in df.columns]
    if missing:
        rep.add("ERROR", "required_columns", f"missing columns: {missing}")
        return rep
    extra = [c for c in df.columns if c not in KAGGLE_REQUIRED]
    if extra:
        rep.add("WARNING", "unexpected_columns", f"columns not in the schema (ignored): {extra}")
    if df.empty:
        rep.add("ERROR", "not_empty", "no rows")
        return rep

    # dates
    d = pd.to_datetime(df["Date"], errors="coerce", format="%Y-%m-%d")
    if d.isna().any():
        rep.add("ERROR", "date_format", "values that are not ISO YYYY-MM-DD dates", "Date", int(d.isna().sum()))
    # numeric columns: type, nulls, ranges, non-finite
    for c, (kind, lo, hi) in KAGGLE_NUMERIC.items():
        s = pd.to_numeric(df[c], errors="coerce")
        bad_type = int(s.isna().sum() - df[c].isna().sum())
        if bad_type:
            rep.add("ERROR", "numeric_type", "non-numeric values", c, bad_type)
        if df[c].isna().any():
            rep.add("ERROR", "nulls", "missing values", c, int(df[c].isna().sum()))
        if np.isinf(s.to_numpy(dtype=float, na_value=np.nan)).any():
            rep.add("ERROR", "finite", "infinite values", c)
        out = int(((s < lo) | (s > hi)).sum())
        if out:
            rep.add("ERROR", "range", f"{out} value(s) outside the plausible range [{lo}, {hi}]", c, out)
        if kind == "int" and (s.dropna() % 1 != 0).any():
            rep.add("ERROR", "integer", "non-integer values in an integer column", c)
    # categoricals
    for c, allowed in KAGGLE_CATEGORICAL.items():
        bad = df[c][~df[c].isin(allowed)]
        if len(bad):
            rep.add("ERROR", "allowed_values", f"unexpected values {sorted(map(str, bad.unique()))[:5]}", c, len(bad))
    # keys / consistency
    roads = set(df["Road/Intersection Name"].dropna())
    unknown = roads - set(KAGGLE_ROAD_AREA)
    if unknown:
        rep.add("ERROR", "known_roads", f"roads not in the location registry: {sorted(unknown)}", "Road/Intersection Name", len(unknown))
    if missing_roads := set(KAGGLE_ROAD_AREA) - roads:
        rep.add("WARNING", "known_roads", f"registry roads absent from the file: {sorted(missing_roads)}")
    wrong_area = df[df["Road/Intersection Name"].map(KAGGLE_ROAD_AREA).ne(df["Area Name"]) & df["Road/Intersection Name"].isin(KAGGLE_ROAD_AREA)]
    if len(wrong_area):
        rep.add("ERROR", "road_area_consistent", "a road appears under a different area than the registry", "Area Name", len(wrong_area))
    dups = int(df.duplicated(["Date", "Road/Intersection Name"]).sum())
    if dups:
        rep.add("ERROR", "unique_key", "duplicate (Date, Road) rows", None, dups)
    if int(df.duplicated().sum()):
        rep.add("WARNING", "duplicate_rows", "fully duplicated rows", None, int(df.duplicated().sum()))
    # informative (not failures)
    span = (d.max() - d.min()).days + 1 if d.notna().any() else 0
    expected = span * len(roads)
    if expected and len(df) < 0.9 * expected:
        rep.add("WARNING", "panel_completeness",
                f"only {len(df)} of {expected} possible (date, road) rows exist ({len(df) / expected:.0%}); the panel is incomplete, so lag features are sparse",
                None, expected - len(df))
    for c, v in (("Congestion Level", 100.0), ("Road Capacity Utilization", 100.0), ("Travel Time Index", 1.5)):
        share = float((pd.to_numeric(df[c], errors="coerce") == v).mean())
        if share > 0.2:
            rep.add("WARNING", "saturation", f"{share:.1%} of values sit exactly at the cap {v:g}: the column is censored", c, int(share * len(df)))
    share20 = float((pd.to_numeric(df["Average Speed"], errors="coerce") == 20.0).mean())
    if share20 > 0.02:
        rep.add("WARNING", "floor", f"{share20:.1%} of speeds equal exactly 20.0 (a floor): values below 20 km/h cannot occur in this file", "Average Speed")
    return rep


# --------------------------------------------------------------------------- live (TomTom run-file schema) spec
LIVE_REQUIRED = [
    "schema_version", "run_id", "collected_at_utc", "fetched_at_utc", "location_id", "location", "area", "kind", "osm_way_id",
    "osm_name", "highway", "lat", "lon", "status", "error", "current_speed_kmph", "free_flow_speed_kmph",
    "current_travel_time_s", "free_flow_travel_time_s", "confidence", "road_closure", "frc", "segment_points",
    "congestion_index", "speed_ratio", "delay_s", "congestion_level"]
LIVE_SCHEMA_VERSION = 1
BENGALURU_BOX = (77.3, 77.95, 12.7, 13.3)   # lon_min, lon_max, lat_min, lat_max (configs/settings.yaml study area)
LIVE_LEVELS = {"free_flow", "light", "moderate", "heavy", "severe", "closed"}


def validate_live_runs(df: pd.DataFrame, known_locations: set[str] | None = None,
                       now: pd.Timestamp | None = None) -> tuple[ValidationReport, pd.Series, pd.Series]:
    """Validate TomTom readings. Returns (report, row_valid, row_reason).

    File/schema-level problems are ERRORs on the report (and make every row invalid). Row-level problems mark only that
    row invalid with a reason; callers exclude those rows and keep counting them.
    """
    rep = ValidationReport("tomtom_live", len(df))
    valid = pd.Series(True, index=df.index)
    reason = pd.Series("", index=df.index, dtype=object)
    missing = [c for c in LIVE_REQUIRED if c not in df.columns]
    if missing:
        rep.add("ERROR", "required_columns", f"missing columns: {missing}")
        return rep, valid & False, pd.Series("schema: missing columns", index=df.index, dtype=object)
    if df.empty:
        rep.add("WARNING", "not_empty", "no readings yet")
        return rep, valid, reason

    def mark(mask: pd.Series, why: str, check: str, level: str = "ERROR", column: str | None = None) -> None:
        mask = mask.fillna(False)
        if mask.any():
            rep.add(level, check, f"{int(mask.sum())} reading(s): {why}", column, int(mask.sum()))
            valid.loc[mask] = False
            reason.loc[mask & reason.eq("")] = why

    now = now or pd.Timestamp.now(tz="UTC")
    mark(df["schema_version"].ne(LIVE_SCHEMA_VERSION), f"schema_version is not {LIVE_SCHEMA_VERSION}", "schema_version", column="schema_version")
    ts = pd.to_datetime(df["fetched_at_utc"], utc=True, errors="coerce")
    mark(ts.isna(), "unparseable fetched_at_utc", "timestamp", column="fetched_at_utc")
    mark(ts > now + pd.Timedelta(minutes=5), "timestamp is in the future (clock skew?)", "timestamp_future", column="fetched_at_utc")
    mark(~df["status"].isin(["ok"]) & df["status"].notna(), "reading failed (status != ok)", "failed_reading", level="WARNING", column="status")
    ok = df["status"].eq("ok")
    for c in ("current_speed_kmph", "free_flow_speed_kmph", "current_travel_time_s", "free_flow_travel_time_s", "speed_ratio", "congestion_index"):
        s = pd.to_numeric(df[c], errors="coerce")
        mark(ok & s.isna(), f"{c} missing or non-numeric in an ok reading", "missing_value", column=c)
    cur, free = pd.to_numeric(df["current_speed_kmph"], errors="coerce"), pd.to_numeric(df["free_flow_speed_kmph"], errors="coerce")
    mark(ok & ((cur < 0) | (cur > 200)), "current speed outside 0-200 km/h", "range", column="current_speed_kmph")
    mark(ok & ((free <= 0) | (free > 200)), "free-flow speed outside (0, 200] km/h", "range", column="free_flow_speed_kmph")
    mark(ok & (pd.to_numeric(df["current_travel_time_s"], errors="coerce") < 0), "negative travel time", "range", column="current_travel_time_s")
    conf = pd.to_numeric(df["confidence"], errors="coerce")
    mark(ok & conf.notna() & ((conf < 0) | (conf > 1)), "confidence outside 0-1", "range", column="confidence")
    mark(ok & df["congestion_level"].notna() & ~df["congestion_level"].isin(LIVE_LEVELS), "unknown congestion_level", "allowed_values", column="congestion_level")
    lon, lat = pd.to_numeric(df["lon"], errors="coerce"), pd.to_numeric(df["lat"], errors="coerce")
    mark((lon < BENGALURU_BOX[0]) | (lon > BENGALURU_BOX[1]) | (lat < BENGALURU_BOX[2]) | (lat > BENGALURU_BOX[3]), "query point outside the Bengaluru study area", "geo_box")
    if known_locations is not None:
        mark(~df["location_id"].isin(known_locations), "location_id is not in query_points.csv", "known_locations", column="location_id")
    dup = df.assign(_ts=ts).duplicated(["location_id", "_ts"], keep="first") & ok
    mark(dup, "duplicate (location_id, fetched_at_utc)", "duplicate_reading", level="WARNING")
    if ok.any():
        ratio = pd.to_numeric(df["speed_ratio"], errors="coerce")
        implied = (cur / free).round(3)
        mark(ok & ((ratio - implied).abs() > 0.01), "speed_ratio does not equal current/free-flow", "derived_consistency", column="speed_ratio")
    return rep, valid, reason
