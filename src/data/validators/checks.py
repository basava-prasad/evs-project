"""Table-level validation checks.

Each check takes a DataFrame and returns a list of ``Issue`` objects. Checks
NEVER modify the data. Where a check must recognise column roles (coordinates,
timestamps, units) it uses name patterns + value tests and labels its result
as heuristic, because dataset schemas are not known in advance.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.utils.formatting import to_python, truncate

SEVERITIES = ("ERROR", "WARNING", "INFO", "PASS")


@dataclass
class Issue:
    severity: str          # ERROR | WARNING | INFO | PASS
    check: str             # short check identifier
    message: str
    column: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =============================================================================
# Column-role heuristics (name patterns only decide *which* columns to test)
# =============================================================================
_LAT_RE = re.compile(r"(^|[^a-z])(lat|latitude)([^a-z]|$)", re.I)
_LON_RE = re.compile(r"(^|[^a-z])(lon|lng|long|longitude)([^a-z]|$)", re.I)
_TIME_NAME_RE = re.compile(r"(date|time|timestamp|datetime|period|_ts$|^ts$|from|to_date|start|end)", re.I)
_NONNEG_RE = re.compile(
    r"(speed|count|volume|flow|density|distance|length|pm2|pm10|pm_?2\.?5|no2|nox|so2|co2|"
    r"\bco\b|o3|ozone|aqi|fuel|consumption|emission|capacity|weight|mass|lanes?|rain|precip|"
    r"humidity|battery|energy|engine|displacement)", re.I)
_CLASS_RE = re.compile(r"(vehicle|class|category|type|fuel|segment|body|transmission)", re.I)

# (quantity, unit label, pattern) - patterns require non-letter boundaries.
UNIT_PATTERNS: list[tuple[str, str, re.Pattern]] = [
    (q, u, re.compile(rf"(?<![a-z]){p}(?![a-z])", re.I)) for q, u, p in [
        ("speed", "km/h", r"(km/h|kmph|kph|km_h|kmh)"),
        ("speed", "mph", r"mph"),
        ("speed", "m/s", r"(m/s|mps|m_s)"),
        ("fuel_economy", "L/100km", r"(l/100\s?km|l_100km|l100km|lp100km)"),
        ("fuel_economy", "km/L", r"(km/l|kmpl|km_l)"),
        ("fuel_economy", "mpg", r"mpg"),
        ("concentration", "ug/m3", r"(µg/m3|µg/m³|ug/m3|ug/m³|ug_m3|ugm3)"),
        ("concentration", "mg/m3", r"(mg/m3|mg/m³|mg_m3)"),
        ("concentration", "ppb", r"ppb"),
        ("concentration", "ppm", r"ppm"),
        ("emission_rate", "g/km", r"(g/km|g_km|gkm)"),
        ("emission_rate", "g/mi", r"(g/mi|g_mi|g/mile)"),
        ("energy_rate", "Wh/km", r"(wh/km|wh_km)"),
        ("energy_rate", "kWh/100km", r"(kwh/100\s?km|kwh_100km)"),
        ("energy", "kWh", r"kwh"),
        ("temperature", "degC", r"(°c|degc|deg_c|celsius)"),
        ("temperature", "degF", r"(°f|degf|deg_f|fahrenheit)"),
        ("distance", "km", r"km"),
        ("distance", "mi", r"(mi|miles)"),
        ("distance", "m", r"(metres|meters)"),
        ("mass", "kg", r"kg"),
        ("mass", "lb", r"(lb|lbs)"),
        ("power", "kW", r"kw"),
        ("power", "hp", r"(hp|bhp)"),
        ("volume", "cc", r"cc"),
        ("precipitation", "mm", r"mm"),
    ]
]


def detect_units(column: str) -> list[tuple[str, str]]:
    """(quantity, unit) pairs found in a column name, e.g. 'speed_kmph' -> [('speed','km/h')]."""
    found = []
    for quantity, unit, pattern in UNIT_PATTERNS:
        if pattern.search(column) and not any(q == quantity for q, _ in found):
            found.append((quantity, unit))
    return found


def find_coordinate_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    cols = [str(c) for c in df.columns]
    return [c for c in cols if _LAT_RE.search(c)], [c for c in cols if _LON_RE.search(c)]


# =============================================================================
# Checks
# =============================================================================
def check_missing(df: pd.DataFrame, warn_pct: float, error_pct: float) -> list[Issue]:
    issues: list[Issue] = []
    n = len(df)
    if n == 0:
        return [Issue("ERROR", "missing_values", "Table has no rows.")]
    worst = []
    for col in df.columns:
        miss = int(df[col].isna().sum())
        pct = 100 * miss / n
        if miss == n:
            issues.append(Issue("WARNING", "missing_values", "Column is entirely empty.", str(col)))
        elif pct >= error_pct:
            issues.append(Issue("ERROR", "missing_values", f"{pct:.1f}% missing ({miss:,} of {n:,}).", str(col),
                                {"missing": miss, "missing_pct": round(pct, 2)}))
        elif pct >= warn_pct:
            issues.append(Issue("WARNING", "missing_values", f"{pct:.1f}% missing ({miss:,} of {n:,}).", str(col),
                                {"missing": miss, "missing_pct": round(pct, 2)}))
        if miss:
            worst.append((str(col), miss))
    if not worst:
        issues.append(Issue("PASS", "missing_values", "No missing values."))
    else:
        total = int(df.isna().sum().sum())
        issues.append(Issue("INFO", "missing_values",
                            f"{total:,} missing cells across {len(worst)} column(s).", data={"total_missing": total}))
    return issues


def check_duplicates(df: pd.DataFrame, warn_pct: float) -> list[Issue]:
    if df.empty:
        return []
    try:
        dups = int(df.duplicated().sum())
    except TypeError:
        dups = int(df.astype(str).duplicated().sum())
    if dups == 0:
        return [Issue("PASS", "duplicates", "No fully duplicated rows.")]
    pct = 100 * dups / len(df)
    sev = "WARNING" if pct >= warn_pct else "INFO"
    return [Issue(sev, "duplicates", f"{dups:,} fully duplicated rows ({pct:.2f}%). Check whether repeated "
                                     "records are genuine (e.g. repeated sensor readings) before removing.",
                  data={"duplicate_rows": dups, "duplicate_pct": round(pct, 3)})]


def check_numeric_values(df: pd.DataFrame, numeric_text_ratio: float, sentinels: list[float]) -> list[Issue]:
    """Infinite values, numbers stored as text, placeholder codes, suspicious negatives."""
    issues: list[Issue] = []
    for col in df.columns:
        s = df[col]
        name = str(col)
        if pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_numeric_dtype(s):
            values = s.dropna()
            if values.empty:
                continue
            n_inf = int(np.isinf(values.to_numpy(dtype="float64")).sum())
            if n_inf:
                issues.append(Issue("ERROR", "invalid_numeric", f"{n_inf:,} infinite values.", name))
            n_sent = int(values.isin(sentinels).sum())
            if n_sent:
                found = sorted({to_python(v) for v in values[values.isin(sentinels)].unique()})
                issues.append(Issue("WARNING", "invalid_numeric",
                                    f"{n_sent:,} values equal common missing-data codes {found}. Check the "
                                    "dataset documentation before treating them as real measurements.", name))
            if _NONNEG_RE.search(name):
                n_neg = int((values < 0).sum())
                if n_neg:
                    issues.append(Issue("WARNING", "invalid_numeric",
                                        f"{n_neg:,} negative values in a column whose name suggests a "
                                        "non-negative quantity (heuristic - verify).", name))
        elif s.dtype == object:
            values = s.dropna()
            if values.empty:
                continue
            converted = pd.to_numeric(values.astype(str).str.replace(",", "", regex=False).str.strip(),
                                      errors="coerce")
            ratio = converted.notna().mean()
            if numeric_text_ratio <= ratio < 1:
                bad = values[converted.isna()].astype(str).value_counts().head(8)
                issues.append(Issue("WARNING", "dtype_consistency",
                                    f"{ratio:.1%} of values are numeric but stored as text; non-numeric entries: "
                                    f"{', '.join(repr(truncate(v, 20)) for v in bad.index)}.", name,
                                    {"non_numeric_examples": {str(k): int(v) for k, v in bad.items()}}))
            elif ratio == 1:
                issues.append(Issue("INFO", "dtype_consistency",
                                    "All values are numeric but stored as text (thousand separators or quotes?).", name))
    if not any(i.severity in ("ERROR", "WARNING") for i in issues):
        issues.append(Issue("PASS", "invalid_numeric", "No infinite values, placeholder codes or suspicious negatives found."))
    return issues


def check_mixed_types(df: pd.DataFrame, probe: int = 10_000) -> list[Issue]:
    """Object columns that mix Python types (e.g. numbers and strings)."""
    issues = []
    for col in df.columns:
        s = df[col]
        if s.dtype != object:
            continue
        types = {type(v).__name__ for v in s.dropna().head(probe)}
        if len(types) > 1:
            issues.append(Issue("WARNING", "dtype_consistency", f"Mixed value types in one column: {sorted(types)}.",
                                str(col)))
    return issues


def check_coordinates(df: pd.DataFrame, study_bbox: tuple[float, float, float, float]) -> list[Issue]:
    """Range validity of latitude/longitude columns (identified by name, then value-tested)."""
    lat_cols, lon_cols = find_coordinate_columns(df)
    if not lat_cols and not lon_cols:
        return [Issue("INFO", "coordinates", "No latitude/longitude columns recognised by name (heuristic).")]
    issues: list[Issue] = []
    for cols, low, high, label in ((lat_cols, -90, 90, "latitude"), (lon_cols, -180, 180, "longitude")):
        for col in cols:
            values = pd.to_numeric(df[col], errors="coerce")
            non_numeric = int(values.isna().sum() - df[col].isna().sum())
            if non_numeric:
                issues.append(Issue("WARNING", "coordinates", f"{non_numeric:,} non-numeric {label} values.", col))
            out = int(((values < low) | (values > high)).sum())
            if out:
                issues.append(Issue("ERROR", "coordinates", f"{out:,} values outside the valid {label} range "
                                                            f"[{low}, {high}] - columns may be swapped or projected.", col))
            zeros = int((values == 0).sum())
            if zeros:
                issues.append(Issue("WARNING", "coordinates", f"{zeros:,} values exactly 0 (often a missing-location placeholder).", col))
    if len(lat_cols) == 1 and len(lon_cols) == 1:
        lat = pd.to_numeric(df[lat_cols[0]], errors="coerce")
        lon = pd.to_numeric(df[lon_cols[0]], errors="coerce")
        valid = lat.notna() & lon.notna()
        if valid.any():
            min_lon, min_lat, max_lon, max_lat = study_bbox
            inside = valid & lat.between(min_lat, max_lat) & lon.between(min_lon, max_lon)
            swapped = valid & lon.between(min_lat, max_lat) & lat.between(min_lon, max_lon)
            share = inside.sum() / valid.sum()
            issues.append(Issue("INFO", "coordinates",
                                f"{share:.1%} of coordinate pairs fall inside the study-area bbox "
                                f"({lat_cols[0]}, {lon_cols[0]}). Extent: lat [{lat.min():.4f}, {lat.max():.4f}], "
                                f"lon [{lon.min():.4f}, {lon.max():.4f}].",
                                data={"inside_study_area_pct": round(100 * float(share), 2),
                                      "lat_range": [to_python(lat.min()), to_python(lat.max())],
                                      "lon_range": [to_python(lon.min()), to_python(lon.max())]}))
            if swapped.sum() > inside.sum():
                issues.append(Issue("WARNING", "coordinates",
                                    "More points fall in the study area when lat/lon are SWAPPED - check column order."))
    elif lat_cols or lon_cols:
        issues.append(Issue("INFO", "coordinates",
                            f"Coordinate-like columns: lat={lat_cols}, lon={lon_cols}. Pairing is ambiguous; verify manually."))
    if not any(i.severity in ("ERROR", "WARNING") for i in issues):
        issues.insert(0, Issue("PASS", "coordinates", "Coordinate values are within valid ranges."))
    return issues


def _parse_dates(values: pd.Series, dayfirst: bool) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(values, errors="coerce", dayfirst=dayfirst)


def check_timestamps(df: pd.DataFrame, min_ratio: float, probe_n: int) -> tuple[list[Issue], list[dict[str, Any]]]:
    """Find timestamp columns, test parsing (incl. day/month ambiguity), report range and interval.

    Returns (issues, timestamp_summaries) - summaries feed the cross-dataset compatibility report.
    """
    issues: list[Issue] = []
    summaries: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        name = str(col)
        if pd.api.types.is_datetime64_any_dtype(s):
            parsed, ratio, ambiguous = s, 1.0, False
        elif s.dtype == object:
            values = s.dropna().astype(str)
            if values.empty:
                continue
            probe = values.head(probe_n)
            # Skip obviously non-temporal text quickly: require digits in most values.
            if probe.str.contains(r"\d").mean() < 0.9:
                continue
            # Plain numbers stored as text ("12", "3.5") would be mis-read as dates.
            if pd.to_numeric(probe, errors="coerce").notna().mean() > 0.9 and not _TIME_NAME_RE.search(name):
                continue
            p_mdy, p_dmy = _parse_dates(probe, False), _parse_dates(probe, True)
            best_probe = max(p_mdy.notna().mean(), p_dmy.notna().mean())
            if best_probe < min_ratio and not _TIME_NAME_RE.search(name):
                continue
            if best_probe < 0.5:
                if _TIME_NAME_RE.search(name):
                    issues.append(Issue("WARNING", "timestamps",
                                        f"Name suggests a date/time but only {best_probe:.0%} of sampled values parse.", name))
                continue
            dayfirst = p_dmy.notna().mean() > p_mdy.notna().mean()
            both = p_mdy.notna() & p_dmy.notna()
            ambiguous = bool(both.any() and (p_mdy[both] != p_dmy[both]).any())
            parsed = _parse_dates(values, dayfirst)
            ratio = float(parsed.notna().mean())
            if ambiguous:
                issues.append(Issue("WARNING", "timestamps",
                                    "Day/month order is ambiguous (e.g. 03/04/2023). Indian sources usually use "
                                    f"DD/MM/YYYY; parser chose {'day-first' if dayfirst else 'month-first'}. "
                                    "Confirm with the dataset documentation.", name))
            if ratio < min_ratio:
                issues.append(Issue("WARNING", "timestamps",
                                    f"Only {ratio:.1%} of values parse as timestamps (mixed formats?).", name))
        else:
            continue
        valid = parsed.dropna()
        if valid.empty:
            continue
        tz = str(valid.dt.tz) if getattr(valid.dt, "tz", None) is not None else None
        uniq = pd.Series(np.sort(valid.unique()))
        diffs = uniq.diff().dropna()
        interval = str(diffs.mode().iloc[0]) if not diffs.empty else None
        summary = {"column": name, "parse_ratio": round(ratio, 4), "min": to_python(valid.min()),
                   "max": to_python(valid.max()), "timezone": tz, "typical_interval": interval,
                   "unique_timestamps": int(len(uniq))}
        summaries.append(summary)
        issues.append(Issue("INFO", "timestamps",
                            f"Parsed {ratio:.1%}: {summary['min']} -> {summary['max']}; typical interval "
                            f"{interval}; timezone {tz or 'not specified'}.", name, summary))
    if not summaries and not issues:
        issues.append(Issue("INFO", "timestamps", "No timestamp columns detected."))
    return issues, summaries


def check_units(df: pd.DataFrame) -> tuple[list[Issue], dict[str, list[str]]]:
    """Units declared in column names / unit columns. Returns (issues, {quantity: [units]})."""
    issues: list[Issue] = []
    by_quantity: dict[str, set[str]] = {}
    for col in df.columns:
        for quantity, unit in detect_units(str(col)):
            by_quantity.setdefault(quantity, set()).add(unit)
        if re.fullmatch(r"(unit|units|uom|unit_of_measure(ment)?)", str(col).strip(), re.I):
            vals = df[col].dropna().astype(str).value_counts().head(20)
            issues.append(Issue("INFO", "units", f"Unit column values: {dict(vals)}.", str(col)))
            if len(vals) > 1:
                issues.append(Issue("WARNING", "units", "Unit column holds several different units - values "
                                                        "must be converted before being compared.", str(col)))
    for quantity, units in by_quantity.items():
        if len(units) > 1:
            issues.append(Issue("WARNING", "units", f"Quantity '{quantity}' appears in several units within one "
                                                    f"table: {sorted(units)}.", data={quantity: sorted(units)}))
    if by_quantity:
        issues.append(Issue("INFO", "units", "Units inferred from column names (heuristic): "
                                             + "; ".join(f"{q}: {', '.join(sorted(u))}" for q, u in by_quantity.items())))
    else:
        issues.append(Issue("INFO", "units", "No units identifiable from column names - record units in the dataset catalog."))
    return issues, {q: sorted(u) for q, u in by_quantity.items()}


def classification_columns(df: pd.DataFrame, limit: int) -> dict[str, list[str]]:
    """Unique values of low-cardinality classification-like columns (for harmonisation)."""
    out = {}
    for col in df.columns:
        if not _CLASS_RE.search(str(col)) or df[col].dtype.kind in "fc":
            continue
        try:
            uniq = df[col].dropna().astype(str).unique()
        except TypeError:
            continue
        if 0 < len(uniq) <= limit:
            out[str(col)] = sorted(uniq.tolist())
    return out


def run_table_checks(df: pd.DataFrame, settings: dict[str, Any],
                     study_bbox: tuple[float, float, float, float]) -> tuple[list[Issue], dict[str, Any]]:
    """Run every table check. Returns (issues, facts-for-compatibility-analysis)."""
    v = settings["validation"]
    issues: list[Issue] = []
    issues += check_missing(df, v["missing_warn_pct"], v["missing_error_pct"])
    issues += check_duplicates(df, v["duplicate_warn_pct"])
    issues += check_numeric_values(df, v["numeric_text_ratio"], v["sentinel_values"])
    issues += check_mixed_types(df)
    issues += check_coordinates(df, study_bbox)
    ts_issues, ts_summaries = check_timestamps(df, v["timestamp_parse_min_ratio"], v["timestamp_probe_values"])
    issues += ts_issues
    unit_issues, units = check_units(df)
    issues += unit_issues
    facts = {
        "columns": {str(c): str(df[c].dtype) for c in df.columns},
        "timestamps": ts_summaries,
        "units": units,
        "classifications": classification_columns(df, v["categorical_unique_limit"]),
    }
    return issues, facts
