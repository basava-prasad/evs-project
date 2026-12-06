"""Cross-dataset compatibility analysis.

Datasets from different sources must NOT be merged directly. This module
compares the facts gathered during validation (CRS, extent, time coverage,
time interval, units, column dtypes, classification values) and reports the
harmonisation work needed before integration. It changes nothing.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.data.validators.checks import Issue

ALWAYS_NOTES = [
    "Never join datasets from different sources directly: align CRS, spatial resolution, time interval, "
    "units and classification schemes first, and do it in data/interim or data/processed (raw stays untouched).",
    "For metric operations around Bengaluru (distances, gradients, buffers) a projected CRS such as "
    "UTM zone 43N (EPSG:32643) is appropriate; store exchange data in EPSG:4326.",
]


def analyse(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Return {scope: [issue dicts]} where scope is a category key or 'all_datasets'."""
    results: dict[str, list[Issue]] = defaultdict(list)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("facts"):
            by_cat[rec["category"]].append(rec)

    # ---- global: CRS + extent
    crs_map: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        for crs in rec.get("facts", {}).get("crs", []):
            crs_map[crs or "NONE"].append(rec["path"])
    if len(crs_map) > 1:
        results["all_datasets"].append(Issue(
            "WARNING", "crs", f"{len(crs_map)} different CRSs in use: "
            + "; ".join(f"{c} ({len(p)} file(s))" for c, p in crs_map.items())
            + ". Reproject to a common CRS before spatial joins.", data={k: v for k, v in crs_map.items()}))
    if "NONE" in crs_map:
        results["all_datasets"].append(Issue("WARNING", "crs", f"Files without CRS: {crs_map['NONE']}."))

    for cat, recs in by_cat.items():
        # ---- temporal resolution & coverage
        ts = [(r["path"], t) for r in recs for t in r["facts"].get("timestamps", [])]
        intervals = {t["typical_interval"] for _, t in ts if t.get("typical_interval")}
        if len(intervals) > 1:
            results[cat].append(Issue("WARNING", "time_interval",
                                      f"Different temporal resolutions: {sorted(intervals)}. Resample to a common "
                                      "interval before combining.",
                                      data={p: t["typical_interval"] for p, t in ts}))
        if len(ts) > 1:
            starts = [t["min"] for _, t in ts if t.get("min")]
            ends = [t["max"] for _, t in ts if t.get("max")]
            if starts and ends and max(starts) > min(ends):
                results[cat].append(Issue("WARNING", "time_coverage",
                                          "Time ranges of some files do not overlap: "
                                          + "; ".join(f"{p}[{t['column']}]: {t['min']} -> {t['max']}" for p, t in ts)))
        tzs = {t.get("timezone") for _, t in ts}
        if len(tzs) > 1:
            results[cat].append(Issue("WARNING", "timezone", f"Mixed timezone handling: {sorted(map(str, tzs))}. "
                                                             "Indian data is usually IST (UTC+05:30); satellite/reanalysis data UTC."))
        # ---- units
        unit_map: dict[str, set[str]] = defaultdict(set)
        for r in recs:
            for quantity, units in r["facts"].get("units", {}).items():
                unit_map[quantity].update(units)
        for quantity, units in unit_map.items():
            if len(units) > 1:
                results[cat].append(Issue("WARNING", "units", f"'{quantity}' is expressed in different units across "
                                                              f"files: {sorted(units)}. Convert before merging."))
        # ---- dtype conflicts for same-named columns
        col_types: dict[str, set[str]] = defaultdict(set)
        for r in recs:
            for col, dtype in r["facts"].get("columns", {}).items():
                col_types[col.strip().lower()].add(dtype)
        conflicts = {c: sorted(t) for c, t in col_types.items() if len(t) > 1}
        if conflicts:
            results[cat].append(Issue("WARNING", "dtype_consistency",
                                      f"Same column name with different dtypes across files: {conflicts}."))
        # ---- classification schemes
        classes = {f"{r['path']} :: {col}": vals for r in recs
                   for col, vals in r["facts"].get("classifications", {}).items()}
        if len(classes) > 1:
            results[cat].append(Issue("INFO", "classification",
                                      "Several classification columns found. Build an explicit mapping table "
                                      "(e.g. data/reference/vehicle_class_mapping.csv) instead of assuming labels "
                                      "match across sources.", data=classes))
        # ---- spatial resolution
        res = {r["path"]: r["facts"]["resolution"] for r in recs if r["facts"].get("resolution")}
        if len(set(map(tuple, res.values()))) > 1:
            results[cat].append(Issue("WARNING", "spatial_resolution",
                                      f"Different raster resolutions: {res}. Resample to one grid before combining."))

    out = {scope: [i.to_dict() for i in issues] for scope, issues in results.items()}
    out.setdefault("all_datasets", [])
    out["all_datasets"] = [Issue("INFO", "general", n).to_dict() for n in ALWAYS_NOTES] + out["all_datasets"]
    return out
