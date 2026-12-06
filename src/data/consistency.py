"""Multi-file consistency analysis.

Used for (a) folder collections (many same-type files in one folder) and
(b) catalog datasets made of several files. Works on compact per-file
"members" extracted from inspection records and reports:

* file counts (total / inspected / failed / not parsed / skipped)
* schema comparison (columns present / missing / extra, naming variants, order)
* data-type conflicts for same-named columns
* inconsistent date formats and day/month order
* missing expected columns (from the catalog's ``expected_columns``)
* byte-identical duplicate files (SHA-256)
* property differences for rasters / NetCDF (CRS, resolution, dtypes, ...)

Nothing is assumed about which columns *should* exist unless the catalog says so.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.data.checksums import sha256_file
from src.utils.formatting import human_size

MAX_LISTED = 500  # cap on per-file lists stored in the JSON report


def _norm(name: str) -> str:
    """Normalise a column name for variant detection: case, spaces, underscores, dots."""
    return re.sub(r"[\s_\-\.]+", "", str(name).strip().lower())


def _issue(severity: str, check: str, message: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"severity": severity, "check": check, "message": message, "data": data or {}}


# =============================================================================
# Member extraction
# =============================================================================
def extract_member(record: dict[str, Any]) -> dict[str, Any]:
    """Compact schema summary of one inspected file (kept even for 10,000-file collections)."""
    d = record.get("details") or {}
    tables: dict[str, Any] = {}

    def add_table(label: str, profile: dict[str, Any]) -> None:
        tables[label] = {
            "columns": {c["name"]: c["dtype"] for c in profile["columns"]},
            "n_rows": profile.get("n_rows"),
            "date_formats": {c["name"]: c["date_format"] for c in profile["columns"] if c.get("date_format")},
        }

    for t in d.get("tables", []):
        add_table("(table)" if t.get("name") is None else f"sheet:{t['name']}", t["profile"])
    properties: dict[str, Any] = {}
    for layer in d.get("layers", []):
        add_table("(layer)" if not layer.get("name") else f"layer:{layer['name']}", layer["profile"])
        properties.setdefault("crs", layer.get("crs"))
    kind = record.get("kind")
    if kind == "raster" and d:
        properties.update({k: d.get(k) for k in ("crs", "resolution", "dtypes", "nodata", "band_count")})
        properties["resolution"] = list(properties["resolution"]) if properties.get("resolution") else None
    if kind == "netcdf" and d.get("root"):
        root = d["root"]
        tables["(variables)"] = {"columns": {k: v["dtype"] for k, v in root.get("data_variables", {}).items()},
                                 "n_rows": None, "date_formats": {}}
        properties["dimensions"] = sorted(root.get("dimensions", {}))
        properties["units"] = {k: v.get("units") for k, v in root.get("data_variables", {}).items()}
    error = next((m["text"] for m in record.get("messages", []) if m["level"] == "ERROR"), None)
    return {"path": record["path"], "status": record["status"], "kind": kind, "extension": record.get("extension"),
            "size_bytes": record.get("size_bytes", 0), "tables": tables, "properties": properties, "error": error}


# =============================================================================
# Analysis
# =============================================================================
def _schema_analysis(label: str, entries: list[tuple[str, dict[str, Any]]],
                     issues: list[dict[str, Any]]) -> dict[str, Any]:
    signatures = Counter(frozenset(t["columns"]) for _, t in entries)
    reference_set = signatures.most_common(1)[0][0]
    reference_order = next(list(t["columns"]) for _, t in entries if frozenset(t["columns"]) == reference_set)
    deviations, order_differs = [], 0
    for path, t in entries:
        cols = set(t["columns"])
        missing, extra = sorted(reference_set - cols), sorted(cols - reference_set)
        if missing or extra:
            deviations.append({"path": path, "missing_columns": missing, "extra_columns": extra})
        elif list(t["columns"]) != reference_order:
            order_differs += 1
    # Same column under different spellings ("PM2.5" vs "pm2_5 ")
    variants: dict[str, set[str]] = defaultdict(set)
    for _, t in entries:
        for col in t["columns"]:
            variants[_norm(col)].add(col)
    naming_variants = {k: sorted(v) for k, v in variants.items() if len(v) > 1}
    # dtype conflicts
    dtypes: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for path, t in entries:
        for col, dtype in t["columns"].items():
            dtypes[col][dtype].append(path)
    conflicts = {}
    for col, by_type in dtypes.items():
        if len(by_type) > 1:
            conflicts[col] = {dt: (paths[:20] + ([f"... {len(paths) - 20} more"] if len(paths) > 20 else []))
                              for dt, paths in by_type.items()}
            types = set(by_type)
            numeric_only = types <= {"int64", "float64", "Int64", "Float64"}
            issues.append(_issue("INFO" if numeric_only else "WARNING", "dtype_consistency",
                                 f"[{label}] column '{col}' has different data types across files: "
                                 + ", ".join(f"{t} ({len(p)} file(s))" for t, p in by_type.items())
                                 + (" - int/float mix usually means some files contain missing values."
                                    if numeric_only else " - convert explicitly during processing."),
                                 {"column": col, "types": {t: len(p) for t, p in by_type.items()}}))
    if deviations:
        issues.append(_issue("WARNING", "schema",
                             f"[{label}] {len(deviations)} of {len(entries)} file(s) deviate from the most common "
                             f"column set ({len(reference_set)} columns, shared by {signatures[reference_set]} file(s)).",
                             {"examples": deviations[:5]}))
    if naming_variants:
        issues.append(_issue("WARNING", "schema", f"[{label}] same column spelled differently across files: "
                                                  f"{list(naming_variants.values())[:10]}.", {"variants": naming_variants}))
    if order_differs:
        issues.append(_issue("INFO", "schema", f"[{label}] {order_differs} file(s) have the same columns in a different order."))
    return {"files": len(entries), "distinct_column_sets": len(signatures), "reference_columns": reference_order,
            "consistent": not deviations and not naming_variants, "deviating_file_count": len(deviations),
            "deviating_files": deviations[:MAX_LISTED], "naming_variants": naming_variants,
            "column_order_differs": order_differs, "dtype_conflicts": conflicts}


def _date_format_analysis(label: str, entries: list[tuple[str, dict[str, Any]]],
                          issues: list[dict[str, Any]]) -> dict[str, Any]:
    per_column: dict[str, dict[str, Any]] = {}
    columns = sorted({c for _, t in entries for c in t.get("date_formats", {})})
    for col in columns:
        dominant: dict[str, list[str]] = defaultdict(list)
        orders: dict[str, list[str]] = defaultdict(list)
        mixed_within = []
        for path, t in entries:
            fmt = t.get("date_formats", {}).get(col)
            if not fmt:
                continue
            sigs = fmt["signatures"]
            dominant[max(sigs, key=sigs.get)].append(path)
            orders[fmt["order"]].append(path)
            if len(sigs) > 1:
                mixed_within.append(path)
        per_column[col] = {"formats": {k: len(v) for k, v in dominant.items()},
                           "day_month_order": {k: len(v) for k, v in orders.items()},
                           "files_with_mixed_formats": mixed_within[:MAX_LISTED]}
        if len(dominant) > 1:
            issues.append(_issue("WARNING", "date_format",
                                 f"[{label}] column '{col}' uses different date formats across files: "
                                 + ", ".join(f"'{s}' ({len(p)} file(s), e.g. {p[0]})" for s, p in dominant.items())
                                 + ". ('9' = 1-2 digits, 'Y' = 3+ digits, 'a' = letters.)",
                                 {"column": col, "formats": {k: v[:10] for k, v in dominant.items()}}))
        if ("day-first" in orders and "month-first" in orders) or "conflicting" in orders:
            issues.append(_issue("WARNING", "date_format",
                                 f"[{label}] column '{col}': day/month order differs between or within files "
                                 f"({ {k: len(v) for k, v in orders.items()} }). Parse each source with its own format.",
                                 {"column": col}))
        if mixed_within:
            issues.append(_issue("INFO", "date_format", f"[{label}] column '{col}': {len(mixed_within)} file(s) "
                                                        "contain more than one date-format shape (may only be "
                                                        "unpadded days/months - verify)."))
    return per_column


def _expected_columns_analysis(members: list[dict[str, Any]], expected: list[str],
                               issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for m in members:
        cols = {c for t in m["tables"].values() for c in t["columns"]}
        if not cols:
            continue
        norm_map = defaultdict(list)
        for c in cols:
            norm_map[_norm(c)].append(c)
        missing = [e for e in expected if e not in cols and _norm(e) not in norm_map]
        spelled = {e: norm_map[_norm(e)] for e in expected if e not in cols and _norm(e) in norm_map}
        if missing or spelled:
            results.append({"path": m["path"], "missing": missing, "different_spelling": spelled})
    if results:
        n_missing = sum(1 for r in results if r["missing"])
        if n_missing:
            issues.append(_issue("WARNING", "expected_columns",
                                 f"{n_missing} of {len(members)} file(s) lack expected column(s) declared in the "
                                 f"catalog, e.g. {results[0]['path']}: {results[0]['missing']}.",
                                 {"examples": results[:5]}))
        if any(r["different_spelling"] for r in results):
            issues.append(_issue("INFO", "expected_columns", "Some expected columns exist only under a different "
                                                             "spelling/case (see 'different_spelling')."))
    return results[:MAX_LISTED]


def _duplicate_files(members: list[dict[str, Any]], raw_dir: Path, issues: list[dict[str, Any]]) -> list[list[str]]:
    """Byte-identical files. Only files that share a size are hashed (fast)."""
    by_size: dict[int, list[str]] = defaultdict(list)
    for m in members:
        if m.get("size_bytes"):
            by_size[m["size_bytes"]].append(m["path"])
    by_hash: dict[str, list[str]] = defaultdict(list)
    for paths in by_size.values():
        if len(paths) < 2:
            continue
        for p in paths:
            try:
                by_hash[sha256_file(raw_dir / p)].append(p)
            except OSError:
                continue
    groups = sorted(sorted(g) for g in by_hash.values() if len(g) > 1)
    if groups:
        issues.append(_issue("WARNING", "duplicate_files",
                             f"{len(groups)} group(s) of byte-identical files (same SHA-256), e.g. {groups[0][:3]}. "
                             "Keep one copy to avoid double-counting.", {"groups": groups[:50]}))
    return groups


def _property_analysis(members: list[dict[str, Any]], issues: list[dict[str, Any]]) -> dict[str, Any]:
    values: dict[str, Counter] = defaultdict(Counter)
    for m in members:
        for key, val in m.get("properties", {}).items():
            values[key][repr(val)] += 1
    differing = {k: dict(v) for k, v in values.items() if len(v) > 1}
    for key, counts in differing.items():
        issues.append(_issue("WARNING", "properties", f"Property '{key}' differs across files: "
                                                      f"{dict(list(counts.items())[:5])}."))
    return differing


def analyse_group(members: list[dict[str, Any]], name: str, raw_dir: Path,
                  expected_columns: list[str] | None = None,
                  skipped: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Full consistency analysis of a group of files."""
    skipped = skipped or []
    issues: list[dict[str, Any]] = []
    status_counts = Counter(m["status"] for m in members)
    counts = {
        "total_files": len(members) + len(skipped),
        "inspected_ok": status_counts.get("OK", 0) + status_counts.get("WARNING", 0),
        "failed": status_counts.get("ERROR", 0),
        "not_parsed": status_counts.get("NOT_PARSED", 0),
        "skipped": len(skipped),
    }
    failed = [{"path": m["path"], "error": m["error"]} for m in members if m["status"] == "ERROR"]
    if failed:
        issues.append(_issue("WARNING", "readability", f"{len(failed)} of {len(members)} inspected file(s) could not "
                                                       f"be read, e.g. {failed[0]['path']}: {failed[0]['error']}"))
    if skipped:
        issues.append(_issue("INFO", "sampling", f"{len(skipped)} file(s) were not inspected "
                                                 f"(reason: {skipped[0]['reason']}). All are listed in the JSON report."))
    readable = [m for m in members if m["status"] != "ERROR"]
    labels = sorted({label for m in readable for label in m["tables"]})
    schema, date_formats = {}, {}
    for label in labels:
        entries = [(m["path"], m["tables"][label]) for m in readable if label in m["tables"]]
        if len(entries) < len([m for m in readable if m["tables"]]) and label.startswith("sheet:"):
            issues.append(_issue("WARNING", "schema", f"Sheet '{label[6:]}' exists in only {len(entries)} of "
                                                      f"{len(readable)} readable file(s)."))
        schema[label] = _schema_analysis(label, entries, issues) if len(entries) > 1 else {
            "files": 1, "reference_columns": list(entries[0][1]["columns"]), "consistent": True}
        date_formats[label] = _date_format_analysis(label, entries, issues)
    expected = _expected_columns_analysis(readable, expected_columns, issues) if expected_columns else []
    duplicates = _duplicate_files(members, raw_dir, issues) if len(members) > 1 else []
    differing = _property_analysis(readable, issues) if len(readable) > 1 else {}
    total_rows = sum((t.get("n_rows") or 0) for m in readable for t in m["tables"].values())
    severities = {i["severity"] for i in issues}
    return {
        "name": name,
        "counts": counts,
        "status": "WARNING" if "WARNING" in severities or "ERROR" in severities else "OK",
        "summary": {"total_size": human_size(sum(m.get("size_bytes", 0) for m in members)),
                    "total_rows": total_rows,
                    "kinds": dict(Counter(m["kind"] for m in members)),
                    "distinct_columns": len({c for m in readable for t in m["tables"].values() for c in t["columns"]})},
        "schema": schema,
        "date_formats": date_formats,
        "expected_columns": {"declared": expected_columns or [], "files_with_problems": expected},
        "duplicate_files": duplicates,
        "differing_properties": differing,
        "failed_files": failed[:MAX_LISTED],
        "skipped_files": skipped,
        "issues": issues,
    }
