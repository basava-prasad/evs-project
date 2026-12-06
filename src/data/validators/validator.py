"""Dataset validation engine.

Runs readability, missing-value, duplicate, numeric-validity, coordinate,
timestamp, unit and dtype-consistency checks on every dataset in data/raw/,
then a cross-dataset compatibility analysis. Raw files are opened read-only
and are never modified.
"""
from __future__ import annotations

import datetime as dt
import platform
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.inspection import discover_files, plan_units, select_collection_files
from src.data.loaders import geospatial, misc, osm_pbf, scientific, tabular
from src.data.loaders.formats import detect_kind, full_suffix
from src.data.read_config import ReadOverrides, load_read_overrides
from src.data.registry import DatasetCategory, load_categories, resolve_category
from src.data.validators import compatibility, spatial_checks
from src.data.validators.checks import Issue, run_table_checks
from src.utils.config import get_settings
from src.utils.formatting import human_size, truncate
from src.utils.geo import study_area_bounds
from src.utils.logging_utils import get_logger
from src.utils.paths import PROJECT_ROOT, get_raw_dir

log = get_logger("validation")

SKIPPED_KINDS = {"documentation", "sidecar", "unsupported", "archive"}


def _overall(issues: list[Issue]) -> str:
    sev = {i.severity for i in issues}
    for level in ("ERROR", "WARNING"):
        if level in sev:
            return level
    return "PASS"


def _merge_facts(acc: dict[str, Any], new: dict[str, Any]) -> None:
    for key in ("timestamps",):
        acc.setdefault(key, []).extend(new.get(key, []))
    for key in ("units", "columns", "classifications"):
        acc.setdefault(key, {}).update(new.get(key, {}))


def _validate_tables(frames: list[tuple[str | None, pd.DataFrame]], settings, study_bbox,
                     issues: list[Issue], facts: dict[str, Any]) -> int:
    max_rows = settings["validation"]["max_rows"]
    rows = 0
    for name, df in frames:
        prefix = f"[sheet '{name}'] " if name else ""
        rows += len(df)
        if len(df) >= max_rows:
            issues.append(Issue("INFO", "sampling", f"{prefix}Only the first {max_rows:,} rows were validated "
                                                    "(see validation.max_rows in configs/settings.yaml)."))
        table_issues, table_facts = run_table_checks(df, settings, study_bbox)
        for i in table_issues:
            i.message = prefix + i.message
        issues.extend(table_issues)
        _merge_facts(facts, table_facts)
    return rows


def _validate_by_kind(path: Path, kind: str, settings, study_bbox,
                      issues: list[Issue], facts: dict[str, Any],
                      options: dict[str, Any] | None = None) -> int | None:
    """Kind-specific validation. Returns rows checked (tables) or None.

    ``options`` are per-dataset read overrides (CSV / Excel only).
    """
    max_rows = settings["validation"]["max_rows"]
    if kind == "csv":
        df, meta = tabular.read_csv(path, nrows=max_rows, options=options)
        for note in meta["notes"]:
            issues.append(Issue("WARNING", "readability", note))
        return _validate_tables([(None, df)], settings, study_bbox, issues, facts)
    if kind == "excel":
        frames, names = tabular.read_excel_sheets(path, nrows=max_rows, options=options,
                                                  max_sheets=settings["inspection"]["max_excel_sheets"])
        return _validate_tables(frames, settings, study_bbox, issues, facts)
    if kind == "json":
        result = tabular.read_json(path, nrows=max_rows)
        if result["form"] == "geojson":
            kind = "vector"
        elif "df" in result:
            return _validate_tables([(None, result["df"])], settings, study_bbox, issues, facts)
        else:
            issues.append(Issue("WARNING", "readability", "JSON parsed, but no list of records was found - "
                                                          "tabular checks skipped."))
            return None
    if kind == "parquet":
        meta = tabular.parquet_metadata(path)
        if not meta["geoparquet"]:
            return _validate_tables([(None, tabular.read_parquet(path, nrows=max_rows))], settings, study_bbox,
                                    issues, facts)
        import geopandas as gpd

        gdf = gpd.read_parquet(path)
        details = geospatial.inspect_vector(path, settings, gdf=gdf)
        issues.extend(spatial_checks.check_vector(details, study_bbox))
        facts["crs"] = [layer.get("crs") for layer in details["layers"]]
        return _validate_tables([(None, pd.DataFrame(gdf.drop(columns=gdf.geometry.name)))], settings,
                                study_bbox, issues, facts)
    if kind == "vector":
        import geopandas as gpd

        details = geospatial.inspect_vector(path, settings)
        issues.extend(spatial_checks.check_vector(details, study_bbox))
        facts["crs"] = [layer.get("crs") for layer in details["layers"]]
        frames = []
        for layer in details["layers"]:
            gdf = gpd.read_file(path, layer=layer["name"], engine="pyogrio", max_features=max_rows)
            frames.append((layer["name"] if len(details["layers"]) > 1 else None,
                           pd.DataFrame(gdf.drop(columns=gdf.geometry.name))))
        return _validate_tables(frames, settings, study_bbox, issues, facts)
    if kind == "raster":
        details = geospatial.inspect_raster(path, settings)
        issues.extend(spatial_checks.check_raster(details, study_bbox))
        facts["crs"] = [details.get("crs")]
        facts["resolution"] = details.get("resolution")
        return None
    if kind == "graphml":
        details = geospatial.inspect_graphml(path, settings)
        issues.extend(spatial_checks.check_graph(details, study_bbox))
        facts["crs"] = [details.get("crs")]
        return None
    if kind == "netcdf":
        details = scientific.inspect_netcdf(path, settings)
        issues.extend(spatial_checks.check_netcdf(details, study_bbox))
        return None
    if kind == "osm_xml":
        details = geospatial.inspect_osm_xml(path, settings)
        issues.extend(spatial_checks.check_osm_xml(details, study_bbox))
        facts["crs"] = ["EPSG:4326"]  # OSM XML coordinates are WGS84 by specification
        return None
    if kind == "osm_pbf":
        details = geospatial.inspect_osm_pbf(path, settings)
        issues.extend(spatial_checks.check_osm_pbf(details, study_bbox))
        facts["crs"] = ["EPSG:4326"]  # OSM PBF coordinates are WGS84 by specification
        return None
    if kind == "xml":
        misc.inspect_xml(path, settings)
        issues.append(Issue("INFO", "readability", "Generic XML is well-formed; content checks require a "
                                                   "dataset-specific parser (later phase)."))
        return None
    if kind == "image":
        misc.verify_image(path)
        return None
    return None


def validate_file(path: Path, raw_dir: Path, categories: dict[str, DatasetCategory],
                  settings: dict[str, Any], study_bbox, overrides: ReadOverrides | None = None) -> dict[str, Any]:
    kind = detect_kind(path)
    folder, category = resolve_category(path, raw_dir, categories)
    issues: list[Issue] = []
    facts: dict[str, Any] = {}
    rows = None
    options, matched = overrides.options_for(path.relative_to(raw_dir).as_posix()) if overrides else ({}, [])
    if matched and kind in ("csv", "excel"):
        issues.append(Issue("INFO", "read_overrides", f"Read overrides applied: {options}"))
    elif matched:
        issues.append(Issue("WARNING", "read_overrides", f"Read overrides match but are ignored for '{kind}' files."))
    if category is None:
        issues.append(Issue("WARNING", "placement", f"Not inside a registered category folder ('{folder}')."))
    if path.stat().st_size == 0:
        issues.append(Issue("ERROR", "readability", "File is empty (0 bytes)."))
    elif kind in SKIPPED_KINDS:
        issues.append(Issue("INFO", "readability", f"'{kind}' files are not validated as data."))
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rows = _validate_by_kind(path, kind, settings, study_bbox, issues, facts,
                                         options if kind in ("csv", "excel") else None)
            issues.insert(0, Issue("PASS", "readability", "File opened and parsed successfully."))
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop validation
            issues.insert(0, Issue("ERROR", "readability", f"Unreadable: {type(exc).__name__}: {truncate(exc, 300)}"))
            log.exception("Validation failed for %s", path)
    return {
        "path": path.relative_to(raw_dir).as_posix(),
        "category": category.key if category else folder,
        "kind": kind,
        "extension": full_suffix(path),
        "size": human_size(path.stat().st_size),
        "rows_checked": rows,
        "status": _overall(issues) if kind not in SKIPPED_KINDS else "SKIPPED",
        "issues": [i.to_dict() for i in issues],
        "facts": facts,
    }


def validate_collection(unit: dict[str, Any], raw_dir: Path, categories, settings, study_bbox,
                        overrides: ReadOverrides | None = None, sample_size: int | None = None,
                        progress: bool = False) -> dict[str, Any]:
    """Validate EVERY file of a collection (or a reported sample) and aggregate the results."""
    files: list[Path] = unit["files"]
    folder, category = resolve_category(files[0], raw_dir, categories)
    selected, skipped = select_collection_files(files, settings, raw_dir, sample_size)
    issues: list[Issue] = []
    facts: dict[str, Any] = {}
    file_results: list[dict[str, Any]] = []
    iterator: Any = selected
    if progress and len(selected) > 20:
        from tqdm import tqdm

        iterator = tqdm(selected, desc=f"  {unit['folder'].name}", unit="file", leave=False, file=sys.stderr)
    if unit["kind"] == "image":
        bad = []
        for f in iterator:
            try:
                misc.verify_image(f)
                file_results.append({"path": f.relative_to(raw_dir).as_posix(), "status": "PASS"})
            except Exception as exc:  # noqa: BLE001
                bad.append(f.relative_to(raw_dir).as_posix())
                file_results.append({"path": bad[-1], "status": "ERROR", "error": truncate(exc, 120)})
        issues.append(Issue("ERROR" if bad else "PASS", "readability",
                            f"{len(bad)} of {len(selected)} images are corrupt, e.g. {bad[:5]}" if bad
                            else f"All {len(selected)} images opened correctly.", data={"corrupt": bad}))
        sub: list[dict[str, Any]] = []
    else:
        sub = []
        for f in iterator:
            res = validate_file(f, raw_dir, categories, settings, study_bbox, overrides)
            sub.append(res)
            _merge_facts(facts, res.get("facts", {}))
            facts.setdefault("crs", []).extend(res.get("facts", {}).get("crs", []))
            file_results.append({"path": res["path"], "status": res["status"],
                                 "errors": sum(i["severity"] == "ERROR" for i in res["issues"]),
                                 "warnings": sum(i["severity"] == "WARNING" for i in res["issues"])})
        # Aggregate issue counts per (severity, check) over all files.
        agg = Counter((i["severity"], i["check"]) for s in sub for i in s["issues"]
                      if i["severity"] in ("ERROR", "WARNING"))
        for (sev, check), n in sorted(agg.items()):
            issues.append(Issue(sev, check, f"{n} {sev.lower()}(s) of type '{check}' across the collection "
                                            "(per-file details in the JSON report)."))
        failed = [s["path"] for s in sub if s["status"] == "ERROR"]
        if failed:
            issues.append(Issue("WARNING", "readability", f"{len(failed)} of {len(sub)} files have ERROR status, "
                                                          f"e.g. {failed[:5]}."))
    status_counts = Counter(r["status"] for r in file_results)
    issues.insert(0, Issue("INFO", "collection",
                           f"{len(files):,} files: {len(selected):,} validated, {len(skipped):,} skipped; "
                           f"status counts {dict(status_counts)}.",
                           data={"total": len(files), "validated": len(selected), "skipped": len(skipped)}))
    if skipped:
        issues.append(Issue("INFO", "sampling", f"{len(skipped)} file(s) not validated ({skipped[0]['reason']}); "
                                                "all are listed under 'skipped_files'."))
    facts["crs"] = sorted({c for c in facts.get("crs", []) if c}) or facts.get("crs", [])
    return {
        "path": unit["folder"].relative_to(raw_dir).as_posix() + f"/*{unit['suffix']}",
        "category": category.key if category else folder,
        "kind": unit["kind"], "extension": unit["suffix"], "size": human_size(sum(f.stat().st_size for f in files)),
        "rows_checked": sum(s["rows_checked"] or 0 for s in sub) or None,
        "status": _overall(issues), "issues": [i.to_dict() for i in issues],
        "facts": facts, "file_results": file_results, "skipped_files": skipped,
        "sampled_files": [s for s in sub if s["status"] == "ERROR"][:10] or sub[:3],
    }


def run_validation(raw_dir: Path | None = None, only_category: str | None = None,
                   progress: bool = True, collection_sample: int | None = None,
                   overrides_path: Path | None = None) -> dict[str, Any]:
    settings = get_settings()
    osm_pbf.set_progress(progress)
    categories = load_categories()
    overrides = load_read_overrides(overrides_path)
    study_bbox = study_area_bounds(settings)
    raw_dir = (raw_dir or get_raw_dir()).resolve()
    files = discover_files(raw_dir)
    if only_category:
        files = [f for f in files if resolve_category(f, raw_dir, categories)[0] == only_category]
    units = plan_units(files, settings)
    iterator = units
    if progress and units:
        from tqdm import tqdm

        iterator = tqdm(units, desc="Validating", unit="item", file=sys.stderr)
    records = []
    for unit in iterator:
        if unit["type"] == "collection":
            records.append(validate_collection(unit, raw_dir, categories, settings, study_bbox, overrides,
                                               collection_sample, progress))
        else:
            records.append(validate_file(unit["path"], raw_dir, categories, settings, study_bbox, overrides))
    return {
        "report_type": "validation",
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "raw_dir": str(raw_dir),
        "python": f"{platform.python_version()} ({sys.executable})",
        "study_area": settings["project"]["study_area"],
        "summary": {"total_files": len(files), "validated_items": len(records),
                    "status_counts": dict(Counter(r["status"] for r in records))},
        "records": records,
        "read_overrides": {"source": overrides.source, "entries": len(overrides.entries), "errors": overrides.errors},
        "compatibility": compatibility.analyse(records),
        "categories_without_data": [k for k in categories if not any(r["category"] == k for r in records)]
        if not only_category else [],
    }
