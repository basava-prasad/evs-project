"""Dataset inspection engine.

Recursively scans data/raw/, assigns each file to a category from its folder,
reads it with the matching format reader and records what is ACTUALLY in the
file. Raw files are opened read-only; a failure in one file is recorded and the
scan continues.
"""
from __future__ import annotations

import datetime as dt
import platform
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.data import catalog as catalog_mod
from src.data import checksums, consistency
from src.data.loaders import geospatial, misc, osm_pbf, scientific, tabular
from src.data.loaders.formats import (detect_kind, discover_files,  # noqa: F401 (re-exported)
                                      find_primary_for_sidecar, full_suffix)
from src.data.read_config import ReadOverrides, load_read_overrides
from src.data.registry import DatasetCategory, load_categories, resolve_category
from src.utils.config import get_settings
from src.utils.formatting import human_size, truncate
from src.utils.logging_utils import get_logger
from src.utils.paths import PROJECT_ROOT, get_raw_dir

log = get_logger("inspection")

# Kinds that are reported but never parsed as data.
NON_DATA_KINDS = {"documentation", "sidecar", "archive", "unsupported"}

ERROR_HINTS = {
    "xlrd": "Legacy .xls files need the 'xlrd' package: run `pip install xlrd`, or re-save the file as .xlsx.",
    "No such file": "The file disappeared during the scan.",
    "Permission denied": "The file is locked (open in Excel?) or not readable. Close it and re-run.",
}


# =============================================================================
# Discovery
# =============================================================================
def plan_units(files: list[Path], settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Group files into inspection units.

    Many files of the same type in one folder (e.g. 10,000 traffic-camera frames
    or label files) are summarised as one *collection* instead of 10,000 entries.
    """
    threshold = settings["inspection"]["collection_threshold"]
    groups: dict[tuple[Path, str], list[Path]] = defaultdict(list)
    for f in files:
        groups[(f.parent, full_suffix(f))].append(f)
    units: list[dict[str, Any]] = []
    for (folder, suffix), members in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        kind = detect_kind(members[0])
        if (kind == "image" and len(members) > 1) or len(members) > threshold:
            units.append({"type": "collection", "folder": folder, "suffix": suffix, "kind": kind, "files": members})
        else:
            units.extend({"type": "file", "path": m} for m in members)
    return units


# =============================================================================
# Per-file inspection
# =============================================================================
def _msg(level: str, text: str) -> dict[str, str]:
    return {"level": level, "text": text}


def _tables_from_frames(frames, settings) -> list[dict[str, Any]]:
    ins = settings["inspection"]
    return [{"name": name, "profile": tabular.profile_dataframe(df, ins["sample_rows"], ins["sample_cell_width"])}
            for name, df in frames]


def _inspect_by_kind(path: Path, kind: str, settings: dict[str, Any],
                     options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Dispatch to the correct reader. Raises on unreadable files.

    ``options`` are per-dataset read overrides (CSV / Excel only).
    """
    ins = settings["inspection"]
    large = path.stat().st_size > ins["large_file_mb"] * 1024 * 1024
    n, width = ins["sample_rows"], ins["sample_cell_width"]

    if kind == "csv":
        if large:
            profile, meta = tabular.profile_large_csv(path, ins["chunk_rows"], n, width, options=options)
        else:
            df, meta = tabular.read_csv(path, options=options)
            profile = tabular.profile_dataframe(df, n, width)
        return {"read": meta, "tables": [{"name": None, "profile": profile}]}

    if kind == "excel":
        frames, sheet_names = tabular.read_excel_sheets(path, max_sheets=ins["max_excel_sheets"], options=options)
        details = {"sheet_names": sheet_names, "tables": _tables_from_frames(frames, settings), "notes": []}
        if options and "sheet" in options:
            details["notes"].append(f"Sheet selection from read overrides: {[name for name, _ in frames]}.")
        elif len(sheet_names) > len(frames):
            details["notes"].append(f"Only the first {len(frames)} of {len(sheet_names)} sheets were inspected.")
        return details

    if kind == "json":
        result = tabular.read_json(path)
        if result["form"] == "geojson":
            return {"json_form": "GeoJSON", **geospatial.inspect_vector(path, settings)}
        details: dict[str, Any] = {"json_form": result["form"], "notes": []}
        if "note" in result:
            details["notes"].append(result["note"])
        if "df" in result:
            if result.get("record_path"):
                details["record_path"] = result["record_path"]
                details["notes"].append(f"Records were found at JSON path '{result['record_path']}' "
                                        f"({result.get('total_records'):,} records).")
            details["tables"] = [{"name": None, "profile": tabular.profile_dataframe(result["df"], n, width)}]
        if "structure" in result:
            details["structure"] = result["structure"]
        if result["form"] == "structure":
            details["notes"].append("No list of records found; only the document structure is reported.")
        return details

    if kind == "parquet":
        meta = tabular.parquet_metadata(path)
        if meta["geoparquet"]:
            import geopandas as gpd

            return {"parquet": meta, **geospatial.inspect_vector(path, settings, gdf=gpd.read_parquet(path))}
        if large:
            profile = tabular.profile_chunks(tabular.iter_parquet_chunks(path, ins["chunk_rows"]), n, width)
        else:
            profile = tabular.profile_dataframe(tabular.read_parquet(path), n, width)
        return {"parquet": meta, "tables": [{"name": None, "profile": profile}]}

    if kind == "netcdf":
        return scientific.inspect_netcdf(path, settings)
    if kind == "vector":
        return geospatial.inspect_vector(path, settings)
    if kind == "graphml":
        return geospatial.inspect_graphml(path, settings)
    if kind == "osm_xml":
        return geospatial.inspect_osm_xml(path, settings)
    if kind == "osm_pbf":
        return geospatial.inspect_osm_pbf(path, settings)
    if kind == "raster":
        return geospatial.inspect_raster(path, settings)
    if kind == "xml":
        return misc.inspect_xml(path, settings)
    if kind == "image":
        return misc.inspect_image(path)
    if kind == "archive":
        return misc.inspect_archive(path)
    return {}


def _placement_messages(path: Path, kind: str, folder: str, category: DatasetCategory | None,
                        categories: dict[str, DatasetCategory]) -> list[dict[str, str]]:
    msgs = []
    if category is None:
        msgs.append(_msg("WARNING", f"File is not inside a registered category folder ('{folder}'). "
                                    f"Move it into one of: {', '.join(categories)}."))
    elif kind not in ("documentation", "sidecar", "archive") and not category.accepts(path):
        expected = ", ".join(category.extensions)
        msgs.append(_msg("WARNING", f"Format '{full_suffix(path)}' is not expected in '{category.key}' "
                                    f"(expected: {expected}). Check that the file is in the right folder."))
    return msgs


def _kind_messages(path: Path, kind: str) -> list[dict[str, str]]:
    if kind == "documentation":
        text = "Documentation file - not inspected as data (keeping licences/readmes next to data is good practice)."
        if full_suffix(path) == ".txt":
            text += " If this .txt is actually delimited data, rename it to .csv/.tsv."
        return [_msg("INFO", text)]
    if kind == "sidecar":
        primary = find_primary_for_sidecar(path)
        if primary is not None:
            return [_msg("INFO", f"Companion file of '{primary.name}' (read together with it).")]
        return [_msg("WARNING", "Companion file without its main file (.shp / raster) in this folder.")]
    if kind == "archive":
        return [_msg("WARNING", "Compressed archive - extract its contents into this folder so they can be inspected.")]
    if kind == "unsupported":
        return [_msg("WARNING", f"Format '{full_suffix(path) or '(no extension)'}' is not supported by the inspector. "
                                "If it is tabular, export it to CSV or XLSX.")]
    return []


def _status(messages: list[dict[str, str]], kind: str) -> str:
    levels = {m["level"] for m in messages}
    if "ERROR" in levels:
        return "ERROR"
    if "WARNING" in levels:
        return "WARNING"
    return "NOT_PARSED" if kind in NON_DATA_KINDS else "OK"


def _collect_notes(details: Any, messages: list[dict[str, str]]) -> None:
    """Promote 'notes' found anywhere in the details to INFO messages."""
    if isinstance(details, dict):
        for key, value in details.items():
            if key == "notes" and isinstance(value, list):
                messages.extend(_msg("INFO", str(v)) for v in value)
            else:
                _collect_notes(value, messages)
    elif isinstance(details, list):
        for item in details:
            _collect_notes(item, messages)


def inspect_file(path: Path, raw_dir: Path, categories: dict[str, DatasetCategory],
                 settings: dict[str, Any], overrides: ReadOverrides | None = None) -> dict[str, Any]:
    """Inspect one file. Never raises: failures become ERROR messages."""
    start = time.perf_counter()
    kind = detect_kind(path)
    folder, category = resolve_category(path, raw_dir, categories)
    rel = path.relative_to(raw_dir).as_posix()
    options, matched_patterns = overrides.options_for(rel) if overrides else ({}, [])
    stat = path.stat()
    record: dict[str, Any] = {
        "unit": "file",
        "path": rel,
        "category": category.key if category else folder,
        "category_registered": category is not None,
        "extension": full_suffix(path) or "(none)",
        "kind": kind,
        "size_bytes": stat.st_size,
        "size": human_size(stat.st_size),
        "modified": dt.datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }
    messages = _placement_messages(path, kind, folder, category, categories) + _kind_messages(path, kind)
    if matched_patterns:
        record["read_overrides"] = {"patterns": matched_patterns, "options": options}
        if kind in ("csv", "excel"):
            messages.append(_msg("INFO", f"Read overrides applied from configs/read_overrides.yaml: {options}"))
        else:
            messages.append(_msg("WARNING", f"Read overrides match this file but only apply to CSV/Excel; "
                                            f"ignored for '{kind}' files."))
    details: dict[str, Any] = {}
    if stat.st_size == 0:
        messages.append(_msg("ERROR", "File is empty (0 bytes)."))
    elif kind not in ("documentation", "sidecar", "unsupported"):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                details = _inspect_by_kind(path, kind, settings, options if kind in ("csv", "excel") else None)
            # Library deprecation notices say nothing about the data; keep only data-related warnings.
            data_warnings = [w for w in caught if not issubclass(w.category, (DeprecationWarning,
                                                                               PendingDeprecationWarning,
                                                                               FutureWarning))]
            for text in dict.fromkeys(truncate(w.message, 200) for w in data_warnings[:20]):
                messages.append(_msg("INFO", f"Reader warning: {text}"))
            for err in details.get("parse_errors", []):
                messages.append(_msg("ERROR", f"Parse error: {err}"))
        except MemoryError:
            messages.append(_msg("ERROR", "Not enough memory to read this file. Lower 'large_file_mb' / "
                                          "'chunk_rows' in configs/settings.yaml."))
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the scan
            text = f"Could not read file: {type(exc).__name__}: {truncate(exc, 300)}"
            hint = next((h for key, h in ERROR_HINTS.items() if key in str(exc)), None)
            messages.append(_msg("ERROR", text + (f" Hint: {hint}" if hint else "")))
            log.exception("Failed to inspect %s", path)
    _collect_notes(details, messages)
    record.update({"status": _status(messages, kind), "messages": messages, "details": details,
                   "elapsed_s": round(time.perf_counter() - start, 3)})
    return record


def select_collection_files(files: list[Path], settings: dict[str, Any], raw_dir: Path,
                            sample_size: int | None = None) -> tuple[list[Path], list[dict[str, str]]]:
    """Choose which files of a collection to inspect.

    Default mode ('all') inspects every file. Sampling mode (settings
    'collection_mode: sample' or an explicit ``sample_size``) picks evenly
    spaced files; every file left out is returned with its reason, so nothing
    is skipped silently.
    """
    ins = settings["inspection"]
    mode = "sample" if sample_size else str(ins.get("collection_mode", "all")).lower()
    size = int(sample_size or ins.get("collection_sample_size", 200))
    if mode != "sample" or len(files) <= size:
        return list(files), []
    keep = set(np.linspace(0, len(files) - 1, size).round().astype(int).tolist())
    selected = [f for i, f in enumerate(files) if i in keep]
    reason = f"sampling mode: {len(selected)} of {len(files)} files inspected (evenly spaced selection)"
    skipped = [{"path": f.relative_to(raw_dir).as_posix(), "reason": reason}
               for i, f in enumerate(files) if i not in keep]
    return selected, skipped


def inspect_collection(unit: dict[str, Any], raw_dir: Path, categories: dict[str, DatasetCategory],
                       settings: dict[str, Any], overrides: ReadOverrides | None = None,
                       sample_size: int | None = None, progress: bool = False) -> dict[str, Any]:
    """Inspect EVERY file of a same-type folder collection (or a reported sample) and
    analyse schema / dtype / date-format consistency across the files."""
    files: list[Path] = unit["files"]
    kind = unit["kind"]
    folder_label, category = resolve_category(files[0], raw_dir, categories)
    folder_rel = unit["folder"].relative_to(raw_dir).as_posix()
    selected, skipped = select_collection_files(files, settings, raw_dir, sample_size)
    detail_n = settings["inspection"]["collection_sample_files"]

    members: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    failed_samples = 0
    dims: Counter = Counter()
    iterator: Any = selected
    if progress and len(selected) > 20:
        from tqdm import tqdm

        iterator = tqdm(selected, desc=f"  {folder_rel}", unit="file", leave=False, file=sys.stderr)
    for f in iterator:
        rec = inspect_file(f, raw_dir, categories, settings, overrides)
        members.append(consistency.extract_member(rec))
        if kind == "image" and rec["details"].get("width"):
            dims[f"{rec['details']['width']}x{rec['details']['height']} {rec['details'].get('mode')}"] += 1
        # Keep full detail for the first few files and the first few failures.
        if len(samples) - failed_samples < detail_n:
            samples.append(rec)
        elif rec["status"] == "ERROR" and failed_samples < detail_n:
            samples.append(rec)
            failed_samples += 1

    analysis = consistency.analyse_group(members, f"{folder_rel}/*{unit['suffix']}", raw_dir, skipped=skipped)
    messages = _placement_messages(files[0], kind, folder_label, category, categories)
    c = analysis["counts"]
    messages.append(_msg("INFO", f"Collection: {c['total_files']} files - {c['inspected_ok']} inspected OK, "
                                 f"{c['failed']} failed, {c['not_parsed']} not parsed, {c['skipped']} skipped."))
    messages += [_msg(i["severity"], i["message"]) for i in analysis["issues"]]
    if kind == "image":
        messages.append(_msg("INFO", "Look for annotation files (labels/.txt/.xml/.json) and the dataset's class "
                                     "list next to these images; they are needed for vehicle-detection use."))
    total = sum(f.stat().st_size for f in files)
    status = _status(messages, kind if kind in NON_DATA_KINDS else "csv")
    if c["failed"] and c["failed"] == c["total_files"] - c["skipped"]:
        status = "ERROR"  # nothing in the collection could be read
    return {
        "unit": "collection",
        "path": f"{folder_rel}/*{unit['suffix']}",
        "category": category.key if category else folder_label,
        "category_registered": category is not None,
        "extension": unit["suffix"] or "(none)",
        "kind": kind,
        "size_bytes": total,
        "size": human_size(total),
        "status": status,
        "messages": messages,
        "details": {
            "file_count": len(files),
            "inspected_files": len(selected),
            "counts": c,
            "first_files": [f.name for f in files[:10]],
            "image_dimensions": dict(dims),
            "consistency": analysis,
            "members": members,
            "sample_inspections": samples,
        },
    }


# =============================================================================
# Catalog / dataset-level analysis
# =============================================================================
def _attach_catalog(records: list[dict[str, Any]], file_to_ids: dict[str, list[str]]) -> None:
    for r in records:
        if r["unit"] == "file":
            r["dataset_ids"] = file_to_ids.get(r["path"], [])
            r["registered"] = bool(r["dataset_ids"])
        else:
            ids: set[str] = set()
            unregistered = 0
            for m in r["details"]["members"]:
                m["dataset_ids"] = file_to_ids.get(m["path"], [])
                ids.update(m["dataset_ids"])
                unregistered += not m["dataset_ids"]
            for s in r["details"]["consistency"]["skipped_files"]:
                ids.update(file_to_ids.get(s["path"], []))
            r["dataset_ids"] = sorted(ids)
            r["registered"] = unregistered == 0
            r["unregistered_members"] = unregistered


def _dataset_consistency(records: list[dict[str, Any]], catalog_report: dict[str, Any],
                         raw_dir: Path) -> list[dict[str, Any]]:
    """Consistency analysis for every catalog dataset with several files (or expected columns)."""
    members_by_path: dict[str, dict[str, Any]] = {}
    for r in records:
        if r["unit"] == "file":
            members_by_path[r["path"]] = consistency.extract_member(r)
        else:
            members_by_path.update({m["path"]: m for m in r["details"]["members"]})
    results = []
    for ds in catalog_report["datasets"]:
        if not ds["dataset_id"]:
            continue
        members = [members_by_path[p] for p in ds["files"] if p in members_by_path
                   and members_by_path[p]["kind"] not in NON_DATA_KINDS]
        not_inspected = [{"path": p, "reason": "not inspected (sampling mode or category filter)"}
                         for p in ds["files"] if p not in members_by_path]
        if len(members) >= 2 or (members and ds["expected_columns"]):
            analysis = consistency.analyse_group(members, ds["dataset_id"], raw_dir,
                                                 expected_columns=ds["expected_columns"], skipped=not_inspected)
            analysis.update({"dataset_id": ds["dataset_id"], "dataset_name": ds["dataset_name"],
                             "raw_path": ds["raw_path"]})
            results.append(analysis)
    return results


# =============================================================================
# Full run
# =============================================================================
def run_inspection(raw_dir: Path | None = None, only_category: str | None = None,
                   progress: bool = True, collection_sample: int | None = None,
                   catalog_path: Path | None = None, manifest_path: Path | None = None,
                   overrides_path: Path | None = None) -> dict[str, Any]:
    """Inspect every dataset under data/raw and return the full report dict.

    collection_sample: inspect only N evenly spaced files per large collection
    (all skipped files are listed). Paths default to the project's catalog,
    checksum manifest and read-override config.
    """
    settings = get_settings()
    osm_pbf.set_progress(progress)
    categories = load_categories()
    overrides = load_read_overrides(overrides_path)
    raw_dir = (raw_dir or get_raw_dir()).resolve()
    all_files = discover_files(raw_dir)
    files = all_files
    if only_category:
        files = [f for f in files if resolve_category(f, raw_dir, categories)[0] == only_category]
    units = plan_units(files, settings)

    iterator: Any = units
    if progress and units:
        from tqdm import tqdm

        iterator = tqdm(units, desc="Inspecting", unit="item", file=sys.stderr)
    records = []
    for unit in iterator:
        if unit["type"] == "collection":
            records.append(inspect_collection(unit, raw_dir, categories, settings, overrides,
                                              collection_sample, progress))
        else:
            records.append(inspect_file(unit["path"], raw_dir, categories, settings, overrides))

    catalog_report = catalog_mod.check_catalog(raw_dir, all_files, set(categories),
                                               catalog_path or catalog_mod.DEFAULT_CATALOG)
    _attach_catalog(records, catalog_report["file_to_datasets"])
    dataset_reports = _dataset_consistency(records, catalog_report, raw_dir)
    integrity = checksums.quick_status(raw_dir, all_files, manifest_path or checksums.DEFAULT_MANIFEST)

    cat_rows = []
    for key, cat in categories.items():
        if only_category and key != only_category:
            continue
        recs = [r for r in records if r["category"] == key]
        n_files = sum(r["details"].get("file_count", 1) if r["unit"] == "collection" else 1 for r in recs)
        cat_rows.append({
            "key": key, "title": cat.title, "folder": cat.raw_folder, "files": n_files,
            "size_bytes": sum(r["size_bytes"] for r in recs), "size": human_size(sum(r["size_bytes"] for r in recs)),
            "ok": sum(r["status"] == "OK" for r in recs), "warnings": sum(r["status"] == "WARNING" for r in recs),
            "errors": sum(r["status"] == "ERROR" for r in recs), "not_parsed": sum(r["status"] == "NOT_PARSED" for r in recs),
            "expected_formats": list(cat.extensions) or ["any"], "contents": list(cat.contents),
        })
    status_counts: dict[str, int] = defaultdict(int)
    for r in records:
        status_counts[r["status"]] += 1
    collection_counts = [r["details"]["counts"] for r in records if r["unit"] == "collection"]
    return {
        "report_type": "inspection",
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "raw_dir": str(raw_dir),
        "raw_dir_exists": raw_dir.exists(),
        "python": f"{platform.python_version()} ({sys.executable})",
        "summary": {"total_files": len(files), "total_size_bytes": sum(f.stat().st_size for f in files),
                    "total_size": human_size(sum(f.stat().st_size for f in files)),
                    "inspected_items": len(records), "status_counts": dict(status_counts),
                    "collection_files_failed": sum(c["failed"] for c in collection_counts),
                    "collection_files_skipped": sum(c["skipped"] for c in collection_counts),
                    "catalog_entries": catalog_report["entry_count"],
                    "unregistered_files": len(catalog_report["unregistered_files"])},
        "categories": cat_rows,
        "unregistered_locations": sorted({r["category"] for r in records if not r["category_registered"]}),
        "read_overrides": {"source": overrides.source, "entries": len(overrides.entries), "errors": overrides.errors},
        "catalog": {k: v for k, v in catalog_report.items() if k != "file_to_datasets"},
        "dataset_consistency": dataset_reports,
        "integrity": integrity,
        "records": records,
    }
