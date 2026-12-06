"""Render inspection / validation reports to Markdown + JSON and print console summaries."""
from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

from src.utils.formatting import md_table, sanitize, truncate
from src.utils.paths import get_reports_dir

STATUS_ICON = {"OK": "OK", "PASS": "PASS", "WARNING": "WARN", "ERROR": "ERROR", "NOT_PARSED": "INFO",
               "SKIPPED": "SKIP", "INFO": "INFO"}


# =============================================================================
# Saving
# =============================================================================
def save_report(report: dict[str, Any], markdown: str, prefix: str,
                out_dir: Path | None = None) -> dict[str, Path]:
    """Write timestamped .md and .json files plus '<prefix>_latest' copies."""
    out_dir = out_dir or get_reports_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = out_dir / f"{prefix}_{stamp}.md"
    json_path = out_dir / f"{prefix}_{stamp}.json"
    md_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(sanitize(report), indent=2, ensure_ascii=False), encoding="utf-8")
    latest_md, latest_json = out_dir / f"{prefix}_latest.md", out_dir / f"{prefix}_latest.json"
    shutil.copyfile(md_path, latest_md)
    shutil.copyfile(json_path, latest_json)
    return {"markdown": md_path, "json": json_path, "latest_markdown": latest_md, "latest_json": latest_json}


# =============================================================================
# Inspection report
# =============================================================================
def _profile_md(profile: dict[str, Any], max_cols: int, heading: str) -> list[str]:
    out = [f"{heading}", "",
           f"- Rows: **{profile['n_rows']:,}**  |  Columns: **{profile['n_columns']:,}**  |  "
           f"Duplicate rows: **{profile['duplicate_rows']:,}** ({profile['duplicate_method']})", ""]
    cols = profile["columns"]
    out.append(md_table(["Column", "Dtype", "Missing", "Missing %", "Unique", "Min", "Max"],
                        [[c["name"], c["dtype"], f"{c['missing']:,}", c["missing_pct"],
                          "-" if c["unique"] is None else f"{c['unique']:,}",
                          truncate(c["min"], 25) if c["min"] is not None else "",
                          truncate(c["max"], 25) if c["max"] is not None else ""] for c in cols[:max_cols]]))
    if len(cols) > max_cols:
        out.append(f"\n_{len(cols) - max_cols} more columns are listed in the JSON report._")
    if profile.get("geometry"):
        g = profile["geometry"]
        out += ["", f"Geometry column `{g['column']}`: types {g['types']}, null {g['null']}, "
                    f"empty {g['empty']}, invalid {g['invalid']}"]
    if profile["sample"]:
        sample_cols = list(profile["sample"][0].keys())[:12]
        out += ["", f"Sample records (first {len(profile['sample'])} rows"
                    + (", first 12 columns" if len(profile["sample"][0]) > 12 else "") + "):", "",
                md_table(sample_cols, [[row.get(c, "") for c in sample_cols] for row in profile["sample"]])]
    out.append("")
    return out


def _kv_lines(details: dict[str, Any], keys: list[str]) -> list[str]:
    return [f"- **{k}**: {truncate(details[k], 300)}" for k in keys if k in details and details[k] not in (None, {}, [])]


def _details_md(rec: dict[str, Any], max_cols: int) -> list[str]:
    d = rec.get("details") or {}
    kind = rec["kind"]
    out: list[str] = []
    if "read" in d:
        out.append(f"- Encoding `{d['read'].get('encoding')}`, delimiter `{d['read'].get('delimiter')!r}`")
    if "sheet_names" in d:
        out.append(f"- Sheets: {d['sheet_names']}")
    if "json_form" in d:
        out.append(f"- JSON form: {d['json_form']}" + (f", records at `{d['record_path']}`" if d.get("record_path") else ""))
    if "parquet" in d:
        out.append(f"- Parquet: {d['parquet']}")
    for table in d.get("tables", []):
        out += _profile_md(table["profile"], max_cols, f"**Table{' - sheet ' + repr(table['name']) if table['name'] else ''}**")
    for layer in d.get("layers", []):
        out += [f"**Layer `{layer.get('name')}`**", ""]
        out += _kv_lines(layer, ["driver", "feature_count", "declared_geometry_type", "crs",
                                 "crs_is_geographic", "bounds_native", "bounds_wgs84"])
        out.append("")
        out += _profile_md(layer["profile"], max_cols, "Attributes:")
    if kind == "graphml":
        out += _kv_lines(d, ["loader", "crs", "directed", "multigraph", "nodes", "edges", "self_loops",
                             "isolated_nodes", "components", "bounds_native", "bounds_wgs84"])
        out += ["", "Edge attribute coverage (%):", "",
                md_table(["Attribute", "Coverage %"], d.get("edge_attribute_coverage_pct", {}).items()), "",
                "Node attribute coverage (%):", "",
                md_table(["Attribute", "Coverage %"], d.get("node_attribute_coverage_pct", {}).items()), ""]
    if kind == "osm_xml":
        out += _kv_lines(d, ["element_counts", "declared_bounds", "highway_tag_values", "top_way_tag_keys"])
    if kind == "osm_pbf":
        out += _kv_lines(d, ["inspection_mode", "scan_complete", "parse_errors", "parser", "pbf_header_detected",
                             "header_options", "header_bounds_wgs84", "entity_counts",
                             "highway_ways", "highway_way_share_pct", "highway_way_node_refs",
                             "highway_way_id_range", "highway_way_timestamp_range", "highway_way_tag_key_count",
                             "relation_types", "road_route_relations", "scan_seconds", "scan_workers",
                             "scan_throughput_mib_s", "peak_total_rss_mb", "blocks_scanned", "cache"])
        if d.get("highway_tag_values"):
            out += ["", "Highway classes (ways):", "",
                    md_table(["highway", "Ways"], d["highway_tag_values"].items()), ""]
        if d.get("highway_way_tag_key_coverage_pct"):
            cov = list(d["highway_way_tag_key_coverage_pct"].items())[:40]
            out += ["Tag keys on highway ways (top 40 by coverage; full list in JSON):", "",
                    md_table(["Key", "Coverage %"], cov), ""]

    if kind == "raster":
        out += _kv_lines(d, ["driver", "width", "height", "band_count", "dtypes", "crs", "crs_linear_units",
                             "resolution", "nodata", "bounds_native", "bounds_wgs84"])
        if d.get("band_stats"):
            out += ["", md_table(["Band", "Min", "Max", "Mean", "Nodata %"],
                                 [[b["band"], b["min"], b["max"], b["mean"], b["nodata_pct"]] for b in d["band_stats"]])]
    if kind == "netcdf":
        blocks = {"(root)": d.get("root", {}), **(d.get("group_details") or {})}
        out += _kv_lines(d, ["groups"])
        for name, block in blocks.items():
            if not isinstance(block, dict) or not block.get("dimensions") and not block.get("data_variables"):
                continue
            out += ["", f"**Group {name}** - dimensions: {block.get('dimensions')}", "",
                    md_table(["Coordinate", "Dims", "Dtype", "Units", "Min", "Max"],
                             [[k, v["dims"], v["dtype"], v.get("units"), truncate(v.get("min", ""), 25),
                               truncate(v.get("max", ""), 25)] for k, v in block.get("coordinates", {}).items()]),
                    "", md_table(["Variable", "Dims", "Dtype", "Units", "Long name", "Missing %"],
                                 [[k, v["dims"], v["dtype"], v.get("units"), truncate(v.get("long_name") or "", 40),
                                   v.get("missing_pct")] for k, v in block.get("data_variables", {}).items()])]
    if kind == "xml":
        out += _kv_lines(d, ["root_tag", "root_attributes", "element_tag_counts"])
    if kind == "image" and rec["unit"] == "file":
        out += _kv_lines(d, ["format", "width", "height", "mode"])
    if kind == "archive":
        out += _kv_lines(d, ["entry_count", "uncompressed_bytes", "extensions", "first_entries"])
    if "structure" in d and not d.get("tables"):
        out += ["", "JSON structure:", "", "```json", json.dumps(d["structure"], indent=2)[:3000], "```"]
    if rec["unit"] == "collection":
        out += _kv_lines(d, ["file_count", "inspected_files", "first_files", "image_dimensions"])
        if d.get("consistency"):
            out += [""] + _consistency_md(d["consistency"])
        for sub in d.get("sample_inspections", []):
            out += ["", f"<details><summary>Sample file: {sub['path']} ({STATUS_ICON[sub['status']]})</summary>", ""]
            out += _details_md(sub, max_cols)
            out += ["</details>"]
    return out


def _consistency_md(a: dict[str, Any], max_list: int = 20) -> list[str]:
    """Markdown for a multi-file consistency analysis (collection or catalog dataset)."""
    c = a["counts"]
    out = [md_table(["Total files", "Inspected OK", "Failed", "Not parsed", "Skipped", "Total rows", "Size"],
                    [[c["total_files"], c["inspected_ok"], c["failed"], c["not_parsed"], c["skipped"],
                      f"{a['summary']['total_rows']:,}", a["summary"]["total_size"]]]), ""]
    for label, s in a.get("schema", {}).items():
        state = "consistent" if s.get("consistent") else "INCONSISTENT"
        out.append(f"- Schema `{label}`: {state} across {s['files']} file(s); "
                   f"{s.get('distinct_column_sets', 1)} distinct column set(s); "
                   f"reference columns: {truncate(s['reference_columns'], 300)}")
        for dev in s.get("deviating_files", [])[:max_list]:
            out.append(f"  - `{dev['path']}` missing {dev['missing_columns']} extra {dev['extra_columns']}")
        if s.get("deviating_file_count", 0) > max_list:
            out.append(f"  - ... {s['deviating_file_count'] - max_list} more (see JSON)")
    if a.get("issues"):
        out += ["", md_table(["Severity", "Check", "Finding"],
                             [[i["severity"], i["check"], i["message"]] for i in a["issues"]])]
    if a.get("failed_files"):
        out += ["", f"Failed files ({len(a['failed_files'])}):"]
        out += [f"- `{f['path']}`: {truncate(f['error'], 160)}" for f in a["failed_files"][:max_list]]
    if a.get("skipped_files"):
        out += ["", f"Skipped files ({len(a['skipped_files'])}) - reason: {a['skipped_files'][0]['reason']}:"]
        out += [f"- `{s['path']}`" for s in a["skipped_files"][:max_list]]
        if len(a["skipped_files"]) > max_list:
            out.append(f"- ... {len(a['skipped_files']) - max_list} more (all listed in the JSON report)")
    out.append("")
    return out


def _catalog_md(cat: dict[str, Any], max_list: int = 50) -> list[str]:
    out = [f"- Catalog: `{cat['catalog_path']}` ({'found' if cat['exists'] else 'NOT FOUND'}), "
           f"{cat['entry_count']} entr{'y' if cat['entry_count'] == 1 else 'ies'}, "
           f"{cat['registered_files']} registered file(s), {len(cat['unregistered_files'])} unregistered data file(s)", ""]
    if cat["datasets"]:
        out += [md_table(["Dataset ID", "Name", "Category", "raw_path", "Files", "Incomplete metadata", "Status"],
                         [[d["dataset_id"], d["dataset_name"], d["dataset_category"], "; ".join(d["raw_path"]),
                           d["file_count"], ", ".join(d["incomplete_metadata"]) or "-", d["processing_status"]]
                          for d in cat["datasets"]]), ""]
    entry_issues = [i for i in cat["issues"] if not (i.get("path") and i["message"].startswith("File is not registered"))]
    if entry_issues:
        out += [md_table(["Severity", "Dataset", "Row", "Finding"],
                         [[i["severity"], i.get("dataset_id") or "", i.get("row") or "", (f"`{i['path']}`: " if i.get("path") else "") + i["message"]]
                          for i in entry_issues]), ""]
    if cat["unregistered_files"]:
        out.append(f"Unregistered data files ({len(cat['unregistered_files'])}):")
        out += [f"- `{p}`" for p in cat["unregistered_files"][:max_list]]
        if len(cat["unregistered_files"]) > max_list:
            out.append(f"- ... {len(cat['unregistered_files']) - max_list} more (see JSON)")
        out.append("")
    return out


def _integrity_md(integ: dict[str, Any]) -> list[str]:
    if not integ.get("manifest_exists"):
        return [f"- {integ.get('note')}", ""]
    if integ.get("error"):
        return [f"- ERROR reading manifest: {integ['error']}", ""]
    out = [f"- Manifest `{integ['manifest']}`: {integ['recorded_files']} recorded file(s)."]
    for key, label in (("unrecorded_files", "Not yet recorded"), ("missing_files", "Recorded but MISSING"),
                       ("size_changed_files", "Size CHANGED since recording"),
                       ("modified_time_changed_files", "Modification time changed (content may be identical)")):
        if integ.get(key):
            out.append(f"- {label} ({len(integ[key])}): {truncate(integ[key][:20], 600)}")
    out += [f"- {integ['note']}", ""]
    return out


def render_inspection_markdown(report: dict[str, Any], max_cols: int = 60) -> str:
    s = report["summary"]
    lines = [
        "# EcoRoute AI - Dataset Inspection Report", "",
        f"- Generated: {report['generated_at']}",
        f"- Raw data directory: `{report['raw_dir']}`",
        f"- Python: {report['python']}",
        f"- Files found: **{s['total_files']:,}** ({s['total_size']}) in **{s['inspected_items']:,}** inspection item(s)",
        f"- Status counts: {s['status_counts'] or 'n/a'}", "",
        "> Everything below is read from the files themselves. No metadata is assumed. "
        "Raw files were opened read-only.", "",
        "## 1. Summary by category", "",
        md_table(["Category", "Folder", "Files", "Size", "OK", "Warnings", "Errors", "Not parsed"],
                 [[c["title"], f"`{c['folder']}`", c["files"], c["size"], c["ok"], c["warnings"], c["errors"],
                   c["not_parsed"]] for c in report["categories"]]),
        "",
    ]
    empty = [c for c in report["categories"] if c["files"] == 0]
    if empty:
        lines += ["## 2. Categories still waiting for data", ""]
        for c in empty:
            lines.append(f"- **{c['title']}** -> place files in `{c['folder']}` "
                         f"(expected formats: {', '.join(c['expected_formats'])})")
        lines.append("")
    if report["unregistered_locations"]:
        lines += ["## Files outside registered category folders", "",
                  *[f"- `{loc}`" for loc in report["unregistered_locations"]], ""]
    lines += ["## 3. Issues requiring attention", ""]
    flagged = [(r, m) for r in report["records"] for m in r["messages"] if m["level"] in ("ERROR", "WARNING")]
    lines += ([md_table(["Level", "File", "Message"], [[m["level"], f"`{r['path']}`", m["text"]] for r, m in flagged])]
              if flagged else ["No errors or warnings."])
    ro = report.get("read_overrides")
    if ro and ro.get("errors"):
        lines += ["", "**Read-override configuration errors** (entries ignored):", ""]
        lines += [f"- {e}" for e in ro["errors"]]
    if report.get("catalog"):
        lines += ["", "## 4. Dataset catalog", ""] + _catalog_md(report["catalog"])
    if report.get("dataset_consistency") is not None:
        lines += ["## 5. Multi-file dataset consistency", ""]
        if not report["dataset_consistency"]:
            lines += ["_No catalog dataset currently has several inspected files (or declared expected columns)._", ""]
        for a in report["dataset_consistency"]:
            lines += [f"### {a['dataset_id']} - {a.get('dataset_name') or ''}  [{a['status']}]", "",
                      f"raw_path: {a.get('raw_path')}; expected columns: {a['expected_columns']['declared'] or 'not declared'}", ""]
            lines += _consistency_md(a)
    if report.get("integrity"):
        lines += ["## 6. Raw data integrity (quick check)", ""] + _integrity_md(report["integrity"])
    lines += ["", "## 7. File details", ""]
    if not report["records"]:
        lines.append("_No dataset files found in data/raw/. Add datasets and re-run `python main.py inspect`._")
    current_cat = None
    for rec in sorted(report["records"], key=lambda r: (r["category"], r["path"])):
        if rec["category"] != current_cat:
            current_cat = rec["category"]
            lines += [f"### Category: {current_cat}", ""]
        lines += [f"#### `{rec['path']}`  [{STATUS_ICON[rec['status']]}]", "",
                  f"- Kind: {rec['kind']}  |  Extension: `{rec['extension']}`  |  Size: {rec['size']}"
                  + (f"  |  Modified: {rec['modified']}" if rec.get("modified") else "")
                  + f"  |  Dataset: {', '.join(rec.get('dataset_ids') or []) or 'UNREGISTERED'}"]
        for m in rec["messages"]:
            lines.append(f"- {m['level']}: {m['text']}")
        lines.append("")
        lines += _details_md(rec, max_cols)
        lines.append("")
    return "\n".join(lines) + "\n"


# =============================================================================
# Validation report
# =============================================================================
def render_validation_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# EcoRoute AI - Dataset Validation Report", "",
        f"- Generated: {report['generated_at']}",
        f"- Raw data directory: `{report['raw_dir']}`",
        f"- Study area (for coverage checks): {report['study_area']['name']}",
        f"- Items validated: **{s['validated_items']:,}** ({s['total_files']:,} files)",
        f"- Status counts: {s['status_counts'] or 'n/a'}", "",
        "> Validation is read-only. Nothing in data/raw was modified. Heuristic checks (coordinate, timestamp, "
        "unit and non-negativity detection from column names) are labelled and must be confirmed manually.", "",
        "## 1. Overview", "",
    ]
    if report["records"]:
        lines.append(md_table(["File", "Category", "Kind", "Rows checked", "Status", "Errors", "Warnings"],
                              [[f"`{r['path']}`", r["category"], r["kind"],
                                "" if r["rows_checked"] is None else f"{r['rows_checked']:,}", r["status"],
                                sum(i["severity"] == "ERROR" for i in r["issues"]),
                                sum(i["severity"] == "WARNING" for i in r["issues"])] for r in report["records"]]))
    else:
        lines.append("_No dataset files found in data/raw/. Nothing to validate yet._")
    if report.get("categories_without_data"):
        lines += ["", f"Categories without data: {', '.join(report['categories_without_data'])}"]
    lines += ["", "## 2. Cross-dataset compatibility", ""]
    for scope, issues in report["compatibility"].items():
        lines.append(f"**{scope}**")
        lines.append("")
        for i in issues:
            lines.append(f"- {i['severity']} ({i['check']}): {i['message']}")
        lines.append("")
    lines += ["## 3. Per-file results", ""]
    for rec in report["records"]:
        lines += [f"### `{rec['path']}`  [{rec['status']}]", ""]
        rows = [[i["severity"], i["check"], i.get("column") or "", i["message"]] for i in rec["issues"]]
        lines += [md_table(["Severity", "Check", "Column", "Message"], rows), ""]
        if rec.get("facts", {}).get("classifications"):
            lines.append("Classification-like columns (unique values, for building mapping tables):")
            for col, vals in rec["facts"]["classifications"].items():
                lines.append(f"- `{col}`: {truncate(vals, 400)}")
            lines.append("")
        if rec.get("file_results"):
            counts = {}
            for fr in rec["file_results"]:
                counts[fr["status"]] = counts.get(fr["status"], 0) + 1
            lines += [f"Per-file status across the collection: {counts}"
                      + (f"; skipped: {len(rec.get('skipped_files', []))}" if rec.get("skipped_files") else ""), ""]
            bad = [fr for fr in rec["file_results"] if fr["status"] == "ERROR"]
            lines += [f"- ERROR: `{fr['path']}`" for fr in bad[:20]]
            if bad:
                lines.append("")
        for sub in rec.get("sampled_files", []):
            lines += [f"<details><summary>Sampled file {sub['path']} [{sub['status']}]</summary>", "",
                      md_table(["Severity", "Check", "Column", "Message"],
                               [[i["severity"], i["check"], i.get("column") or "", i["message"]] for i in sub["issues"]]),
                      "", "</details>", ""]
    return "\n".join(lines) + "\n"


# =============================================================================
# Console
# =============================================================================
def print_inspection_summary(report: dict[str, Any], paths: dict[str, Path] | None) -> None:
    s = report["summary"]
    print("\n=== EcoRoute AI - dataset inspection ===")
    print(f"Raw data dir : {report['raw_dir']}")
    print(f"Files found  : {s['total_files']} ({s['total_size']}), status counts: {s['status_counts'] or '-'}\n")
    print(f"{'Category':<20}{'Files':>7}{'Size':>11}{'OK':>5}{'Warn':>6}{'Err':>5}  Folder")
    for c in report["categories"]:
        print(f"{c['title'][:19]:<20}{c['files']:>7}{c['size']:>11}{c['ok']:>5}{c['warnings']:>6}{c['errors']:>5}  {c['folder']}")
    for loc in report["unregistered_locations"]:
        print(f"  ! files outside category folders: {loc}")
    if report["records"]:
        print("\nItems:")
        for r in report["records"]:
            print(f"  [{STATUS_ICON[r['status']]:<5}] {r['path']}  ({r['kind']}, {r['size']})")
            for m in r["messages"]:
                if m["level"] in ("ERROR", "WARNING"):
                    print(f"           {m['level']}: {truncate(m['text'], 140)}")
    else:
        print("\nNo datasets yet - place downloaded files in the folders above (see docs/datasets/DATASET_GUIDE.md).")
    for err in (report.get("read_overrides") or {}).get("errors", []):
        print(f"  ! read_overrides.yaml: {err}")
    cat = report.get("catalog")
    if cat:
        n_issues = sum(i["severity"] in ("ERROR", "WARNING") for i in cat["issues"])
        print(f"\nCatalog      : {cat['entry_count']} entries, {cat['registered_files']} registered / "
              f"{len(cat['unregistered_files'])} unregistered data files, {n_issues} catalog warning(s)/error(s)")
    for a in report.get("dataset_consistency", []):
        c = a["counts"]
        print(f"  Dataset {a['dataset_id']}: {c['total_files']} files, {c['failed']} failed, "
              f"{sum(i['severity'] == 'WARNING' for i in a['issues'])} consistency warning(s) [{a['status']}]")
    integ = report.get("integrity") or {}
    if integ.get("manifest_exists") and not integ.get("error"):
        print(f"Integrity    : {len(integ['unrecorded_files'])} unrecorded, {len(integ['missing_files'])} missing, "
              f"{len(integ['size_changed_files'])} size-changed file(s) vs checksum manifest (quick check)")
    elif integ:
        print(f"Integrity    : {integ.get('error') or integ.get('note')}")
    if paths:
        print(f"\nReport: {paths['latest_markdown']}\nJSON  : {paths['latest_json']}")


def print_validation_summary(report: dict[str, Any], paths: dict[str, Path] | None) -> None:
    s = report["summary"]
    print("\n=== EcoRoute AI - dataset validation ===")
    print(f"Items validated: {s['validated_items']}  status counts: {s['status_counts'] or '-'}")
    for r in report["records"]:
        errs = sum(i["severity"] == "ERROR" for i in r["issues"])
        warns = sum(i["severity"] == "WARNING" for i in r["issues"])
        print(f"  [{r['status']:<7}] {r['path']}  errors={errs} warnings={warns}")
    if not report["records"]:
        print("No datasets found in data/raw/ - nothing to validate yet.")
    n_compat = sum(1 for v in report["compatibility"].values() for i in v if i["severity"] == "WARNING")
    print(f"Cross-dataset compatibility warnings: {n_compat}")
    if paths:
        print(f"\nReport: {paths['latest_markdown']}\nJSON  : {paths['latest_json']}")
