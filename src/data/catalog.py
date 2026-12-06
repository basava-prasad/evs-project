"""Dataset catalog integration (docs/datasets/DATASET_CATALOG.csv).

Links catalog entries to the files in data/raw/ through the ``raw_path``
column (one or more ';'-separated folder / glob / file patterns), and checks:

* every entry has a unique dataset_id;
* required provenance metadata is filled (blank or 'VERIFY' = incomplete);
* every raw data file belongs to exactly one dataset;
* every entry's patterns actually match files.

The catalog is only READ. Nothing is ever written to it, so missing metadata
is reported, never filled in.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.data.loaders.formats import detect_kind, find_primary_for_sidecar
from src.utils.paths import DATASET_DOCS_DIR
from src.utils.patterns import normalise_pattern, path_matches, split_list

DEFAULT_CATALOG = DATASET_DOCS_DIR / "DATASET_CATALOG.csv"

CATALOG_COLUMNS = [
    "dataset_id", "dataset_name", "dataset_category", "raw_path", "original_source", "download_url",
    "license", "geographic_coverage", "time_coverage", "file_format", "original_filename", "units",
    "description", "target_variables", "expected_columns", "collection_date", "processing_status",
    "data_quality_notes",
]
# Columns without which files cannot be linked or checked at all.
STRUCTURAL_COLUMNS = ["dataset_id", "dataset_category", "raw_path"]
# Provenance metadata that must be completed for every dataset.
REQUIRED_METADATA = ["original_source", "license", "geographic_coverage", "time_coverage"]
# Values that mean "not known yet".
UNKNOWN_MARKERS = {"", "verify", "unknown", "tbd", "todo", "?", "-"}
VALID_STATUSES = {"raw", "inspected", "validated", "cleaned", "processed", "rejected"}
ID_PATTERN = re.compile(r"^[A-Z]{2}-\d{3}$")


@dataclass
class CatalogEntry:
    row: int                      # 1-based line number in the CSV (header = line 1)
    dataset_id: str
    values: dict[str, str]
    patterns: list[str] = field(default_factory=list)
    expected_columns: list[str] = field(default_factory=list)

    def get(self, key: str) -> str:
        return (self.values.get(key) or "").strip()


def _issue(severity: str, message: str, dataset_id: str | None = None, row: int | None = None,
           field_name: str | None = None, path: str | None = None) -> dict[str, Any]:
    return {"severity": severity, "check": "catalog", "message": message, "dataset_id": dataset_id,
            "row": row, "field": field_name, "path": path}


def is_unknown(value: str | None) -> bool:
    return (value or "").strip().lower() in UNKNOWN_MARKERS


def load_catalog(path: Path = DEFAULT_CATALOG) -> tuple[list[CatalogEntry], list[dict[str, Any]], bool]:
    """Read the catalog. Returns (entries, issues, structurally_usable)."""
    issues: list[dict[str, Any]] = []
    if not path.exists():
        issues.append(_issue("WARNING", f"Dataset catalog not found at {path}. No file can be linked to a dataset."))
        return [], issues, False
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip() for h in (reader.fieldnames or [])]
        reader.fieldnames = header
        rows = list(reader)
    missing_structural = [c for c in STRUCTURAL_COLUMNS if c not in header]
    missing_other = [c for c in CATALOG_COLUMNS if c not in header and c not in STRUCTURAL_COLUMNS]
    if missing_structural:
        issues.append(_issue("ERROR", f"Catalog header lacks required column(s) {missing_structural}. "
                                      "Files cannot be linked to datasets until they are added."))
    if missing_other:
        issues.append(_issue("WARNING", f"Catalog header lacks column(s) {missing_other}."))
    entries = []
    for line_no, row in enumerate(rows, start=2):
        values = {k: (v or "").strip() for k, v in row.items() if k is not None}
        if not any(values.values()):
            continue  # blank line
        entries.append(CatalogEntry(row=line_no, dataset_id=values.get("dataset_id", ""), values=values,
                                    patterns=split_list(values.get("raw_path")),
                                    expected_columns=split_list(values.get("expected_columns"))))
    return entries, issues, not missing_structural


def _validate_entries(entries: list[CatalogEntry], category_keys: set[str]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for e in entries:
        did = e.dataset_id
        if not did:
            issues.append(_issue("ERROR", "Entry has no dataset_id.", row=e.row, field_name="dataset_id"))
        elif did in seen:
            issues.append(_issue("ERROR", f"dataset_id '{did}' is used more than once (rows {seen[did]} and {e.row}).",
                                 did, e.row, "dataset_id"))
        else:
            seen[did] = e.row
            if not ID_PATTERN.match(did):
                issues.append(_issue("INFO", f"dataset_id '{did}' does not follow the recommended form "
                                             "'AB-001' (see CATALOG_README.md).", did, e.row, "dataset_id"))
        if not e.get("dataset_name"):
            issues.append(_issue("WARNING", "dataset_name is empty.", did, e.row, "dataset_name"))
        category = e.get("dataset_category")
        if not category:
            issues.append(_issue("WARNING", "dataset_category is empty.", did, e.row, "dataset_category"))
        elif category not in category_keys:
            issues.append(_issue("WARNING", f"dataset_category '{category}' is not a data/raw/ category "
                                            f"({', '.join(sorted(category_keys))}).", did, e.row, "dataset_category"))
        if not e.patterns:
            issues.append(_issue("WARNING", "raw_path is empty - no files can be linked to this dataset.",
                                 did, e.row, "raw_path"))
        for pattern in e.patterns:
            top = normalise_pattern(pattern).split("/")[0]
            if category and top and top != category.lower():
                issues.append(_issue("WARNING", f"raw_path '{pattern}' is outside the '{category}' folder.",
                                     did, e.row, "raw_path"))
        incomplete = [f for f in REQUIRED_METADATA if is_unknown(e.get(f))]
        if incomplete:
            issues.append(_issue("WARNING", f"Incomplete metadata (blank or VERIFY): {', '.join(incomplete)}. "
                                            "Fill these from the source documentation - never guess.",
                                 did, e.row, ",".join(incomplete)))
        status = e.get("processing_status").lower()
        if status and status not in VALID_STATUSES:
            issues.append(_issue("WARNING", f"processing_status '{status}' is not one of {sorted(VALID_STATUSES)}.",
                                 did, e.row, "processing_status"))
    return issues


def check_catalog(raw_dir: Path, files: list[Path], category_keys: set[str],
                  path: Path = DEFAULT_CATALOG) -> dict[str, Any]:
    """Validate the catalog and link raw files to datasets."""
    entries, issues, usable = load_catalog(path)
    issues += _validate_entries(entries, category_keys)
    rel_paths = {f.relative_to(raw_dir).as_posix(): f for f in files}
    file_to_ids: dict[str, list[str]] = {rel: [] for rel in rel_paths}
    datasets = []
    for e in entries:
        matched = sorted(rel for rel in rel_paths if any(path_matches(p, rel) for p in e.patterns)) if usable else []
        for rel in matched:
            if e.dataset_id and e.dataset_id not in file_to_ids[rel]:
                file_to_ids[rel].append(e.dataset_id)
        if usable and e.patterns and not matched:
            issues.append(_issue("WARNING", f"raw_path {e.patterns} matches no files in data/raw/ "
                                            "(not downloaded yet, moved, or a typo?).", e.dataset_id, e.row, "raw_path"))
        datasets.append({
            "dataset_id": e.dataset_id, "row": e.row, "dataset_name": e.get("dataset_name"),
            "dataset_category": e.get("dataset_category"), "raw_path": e.patterns,
            "expected_columns": e.expected_columns, "files": matched, "file_count": len(matched),
            "incomplete_metadata": [f for f in REQUIRED_METADATA if is_unknown(e.get(f))],
            "processing_status": e.get("processing_status"),
        })

    unregistered, unregistered_docs = [], []
    for rel, f in rel_paths.items():
        ids = file_to_ids[rel]
        if len(ids) > 1:
            issues.append(_issue("WARNING", f"File belongs to several datasets: {ids}. Narrow the raw_path patterns.",
                                 path=rel))
        if ids:
            continue
        kind = detect_kind(f)
        if kind == "sidecar":
            primary = find_primary_for_sidecar(f)
            if primary is not None and file_to_ids.get(primary.relative_to(raw_dir).as_posix()):
                file_to_ids[rel] = list(file_to_ids[primary.relative_to(raw_dir).as_posix()])
                continue
        if kind == "documentation":
            unregistered_docs.append(rel)
        else:
            unregistered.append(rel)
    if unregistered:
        issues.append(_issue("WARNING", f"{len(unregistered)} data file(s) are not registered in the catalog "
                                        "(add a row with a raw_path that covers them)."))
    for rel in unregistered:
        issues.append(_issue("WARNING", "File is not registered in the dataset catalog.", path=rel))
    for rel in unregistered_docs:
        issues.append(_issue("INFO", "Documentation file not covered by any catalog raw_path.", path=rel))
    return {
        "catalog_path": str(path), "exists": path.exists(), "usable": usable,
        "entry_count": len(entries), "datasets": datasets, "issues": issues,
        "file_to_datasets": file_to_ids, "unregistered_files": sorted(unregistered),
        "unregistered_documentation": sorted(unregistered_docs),
        "registered_files": sum(1 for ids in file_to_ids.values() if ids),
    }
