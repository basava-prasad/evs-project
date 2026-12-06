"""Check docs/datasets/DATASET_CATALOG.csv against the files in data/raw/ (read-only).

Reports duplicate / missing dataset IDs, incomplete provenance metadata,
raw_path patterns that match nothing, and raw files not registered in the catalog.

Usage:
    python scripts/check_catalog.py
    python scripts/check_catalog.py --strict     # exit code 1 on any catalog ERROR
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.data.catalog import DEFAULT_CATALOG, check_catalog  # noqa: E402
from src.data.loaders.formats import discover_files  # noqa: E402
from src.data.registry import load_categories  # noqa: E402
from src.utils.paths import get_raw_dir  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check the dataset catalog against data/raw/.")
    p.add_argument("--raw-dir", type=Path, default=None)
    p.add_argument("--catalog", type=Path, default=None)
    p.add_argument("--strict", action="store_true", help="Exit code 1 if any ERROR is found")
    args = p.parse_args(argv)
    raw_dir = (args.raw_dir or get_raw_dir()).resolve()
    report = check_catalog(raw_dir, discover_files(raw_dir), set(load_categories()), args.catalog or DEFAULT_CATALOG)
    print("\n=== EcoRoute AI - dataset catalog check ===")
    print(f"Catalog : {report['catalog_path']} ({'found' if report['exists'] else 'NOT FOUND'})")
    print(f"Entries : {report['entry_count']}   registered files: {report['registered_files']}   "
          f"unregistered data files: {len(report['unregistered_files'])}")
    for d in report["datasets"]:
        print(f"  {d['dataset_id'] or '(no id)':<10} {d['file_count']:>5} file(s)  {d['dataset_name']}")
    for i in report["issues"]:
        if i["severity"] in ("ERROR", "WARNING"):
            where = i.get("dataset_id") or i.get("path") or ""
            print(f"  [{i['severity']:<7}] {where}: {i['message']}")
    errors = sum(i["severity"] == "ERROR" for i in report["issues"])
    return 1 if args.strict and errors else 0


if __name__ == "__main__":
    sys.exit(main())
