"""Inspect every dataset under data/raw/ and write a report to docs/datasets/reports/.

Usage (PowerShell, from the project root, venv activated):
    python scripts/inspect_datasets.py
    python scripts/inspect_datasets.py --category traffic
    python scripts/inspect_datasets.py --raw-dir D:/some/other/raw --no-save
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

from src.data.inspection import run_inspection  # noqa: E402
from src.data.reporting import (print_inspection_summary, render_inspection_markdown,  # noqa: E402
                                save_report)
from src.utils.config import get_settings  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inspect raw datasets (read-only) and generate a report.")
    p.add_argument("--raw-dir", type=Path, default=None, help="Raw-data folder (default: data/raw)")
    p.add_argument("--category", default=None, help="Only inspect one category folder, e.g. 'traffic'")
    p.add_argument("--no-save", action="store_true", help="Print the summary only, do not write report files")
    p.add_argument("--quiet", action="store_true", help="Hide the progress bar")
    p.add_argument("--sample-collections", type=int, metavar="N", default=None,
                   help="Inspect only N evenly spaced files per large collection (skipped files are listed). "
                        "Default: inspect every file.")
    p.add_argument("--catalog", type=Path, default=None, help="Dataset catalog CSV (default: docs/datasets/DATASET_CATALOG.csv)")
    p.add_argument("--overrides", type=Path, default=None, help="Read-override YAML (default: configs/read_overrides.yaml)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sample_collections is not None and args.sample_collections < 1:
        print("--sample-collections must be >= 1")
        return 2
    report = run_inspection(args.raw_dir, args.category, progress=not args.quiet,
                            collection_sample=args.sample_collections, catalog_path=args.catalog,
                            overrides_path=args.overrides)
    paths = None
    if not args.no_save:
        markdown = render_inspection_markdown(report, get_settings()["inspection"]["max_columns_in_markdown"])
        paths = save_report(report, markdown, "inspection")
    print_inspection_summary(report, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
