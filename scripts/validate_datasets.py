"""Validate every dataset under data/raw/ (read-only) and write a validation report.

Usage (PowerShell, from the project root, venv activated):
    python scripts/validate_datasets.py
    python scripts/validate_datasets.py --category air_quality
    python scripts/validate_datasets.py --strict      # exit code 1 if any ERROR is found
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

from src.data.reporting import (print_validation_summary, render_validation_markdown,  # noqa: E402
                                save_report)
from src.data.validators.validator import run_validation  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate raw datasets (read-only) and generate a report.")
    p.add_argument("--raw-dir", type=Path, default=None, help="Raw-data folder (default: data/raw)")
    p.add_argument("--category", default=None, help="Only validate one category folder, e.g. 'weather'")
    p.add_argument("--strict", action="store_true", help="Return exit code 1 if any file has an ERROR")
    p.add_argument("--no-save", action="store_true", help="Print the summary only, do not write report files")
    p.add_argument("--quiet", action="store_true", help="Hide the progress bar")
    p.add_argument("--sample-collections", type=int, metavar="N", default=None,
                   help="Validate only N evenly spaced files per large collection (skipped files are listed). "
                        "Default: validate every file.")
    p.add_argument("--overrides", type=Path, default=None, help="Read-override YAML (default: configs/read_overrides.yaml)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sample_collections is not None and args.sample_collections < 1:
        print("--sample-collections must be >= 1")
        return 2
    report = run_validation(args.raw_dir, args.category, progress=not args.quiet,
                            collection_sample=args.sample_collections, overrides_path=args.overrides)
    paths = None if args.no_save else save_report(report, render_validation_markdown(report), "validation")
    print_validation_summary(report, paths)
    if args.strict and any(r["status"] == "ERROR" for r in report["records"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
