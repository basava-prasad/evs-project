"""Record and verify SHA-256 checksums of every file in data/raw/.

Usage (PowerShell, from the project root, venv activated):
    python scripts/raw_checksums.py record              # add new files to the manifest
    python scripts/raw_checksums.py verify              # full re-hash; exit code 1 if files changed / are missing
    python scripts/raw_checksums.py verify --quick      # trust unchanged size + modification time (fast)
    python scripts/raw_checksums.py record --update-changed   # deliberately accept modified files
    python scripts/raw_checksums.py record --prune-missing    # drop entries of deleted files

The manifest is docs/datasets/raw_checksums.csv. It is safe (and recommended)
to commit it to Git: it contains only paths, sizes and hashes.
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

from src.data import checksums  # noqa: E402
from src.data.reporting import save_report  # noqa: E402
from src.utils.config import get_settings  # noqa: E402, F401  (loads .env)
from src.utils.formatting import md_table  # noqa: E402
from src.utils.paths import get_raw_dir  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SHA-256 integrity manifest for data/raw/.")
    p.add_argument("action", choices=["record", "verify"], help="record new files, or verify against the manifest")
    p.add_argument("--raw-dir", type=Path, default=None, help="Raw-data folder (default: data/raw)")
    p.add_argument("--manifest", type=Path, default=None, help="Manifest CSV (default: docs/datasets/raw_checksums.csv)")
    p.add_argument("--quick", action="store_true", help="verify: skip hashing files with unchanged size and mtime")
    p.add_argument("--update-changed", action="store_true", help="record: replace checksums of modified files")
    p.add_argument("--prune-missing", action="store_true", help="record: remove entries of files that no longer exist")
    p.add_argument("--no-save", action="store_true", help="verify: do not write a report file")
    p.add_argument("--quiet", action="store_true", help="Hide the progress bar")
    return p


def _markdown(result: dict) -> str:
    lines = ["# EcoRoute AI - Raw Data Checksum Verification", "",
             f"- Raw data directory: `{result['raw_dir']}`", f"- Manifest: `{result['manifest']}`",
             f"- Mode: {result['mode']}", f"- Result: **{'OK' if result['ok'] else 'CHANGES DETECTED'}**", "",
             md_table(["Unchanged", "Changed", "Missing", "New (unrecorded)", "Duplicate groups"],
                      [[result["summary"][k] for k in ("unchanged", "changed", "missing", "new", "duplicates")]]), ""]
    for title, key in (("Changed files", "changed"), ("Missing files", "missing"), ("New files", "new")):
        if result[key]:
            lines += [f"## {title}", "", md_table(["Path", "Size", "SHA-256"],
                                                  [[e["relative_path"], e["size_bytes"], e["sha256"]] for e in result[key]]), ""]
    if result["duplicates"]:
        lines += ["## Byte-identical duplicates", ""] + [f"- {g}" for g in result["duplicates"]] + [""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = (args.raw_dir or get_raw_dir()).resolve()
    manifest = args.manifest or checksums.DEFAULT_MANIFEST
    try:
        if args.action == "record":
            result = checksums.record(raw_dir, manifest, args.update_changed, args.prune_missing, not args.quiet)
        else:
            if not manifest.exists():
                print(f"No manifest at {manifest}. Run `python main.py checksums record` first.")
                return 1
            result = checksums.compare(raw_dir, manifest, quick=args.quick, progress=not args.quiet)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    s = result["summary"]
    print(f"\n=== Raw data checksums ({args.action}) ===")
    print(f"Manifest : {manifest}")
    print(f"Unchanged: {s['unchanged']}  Changed: {s['changed']}  Missing: {s['missing']}  "
          f"New: {s['new']}  Duplicate groups: {s['duplicates']}")
    for e in result["changed"]:
        print(f"  CHANGED  {e['relative_path']}")
    for e in result["missing"]:
        print(f"  MISSING  {e['relative_path']}")
    for e in result["new"]:
        print(f"  {'ADDED   ' if args.action == 'record' else 'NEW     '} {e['relative_path']}")
    for g in result["duplicates"]:
        print(f"  DUPLICATE {g}")
    if args.action == "record":
        r = result["recorded"]
        print(f"Recorded : +{r['added']} added, {r['updated']} updated, {r['pruned']} pruned; "
              f"{r['total_entries']} entries in manifest")
        if result["changed"] and not args.update_changed:
            print("NOTE: changed files kept their ORIGINAL checksum. Use --update-changed only if the change was intended.")
        return 0
    if not args.no_save:
        paths = save_report(result, _markdown(result), "checksum_verification")
        print(f"Report   : {paths['latest_markdown']}")
    print("Result   :", "OK - raw files unchanged" if result["ok"] else "CHANGES DETECTED")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
