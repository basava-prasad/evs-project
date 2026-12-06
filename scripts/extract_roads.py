"""Extract every highway-tagged OSM way from a PBF into chunked GeoParquet.

Usage (PowerShell, from the project root, venv activated):
    python main.py extract-roads
    python main.py extract-roads --overwrite
    python main.py extract-roads --source data/raw/road_network/india-latest.osm.pbf \
        --out-dir data/interim/road_network/osm_highways --chunk-rows 250000

The source PBF is only read. Output: <out-dir>/part-NNNNN.parquet + _manifest.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.data.preprocessing.road_extraction import (DEFAULT_OUT_DIR, ExtractionConfig,  # noqa: E402
                                                    ExtractionError, extract_roads)
from src.utils.formatting import human_size  # noqa: E402
from src.utils.paths import get_raw_dir  # noqa: E402

DEFAULT_SOURCE = get_raw_dir() / "road_network" / "india-latest.osm.pbf"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Extract highway-tagged OSM ways from a PBF to chunked GeoParquet.")
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help=f"Source PBF (default: {DEFAULT_SOURCE})")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help=f"Output folder (default: {DEFAULT_OUT_DIR})")
    p.add_argument("--chunk-rows", type=int, default=100_000, help="Ways per GeoParquet part file (default 100000; ~260 MB RAM per chunk)")
    p.add_argument("--promote-min-coverage", type=float, default=1.0, metavar="PCT",
                   help="Tag keys present on >= PCT%% of highway ways get their own column (default 1.0). "
                        "All tags are always kept in the 'tags' map column.")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing output folder")
    p.add_argument("--max-ways", type=int, default=None, help="Debug: stop after N ways (manifest marks it partial)")
    p.add_argument("--estimate", action="store_true",
                   help="Dry run: print runtime / memory / disk requirements and exit without extracting")
    p.add_argument("--quiet", action="store_true", help="Hide the progress bar")
    return p


def print_estimate(args) -> int:
    from src.data.preprocessing.road_extraction import estimate_extraction

    measured = MEASURED if MEASURED.get("us_per_way") else None
    try:
        e = estimate_extraction(args.source, args.chunk_rows, args.out_dir, measured)
    except ExtractionError as exc:
        print(f"ERROR: {exc}")
        return 1
    gib = 2**30
    print(f"Highway ways to extract     : {e['highway_ways']:,} (node refs {e['node_refs']:,}; nodes indexed {e['nodes']:,})")
    print(f"Temp disk (node index)      : {e['temp_disk_bytes_node_index'] / gib:.1f} GiB in the system temp folder "
          f"({e['temp_dir_free_bytes'] / gib:.0f} GiB free); freed automatically when the process ends")
    print(f"RAM, private (peak)         : ~{e['ram_bytes_peak_private'] / 2**20:.0f} MiB at chunk_rows={args.chunk_rows:,} "
          f"(measured 1.0-1.35 GB at 100,000, flat across chunks)")
    print(f"RAM, mapped node index      : up to {e['ram_bytes_mapped_index_max'] / gib:.1f} GiB of file-backed pages in the "
          f"working set; evictable, not committed memory")
    if "runtime_seconds" in e:
        print(f"Runtime (measured basis)    : ~{e['runtime_seconds'] / 60:.0f} min")
        print(f"Output size (measured basis): ~{e['output_bytes'] / gib:.1f} GiB")
    else:
        print("Runtime / output size       : no benchmark constants recorded yet")
    return 0


# Benchmark constants, filled from the measured run documented in docs/datasets/ROAD_NETWORK_OSM.md.
MEASURED: dict = {
    # Measured 2026-11-11 on this machine (12 logical CPUs, 15.6 GB RAM) with a 600,000-way run of the real India PBF:
    "us_per_way": 262.0,            # (13:05:51 - 13:03:40) / 500,000 ways after the first chunk, geometry complete
    "index_mnodes_per_s": 5.7,      # node-location index build, conservative (measured 5.66-7.5 M nodes/s)
    "out_bytes_per_way": 344.0,     # 196.8 MB / 600,000 ways, zstd GeoParquet
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.estimate:
        return print_estimate(args)
    cfg = ExtractionConfig(source=args.source, out_dir=args.out_dir, chunk_rows=args.chunk_rows,
                           promote_min_coverage_pct=args.promote_min_coverage, overwrite=args.overwrite,
                           progress=not args.quiet, max_ways=args.max_ways)
    try:
        m = extract_roads(cfg)
    except ExtractionError as exc:
        print(f"ERROR: {exc}")
        return 1
    c = m["counts"]
    print(f"\nExtraction {m['extraction_id']} {'complete' if m['complete'] else 'PARTIAL (--max-ways)'} "
          f"in {m['elapsed_seconds']:,.0f} s")
    print(f"  ways written      : {c['ways_written']:,}")
    print(f"  geometry status   : {c['geometry_status']}")
    print(f"  highway classes   : {len(c['highway_classes'])}")
    print(f"  output            : {args.out_dir} ({len(m['parts'])} parts, {human_size(m['total_output_bytes'])})")
    print(f"  peak private mem  : {m['processing']['peak_private_mb']} MB   "
          f"(peak working set incl. mapped node index: {m['processing']['peak_working_set_mb']} MB)")
    print(f"  manifest          : {Path(args.out_dir) / '_manifest.json'}")
    print("  top classes       : " + json.dumps(dict(list(c["highway_classes"].items())[:10])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
