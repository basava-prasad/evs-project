"""VED fuel / EV-energy pipeline.

    python main.py ved ingest            # 54 weekly CSVs + 2 static workbooks -> typed Parquet + audit JSON
    python main.py ved process           # clean, 1 Hz, acceleration, 10 s windows, vehicle specs -> processed Parquet
    python main.py ved train             # baselines + RF / HistGB / XGBoost under 3 leakage-safe splits -> models + metrics
    python main.py ved report            # render docs/ml/VED_FUEL_ENERGY_REPORT.md from the saved JSON (no numbers typed by hand)
    python main.py ved all               # everything above in order

Raw files in data/raw/fuel_consumption/VED/ are only read. Re-running is deterministic (fixed seed).
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="main.py ved", description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["ingest", "process", "train", "report", "all"])
    ap.add_argument("--limit-weeks", type=int, default=None, help="only the first N weekly files (quick smoke run)")
    ap.add_argument("--force", action="store_true", help="re-write interim Parquet files that already exist")
    ap.add_argument("--tasks", nargs="*", default=None, help="subset of: fuel_maf fuel_measured ev_power")
    ap.add_argument("--schemes", nargs="*", default=None, help="subset of: vehicle chrono vehicle_chrono")
    a = ap.parse_args(argv)

    from src.features import ved_pipeline as P
    from src.models import ved_models as M
    from src.models import ved_report as R

    stages = ["ingest", "process", "train", "report"] if a.stage == "all" else [a.stage]
    if "ingest" in stages:
        r = P.ingest_stage(limit=a.limit_weeks, force=a.force)
        print(f"ingest: {r['files'] and len(r['files'])} files, {sum(f['rows'] for f in r['files']):,} samples, "
              f"{len(r['vehicles'])} vehicles -> {P.AUDIT_PATH}")
    if "process" in stages:
        s = P.process_stage(limit=a.limit_weeks)
        print(f"process: {s['raw_samples']:,} samples -> {s['windows']:,} windows ({s['seconds']} s) -> {P.WINDOWS_PATH}")
    if "train" in stages:
        win = pd.read_parquet(P.WINDOWS_PATH)
        res = M.run_all(win, tasks=a.tasks, schemes=a.schemes or M.SCHEMES)
        M.save_metrics(res, R.METRICS_PATH)
        print(f"train: metrics -> {R.METRICS_PATH}; models -> {M.MODEL_DIR}")
    if "report" in stages:
        path = R.write_report()
        print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
