"""Prepare the traffic datasets for ML: validate -> clean -> features -> target -> select -> time-based split.

    python main.py prepare-ml                      # Kaggle + live
    python main.py prepare-ml --dataset kaggle
    python main.py prepare-ml --dataset live       # safe to re-run any time; reads the append-only store read-only
    python main.py prepare-ml --refreeze-live      # recompute the live split cutoffs (earlier test results become invalid)

Writes only derived files (data/processed/...) and docs/datasets/reports/traffic_ml_audit_latest.{md,json}.
No model is trained. Exit code 0 = prepared (or live data not yet sufficient), 1 = schema validation failed.
"""
from __future__ import annotations

import argparse
import json
import sys

from src.features import traffic_audit as A
from src.features import traffic_pipeline as P
from src.features.traffic_pipeline import _jsonable
from src.utils.paths import REPORTS_DIR


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="main.py prepare-ml", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", choices=["kaggle", "live", "all"], default="all")
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--gap-days", type=int, default=0, help="purge gap between Kaggle splits (days)")
    ap.add_argument("--min-days", type=float, default=14.0, help="days of live data required before a split is frozen")
    ap.add_argument("--min-cycles", type=int, default=20, help="collection cycles required before a split is frozen")
    ap.add_argument("--refreeze-live", action="store_true", help="recompute live split cutoffs instead of reusing the frozen ones")
    ap.add_argument("--no-report", action="store_true", help="do not write the Markdown/JSON report")
    a = ap.parse_args(argv)

    kag = live = signals = None
    code = 0
    if a.dataset in ("kaggle", "all"):
        kag = P.prepare_kaggle(train_frac=a.train_frac, val_frac=a.val_frac, gap_days=a.gap_days)
        print(f"Kaggle: {kag['status']}  (validation: {kag['validation']['errors']} errors, {kag['validation']['warnings']} warnings)")
        if kag["status"] == "ready":
            import pandas as pd
            signals = A.audit_kaggle_signals(pd.read_parquet(P.KAGGLE_CLEAN))
            f = kag["features"]
            print(f"  target: {kag['target']} | forecast features: {f['forecast_selected']} | nowcast extras: {f['nowcast_extra_selected']}")
            for k, d in kag["split"]["summary"].items():
                print(f"  {k:5s} {d['rows']:5d} rows  {d['start'][:10]} -> {d['end'][:10]}")
            for n, d in kag["reference_baselines"].items():
                print(f"  baseline {n}: val R2 {d['val']['r2']}  test R2 {d['test']['r2']}")
        else:
            code = 1
    if a.dataset in ("live", "all"):
        live = P.prepare_live(min_days=a.min_days, min_cycles=a.min_cycles, train_frac=a.train_frac, val_frac=a.val_frac,
                              refreeze=a.refreeze_live)
        d = live.get("data", {})
        print(f"Live: {live['status']}" + (f"  ({d.get('readings')} readings, {d.get('cycles')} cycles, {d.get('span_days')} days)" if d else ""))
        if live.get("status_detail"):
            print("  " + live["status_detail"])
        if live.get("files_quarantined"):
            print(f"  quarantined run files: {live['files_quarantined']}")
        if live.get("status") == "ready":
            for k, s in live["split"]["summary"].items():
                print(f"  {k:5s} {s['rows']:5d} rows  {s['start'][:16]} -> {s['end'][:16]}")
    if not a.no_report:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "traffic_ml_audit_latest.md").write_text(A.render_report(kag, live, signals), encoding="utf-8")
        (REPORTS_DIR / "traffic_ml_audit_latest.json").write_text(json.dumps({"kaggle": kag, "live": live, "signals": signals}, indent=2, default=_jsonable), encoding="utf-8")
        print(f"Report: {REPORTS_DIR / 'traffic_ml_audit_latest.md'}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
