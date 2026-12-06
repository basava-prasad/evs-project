"""Fetch live TomTom traffic flow for the mapped Bengaluru roads (small, rate-limited batch).

    python main.py live-traffic                 # 15 query points, one per mapped road/junction
    python main.py live-traffic --dry-run       # show the query points only; no API key, no network
    python main.py live-traffic --limit 12 --max-requests 30 --min-interval 0.5
    python main.py live-traffic collect [--once | --count N | --hours H]   # scheduled, append-only history
    python main.py live-traffic build-history                              # ML-ready table

Needs TOMTOM_API_KEY in the environment or in .env.local (never printed, never written to disk).
Writes data/interim/live_traffic/tomtom_flow_<UTC timestamp>.csv. Raw datasets and the mapping are untouched.
Exit codes: 0 all points fetched, 1 some points failed, 2 configuration / key problem.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.live_traffic.collector import run_batch as run  # noqa: F401  (kept importable from here)
from src.data.live_traffic.sample_points import load_points
from src.data.live_traffic.tomtom import (TomTomAuthError, TomTomBudgetExceeded, TomTomConfigError, TomTomError,
                                          TomTomFlowClient, TomTomRateLimitError, load_api_key, redact)
from src.utils.paths import INTERIM_DIR

OUT_DIR = INTERIM_DIR / "live_traffic"
SHOW = ["location", "kind", "current_speed_kmph", "free_flow_speed_kmph", "congestion_index", "congestion_level",
        "current_travel_time_s", "free_flow_travel_time_s", "confidence", "status"]


def fetch_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="main.py live-traffic", description=__doc__.split("\n\n")[0])
    ap.add_argument("--limit", type=int, default=15, help="number of query points (10-20, default 15)")
    ap.add_argument("--dry-run", action="store_true", help="list the query points; make no API calls and need no key")
    ap.add_argument("--max-requests", type=int, default=40, help="hard cap on HTTP requests incl. retries (default 40)")
    ap.add_argument("--min-interval", type=float, default=0.25, help="seconds between requests (default 0.25 = 4/s)")
    ap.add_argument("--zoom", type=int, default=10, help="TomTom zoom level 0-22 (default 10)")
    ap.add_argument("--out", type=Path, default=None, help="output CSV (default data/interim/live_traffic/...)")
    a = ap.parse_args(argv)
    if not 10 <= a.limit <= 20:
        print("--limit must be between 10 and 20 (this is a small test batch).")
        return 2

    points = load_points(max_points=a.limit)
    print(f"Query points: {len(points)} (one per mapped location that has road geometry)")
    if points.empty:
        print("No query points: run the mapping scripts first (data/interim/traffic_osm_road_mapping.csv).")
        return 2
    if a.dry_run:
        print(points[["location", "kind", "highway", "osm_name", "lat", "lon"]].to_string(index=False))
        return 0

    key = load_api_key()
    try:
        client = TomTomFlowClient(key, zoom=a.zoom, min_interval=a.min_interval, max_requests=a.max_requests)
    except TomTomConfigError as exc:
        print(f"Cannot call TomTom: {exc}")
        return 2

    print("Fetching live flow (key not shown) ...")
    df, code = run(points, client, key)
    ok = int((df.status == "ok").sum())
    out = a.out or OUT_DIR / f"tomtom_flow_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"\n{ok}/{len(points)} points fetched, {client.requests_sent} HTTP request(s) sent -> {out}")
    if ok:
        print(df[df.status == "ok"][SHOW].to_string(index=False))
    return code


def collect_main(argv: list[str]) -> int:
    from src.data.live_traffic import history as H
    from src.data.live_traffic.collector import EXIT_CONFIG, collect_loop

    ap = argparse.ArgumentParser(prog="main.py live-traffic collect",
                                 description="Collect readings for the 15 locations on a schedule and append them to data/live_traffic/.")
    ap.add_argument("--once", action="store_true", help="one cycle, then exit (use with Windows Task Scheduler)")
    ap.add_argument("--interval-min", type=float, default=40.0,
                    help="minutes between cycles (default 40: 15 points x 36/day ~ 16k requests/month, inside a 20k monthly quota)")
    ap.add_argument("--count", type=int, default=None, help="stop after N cycles")
    ap.add_argument("--hours", type=float, default=None, help="stop after about this many hours")
    ap.add_argument("--monthly-cap", type=int, default=18000,
                    help="stop fetching when this many requests were counted in the current UTC month (default 18000, a margin under a 20k quota)")
    ap.add_argument("--max-requests", type=int, default=45, help="hard cap on HTTP requests per cycle incl. retries (default 45)")
    ap.add_argument("--min-interval", type=float, default=0.25, help="seconds between requests (default 0.25)")
    ap.add_argument("--zoom", type=int, default=10)
    ap.add_argument("--refresh-points", action="store_true", help="rebuild query_points.csv from the mapping (changes the location set!)")
    a = ap.parse_args(argv)
    if a.interval_min <= 0:
        print("--interval-min must be positive.")
        return EXIT_CONFIG

    root = H.live_root()
    key = load_api_key()
    if not key:
        print("Cannot call TomTom: TOMTOM_API_KEY is not set. Add it to .env.local (see .env.example) or the environment.")
        return EXIT_CONFIG
    registry = H.freeze_points(root=root, refresh=a.refresh_points)
    print(f"Collecting {len(registry)} locations -> {root} (append-only). Key not shown.")

    def make_client(cap: int) -> TomTomFlowClient:
        return TomTomFlowClient(key, zoom=a.zoom, min_interval=a.min_interval, max_requests=cap)

    return collect_loop(registry, make_client, key, root, interval_s=a.interval_min * 60,
                        count=1 if a.once else a.count, duration_s=None if a.hours is None else a.hours * 3600,
                        monthly_cap=a.monthly_cap, per_cycle_cap=a.max_requests)


def history_main(argv: list[str]) -> int:
    import json

    from src.data.live_traffic import history as H

    ap = argparse.ArgumentParser(prog="main.py live-traffic build-history",
                                 description="Consolidate all stored run files into data/processed/traffic_history/tomtom_flow_history.parquet.")
    ap.parse_args(argv)
    try:
        df, summary = H.build_history()
    except FileNotFoundError as exc:
        print(exc)
        return 2
    print(json.dumps(summary, indent=2))
    print(f"\nrequests counted this UTC month: {H.requests_this_month()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """`live-traffic` (one-off fetch) | `live-traffic collect` | `live-traffic build-history`."""
    argv = list(argv or [])
    if argv and argv[0] == "collect":
        return collect_main(argv[1:])
    if argv and argv[0] == "build-history":
        return history_main(argv[1:])
    if argv and argv[0] == "fetch":
        argv = argv[1:]
    return fetch_main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
