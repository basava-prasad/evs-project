"""Append-only storage and historical-dataset builder for live traffic readings.

Layout (root = data/live_traffic, override with ECOROUTE_LIVE_TRAFFIC_DIR; Git-ignored; not under data/raw, so
the dataset inspectors never treat these files as manually pasted raw data):

    <root>/query_points.csv                      frozen location registry (same 15 points for every run)
    <root>/tomtom_flow/date=YYYY-MM-DD/run_<UTC>_<id>.parquet   ONE immutable file per collection run
    <root>/state.json                            request counters (per UTC month) for the quota guard
    <root>/collector.lock                        prevents two collectors running at once

Rules that make it safe for ML history
- A run is written to a temp file and moved into place with ``os.rename`` (fails if the target exists), so an
  existing file is never overwritten and a half-written file is never visible.
- Failed readings are stored too (status != ok) so gaps are visible rather than silently missing.
- The consolidated, analysis-ready dataset is *derived*: ``build_history`` reads every run file (never modifies
  them) and writes ``data/processed/traffic_history/tomtom_flow_history.parquet`` (atomically replaced; safe to
  regenerate because the run files are the source of truth).
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from src.utils.paths import DATA_DIR, PROCESSED_DIR

SCHEMA_VERSION = 1
IST = ZoneInfo("Asia/Kolkata")
RUN_COLUMNS = [
    "schema_version", "run_id", "collected_at_utc", "fetched_at_utc", "location_id", "location", "area", "kind",
    "osm_way_id", "osm_name", "highway", "lat", "lon", "status", "error",
    "current_speed_kmph", "free_flow_speed_kmph", "current_travel_time_s", "free_flow_travel_time_s",
    "confidence", "road_closure", "frc", "segment_points", "congestion_index", "speed_ratio", "delay_s", "congestion_level",
]
HISTORY_DIR = PROCESSED_DIR / "traffic_history"
HISTORY_FILE = HISTORY_DIR / "tomtom_flow_history.parquet"
LOCK_STALE_S = 3600.0


def live_root() -> Path:
    v = os.getenv("ECOROUTE_LIVE_TRAFFIC_DIR", "").strip()
    return Path(v) if v else DATA_DIR / "live_traffic"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- location registry
def freeze_points(points: pd.DataFrame | None = None, root: Path | None = None, refresh: bool = False) -> pd.DataFrame:
    """Return the fixed query points, creating ``query_points.csv`` on first use (or when ``refresh``).

    Keeping the registry frozen guarantees every run measures the same places, so readings are comparable over time.
    """
    root = root or live_root()
    path = root / "query_points.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    if points is None:
        from src.data.live_traffic.sample_points import load_points
        points = load_points(max_points=20)
    reg = points.copy()
    reg.insert(0, "location_id", [slug(x) for x in reg.location])
    if reg.location_id.duplicated().any():
        raise ValueError("location ids are not unique")
    root.mkdir(parents=True, exist_ok=True)
    reg.to_csv(path, index=False, encoding="utf-8")
    return reg


# --------------------------------------------------------------------------- append-only run files
def to_run_frame(results: pd.DataFrame, registry: pd.DataFrame, run_id: str, collected_at: datetime) -> pd.DataFrame:
    """Normalise ``scripts.tomtom_traffic.run`` output into the stored schema."""
    df = results.drop(columns=["location_id"], errors="ignore").merge(registry[["location", "location_id"]], on="location", how="left")
    df["schema_version"] = SCHEMA_VERSION
    df["run_id"] = run_id
    df["collected_at_utc"] = collected_at.isoformat(timespec="seconds")
    df["fetched_at_utc"] = df["fetched_at"] if "fetched_at" in df.columns else None
    df["fetched_at_utc"] = df["fetched_at_utc"].where(df["fetched_at_utc"].notna(), collected_at.isoformat(timespec="seconds"))
    for c in RUN_COLUMNS:
        if c not in df.columns:
            df[c] = None
    return df[RUN_COLUMNS]


def write_run(df: pd.DataFrame, run_id: str, collected_at: datetime, root: Path | None = None) -> Path:
    """Store one run as a new immutable parquet file. Raises FileExistsError rather than overwrite."""
    root = root or live_root()
    folder = root / "tomtom_flow" / f"date={collected_at:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"run_{collected_at:%Y%m%dT%H%M%SZ}_{run_id}.parquet"
    if final.exists():
        raise FileExistsError(f"refusing to overwrite {final}")
    tmp = final.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.rename(tmp, final)          # on Windows and POSIX alike this fails if `final` appeared meanwhile
    return final


def run_files(root: Path | None = None) -> list[Path]:
    return sorted(((root or live_root()) / "tomtom_flow").glob("date=*/run_*.parquet"))


def new_run_id() -> str:
    return uuid.uuid4().hex[:8]


# --------------------------------------------------------------------------- quota guard + lock
def _state_path(root: Path) -> Path:
    return root / "state.json"


def requests_this_month(root: Path | None = None, now: datetime | None = None) -> int:
    root, now = root or live_root(), now or utc_now()
    try:
        return int(json.loads(_state_path(root).read_text(encoding="utf-8")).get("requests", {}).get(f"{now:%Y-%m}", 0))
    except (OSError, ValueError):
        return 0


def add_requests(n: int, root: Path | None = None, now: datetime | None = None) -> int:
    root, now = root or live_root(), now or utc_now()
    root.mkdir(parents=True, exist_ok=True)
    p = _state_path(root)
    try:
        state = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    month = f"{now:%Y-%m}"
    state.setdefault("requests", {})[month] = int(state.get("requests", {}).get(month, 0)) + int(n)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, p)             # small counter file: replacing it is fine (data files are never replaced)
    return state["requests"][month]


class CollectorLock:
    """Exclusive lock file so two collectors (e.g. an overlapping scheduled task) never run together."""

    def __init__(self, root: Path | None = None, stale_s: float = LOCK_STALE_S) -> None:
        self.path = (root or live_root()) / "collector.lock"
        self.stale_s = stale_s
        self.held = False

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"pid={os.getpid()} at={utc_now().isoformat(timespec='seconds')}".encode())
                os.close(fd)
                self.held = True
                return True
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale_s:
                        self.path.unlink()          # abandoned by a crashed run
                        continue
                except OSError:
                    pass
                return False
        return False

    def release(self) -> None:
        if self.held:
            try:
                self.path.unlink()
            except OSError:
                pass
            self.held = False

    def touch(self) -> None:
        if self.held:
            os.utime(self.path, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


# --------------------------------------------------------------------------- historical dataset
def build_history(root: Path | None = None, out: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Consolidate every run file into one analysis-ready table. Source files are only read."""
    root = root or live_root()
    if out is None:   # default store -> data/processed/traffic_history; a custom store keeps its history beside it
        out = HISTORY_FILE if root == DATA_DIR / "live_traffic" else root / "history" / "tomtom_flow_history.parquet"
    files = run_files(root)
    if not files:
        raise FileNotFoundError(f"no run files under {root / 'tomtom_flow'}; collect some readings first")
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    n_all = len(raw)
    ok = raw[raw.status == "ok"].copy()
    ok["fetched_at_utc"] = pd.to_datetime(ok["fetched_at_utc"], utc=True)
    ok["collected_at_utc"] = pd.to_datetime(ok["collected_at_utc"], utc=True)
    before = len(ok)
    ok = ok.drop_duplicates(["location_id", "fetched_at_utc"], keep="first").sort_values(["fetched_at_utc", "location_id"])
    ts = ok["fetched_at_utc"].dt.tz_convert(IST)
    ok["local_time_ist"] = ts.dt.tz_localize(None)
    ok["date_ist"] = ts.dt.date.astype(str)
    ok["hour_ist"] = ts.dt.hour
    ok["minute_of_day_ist"] = ts.dt.hour * 60 + ts.dt.minute
    ok["day_of_week"] = ts.dt.dayofweek                 # 0 = Monday
    ok["is_weekend"] = ok["day_of_week"] >= 5
    for c in ("current_speed_kmph", "free_flow_speed_kmph", "current_travel_time_s", "free_flow_travel_time_s",
              "confidence", "congestion_index", "speed_ratio", "delay_s", "lat", "lon"):
        ok[c] = pd.to_numeric(ok[c], errors="coerce")
    ok["road_closure"] = ok["road_closure"].astype(bool)
    ok = ok.reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    ok.to_parquet(tmp, index=False)
    os.replace(tmp, out)                                 # derived file: safe to regenerate from the run files
    summary = {
        "run_files": len(files), "readings_stored": n_all, "readings_ok": int((raw.status == "ok").sum()),
        "readings_failed": int((raw.status != "ok").sum()), "duplicates_dropped": before - len(ok), "rows_in_history": len(ok),
        "locations": int(ok.location_id.nunique()),
        "first_reading_utc": None if ok.empty else ok.fetched_at_utc.min().isoformat(),
        "last_reading_utc": None if ok.empty else ok.fetched_at_utc.max().isoformat(),
        "output": str(out),
    }
    return ok, summary
