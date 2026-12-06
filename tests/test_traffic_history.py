"""Append-only history store, quota guard, collector loop and history builder.

Offline: fake HTTP transport, fake clock/sleep, temporary folders only. Nothing is written to data/ and no key is used.
"""
import hashlib
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.data.live_traffic import history as H
from src.data.live_traffic.collector import (EXIT_CONFIG, EXIT_LOCKED, EXIT_OK, EXIT_PARTIAL, EXIT_QUOTA, collect_loop,
                                             collect_once)
from src.data.live_traffic.tomtom import TomTomFlowClient
from tests.test_tomtom_live_traffic import FAKE_KEY, OK, FakeTransport, flow_json

T0 = datetime(2026, 1, 5, 3, 30, tzinfo=timezone.utc)   # Monday 09:00 IST


def registry(n=3):
    return pd.DataFrame({"location_id": [f"loc-{i}" for i in range(n)], "location": [f"Loc {i}" for i in range(n)],
                         "area": "Area", "kind": "road", "mapping_status": "MATCHED", "osm_way_id": range(n),
                         "osm_name": "Road", "highway": "primary", "lat": [12.9 + i / 100 for i in range(n)], "lon": 77.6, "note": ""})


class Clock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def maker(script, clk, **kw):
    transports = []

    def make(cap):
        t = FakeTransport(script)
        transports.append(t)
        return TomTomFlowClient(FAKE_KEY, transport=t, sleep=clk.sleep, clock=clk.clock, min_interval=0, max_requests=cap, **kw)
    make.transports = transports
    return make


def ticking_now(start=T0, step_min=40):
    state = {"n": 0}

    def now():
        v = start + timedelta(minutes=step_min * state["n"])
        state["n"] += 1
        return v
    return now


def files_digest(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in H.run_files(root)}


# ---------------------------------------------------------------- append-only storage
def test_runs_are_new_files_and_never_overwritten(tmp_path):
    clk, reg = Clock(), registry()
    make = maker([OK], clk)
    code1, f1 = collect_once(reg, make, FAKE_KEY, tmp_path, 1000, 45, log=lambda *_: None, now=lambda: T0)
    before = files_digest(tmp_path)
    code2, f2 = collect_once(reg, make, FAKE_KEY, tmp_path, 1000, 45, log=lambda *_: None, now=lambda: T0 + timedelta(minutes=40))
    after = files_digest(tmp_path)
    assert code1 == code2 == EXIT_OK and f1 != f2 and len(after) == 2
    assert all(after[p] == d for p, d in before.items())                 # first run's bytes are unchanged
    assert not list(tmp_path.rglob("*.tmp"))                             # no half-written files left behind
    df = pd.read_parquet(f1)
    assert list(df.columns) == H.RUN_COLUMNS and len(df) == 3 and (df.status == "ok").all()
    assert df.fetched_at_utc.notna().all() and df.location_id.tolist() == ["loc-0", "loc-1", "loc-2"]


def test_write_run_refuses_to_overwrite_existing_file(tmp_path):
    df = H.to_run_frame(pd.DataFrame({"location": ["Loc 0"], "status": ["ok"]}), registry(), "abc12345", T0)
    path = H.write_run(df, "abc12345", T0, tmp_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        H.write_run(df.assign(status="changed"), "abc12345", T0, tmp_path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_location_registry_is_frozen(tmp_path):
    first = H.freeze_points(registry(3).drop(columns="location_id"), root=tmp_path)
    again = H.freeze_points(registry(5).drop(columns="location_id"), root=tmp_path)      # different input is ignored
    assert len(first) == len(again) == 3 and first.location_id.tolist() == ["loc-0", "loc-1", "loc-2"]
    assert len(H.freeze_points(registry(5).drop(columns="location_id"), root=tmp_path, refresh=True)) == 5


# ---------------------------------------------------------------- failures are stored, key is not
def test_partial_failure_is_stored_with_status_and_key_never_on_disk(tmp_path):
    clk, reg = Clock(), registry(3)
    script = [OK, (400, {}, f"no road key={FAKE_KEY}".encode()), OK]
    code, path = collect_once(reg, maker(script, clk), FAKE_KEY, tmp_path, 1000, 45, log=lambda *_: None, now=lambda: T0)
    df = pd.read_parquet(path)
    assert code == EXIT_PARTIAL and df.status.tolist() == ["ok", "TomTomRequestError", "ok"]
    assert df.loc[1, "current_speed_kmph"] != df.loc[1, "current_speed_kmph"]           # NaN: no reading, but the attempt is kept
    for p in tmp_path.rglob("*"):
        if p.is_file():
            assert FAKE_KEY.encode() not in p.read_bytes()


def test_auth_error_stops_loop_and_stores_nothing(tmp_path):
    clk = Clock()
    make = maker([(403, {}, b"")], clk)
    code = collect_loop(registry(), make, FAKE_KEY, tmp_path, interval_s=60, count=5, duration_s=None, monthly_cap=1000,
                        per_cycle_cap=45, log=lambda *_: None, sleep=clk.sleep, clock=clk.clock, now=ticking_now())
    assert code == EXIT_CONFIG and H.run_files(tmp_path) == [] and len(make.transports) == 1 and clk.sleeps == []
    assert not (tmp_path / "collector.lock").exists()                       # lock released


# ---------------------------------------------------------------- quota guard
def test_monthly_cap_blocks_fetching_and_counts_requests(tmp_path):
    clk, reg = Clock(), registry(3)
    make = maker([OK], clk)
    collect_once(reg, make, FAKE_KEY, tmp_path, monthly_cap=1000, per_cycle_cap=45, log=lambda *_: None, now=lambda: T0)
    assert H.requests_this_month(tmp_path, T0) == 3
    code, path = collect_once(reg, make, FAKE_KEY, tmp_path, monthly_cap=5, per_cycle_cap=45, log=lambda *_: None, now=lambda: T0)
    assert code == EXIT_QUOTA and path is None and len(make.transports) == 1        # no second client was even created
    # a new UTC month starts a fresh counter
    assert H.requests_this_month(tmp_path, T0 + timedelta(days=40)) == 0
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["requests"] == {"2026-01": 3}


def test_retries_count_against_the_monthly_budget(tmp_path):
    clk = Clock()
    make = maker([(503, {}, b""), OK], clk)                                          # point 1: 503 then OK; point 2: OK
    collect_once(registry(2), make, FAKE_KEY, tmp_path, 1000, 45, log=lambda *_: None, now=lambda: T0)
    assert H.requests_this_month(tmp_path, T0) == 3                                  # 3 HTTP requests for 2 points: the retry counts


# ---------------------------------------------------------------- scheduling loop and lock
def test_loop_runs_on_a_fixed_cadence_and_appends(tmp_path):
    clk = Clock()
    code = collect_loop(registry(), maker([OK], clk), FAKE_KEY, tmp_path, interval_s=2400, count=3, duration_s=None,
                        monthly_cap=1000, per_cycle_cap=45, log=lambda *_: None, sleep=clk.sleep, clock=clk.clock, now=ticking_now())
    files = H.run_files(tmp_path)
    assert code == EXIT_OK and len(files) == 3 and len({f.name for f in files}) == 3
    assert clk.sleeps == [2400, 2400]                                                # waits between cycles, none after the last
    assert not (tmp_path / "collector.lock").exists()
    runs = pd.concat([pd.read_parquet(f) for f in files])
    assert runs.run_id.nunique() == 3 and len(runs) == 9


def test_second_collector_is_refused_and_stale_lock_is_cleaned(tmp_path):
    clk = Clock()
    with H.CollectorLock(tmp_path) as first:
        assert first.acquire()
        code = collect_loop(registry(), maker([OK], clk), FAKE_KEY, tmp_path, interval_s=60, count=1, duration_s=None,
                            monthly_cap=1000, per_cycle_cap=45, log=lambda *_: None, sleep=clk.sleep, clock=clk.clock, now=ticking_now())
        assert code == EXIT_LOCKED and H.run_files(tmp_path) == []
    stale = H.CollectorLock(tmp_path, stale_s=-1)       # any existing lock counts as stale
    (tmp_path / "collector.lock").write_text("pid=1")
    assert stale.acquire()                                                           # abandoned lock from a crashed run is taken over
    stale.release()


def test_duration_limit_stops_the_loop(tmp_path):
    clk = Clock()
    collect_loop(registry(), maker([OK], clk), FAKE_KEY, tmp_path, interval_s=1800, count=None, duration_s=3600,
                 monthly_cap=1000, per_cycle_cap=45, log=lambda *_: None, sleep=clk.sleep, clock=clk.clock, now=ticking_now(step_min=30))
    assert 2 <= len(H.run_files(tmp_path)) <= 3


# ---------------------------------------------------------------- historical dataset
def _run(tmp_path, when, rows):
    """Store a run whose readings carry explicit fetch timestamps."""
    res = pd.DataFrame(rows)
    res["lat"], res["lon"] = 12.9, 77.6
    df = H.to_run_frame(res, registry(2), H.new_run_id(), when)
    return H.write_run(df, df.run_id.iloc[0], when, tmp_path)


def reading(loc, ts, status="ok", cur=30.0, free=60.0):
    d = {"location": loc, "status": status, "fetched_at": ts}
    if status == "ok":
        d.update(current_speed_kmph=cur, free_flow_speed_kmph=free, current_travel_time_s=120.0, free_flow_travel_time_s=60.0,
                 confidence=0.9, road_closure=False, frc="FRC2", segment_points=3, congestion_index=1 - cur / free,
                 speed_ratio=cur / free, delay_s=60.0, congestion_level="heavy")
    return d


def test_build_history_dedupes_sorts_adds_features_and_never_touches_runs(tmp_path):
    sat = datetime(2026, 1, 10, 18, 0, tzinfo=timezone.utc)       # Saturday 23:30 IST
    _run(tmp_path, T0, [reading("Loc 0", "2026-01-05T03:30:00+00:00"), reading("Loc 1", "2026-01-05T03:30:02+00:00"),
                        reading("Loc 1", "2026-01-05T03:30:09+00:00", status="TomTomRequestError")])
    _run(tmp_path, sat, [reading("Loc 1", "2026-01-10T18:00:01+00:00", cur=10), reading("Loc 0", "2026-01-10T18:00:00+00:00")])
    _run(tmp_path, sat + timedelta(seconds=5), [reading("Loc 0", "2026-01-10T18:00:00+00:00")])      # exact duplicate reading
    before = files_digest(tmp_path)
    out = tmp_path / "hist" / "h.parquet"
    df, s = H.build_history(tmp_path, out)
    assert files_digest(tmp_path) == before                                         # run files untouched
    assert s["run_files"] == 3 and s["readings_failed"] == 1 and s["duplicates_dropped"] == 1 and s["rows_in_history"] == 4
    assert out.exists() and pd.read_parquet(out).shape == df.shape
    assert df.fetched_at_utc.is_monotonic_increasing and (df.status == "ok").all()
    monday = df.iloc[0]
    assert monday.hour_ist == 9 and monday.minute_of_day_ist == 540 and monday.day_of_week == 0 and not monday.is_weekend
    assert df.iloc[-1].hour_ist == 23 and df.iloc[-1].day_of_week == 5 and df.iloc[-1].is_weekend
    assert df.current_speed_kmph.dtype.kind == "f" and df.congestion_index.between(0, 1).all()
    assert s["locations"] == 2 and s["first_reading_utc"].startswith("2026-01-05")
    # rebuilding after appending a new run keeps all old readings
    _run(tmp_path, sat + timedelta(hours=1), [reading("Loc 0", "2026-01-10T19:00:00+00:00")])
    df2, s2 = H.build_history(tmp_path, out)
    assert len(df2) == 5 and set(df.fetched_at_utc) <= set(df2.fetched_at_utc)


def test_build_history_without_data_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        H.build_history(tmp_path, tmp_path / "x.parquet")


def test_custom_store_never_writes_into_the_project_processed_folder(tmp_path):
    _run(tmp_path, T0, [reading("Loc 0", "2026-01-05T03:30:00+00:00")])
    df, s = H.build_history(tmp_path)                       # no explicit output path
    assert s["output"] == str(tmp_path / "history" / "tomtom_flow_history.parquet")
    assert not H.HISTORY_FILE.exists() or str(H.HISTORY_FILE) != s["output"]
