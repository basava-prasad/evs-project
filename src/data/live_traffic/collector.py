"""Scheduled collection of TomTom traffic readings into the append-only history store."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from src.data.live_traffic import history as H
from src.data.live_traffic.tomtom import (TomTomAuthError, TomTomBudgetExceeded, TomTomError, TomTomFlowClient,
                                          TomTomRateLimitError, redact)

EXIT_OK, EXIT_PARTIAL, EXIT_CONFIG, EXIT_QUOTA, EXIT_LOCKED = 0, 1, 2, 3, 4


def run_batch(points: pd.DataFrame, client: TomTomFlowClient, key: str | None, log=print) -> tuple[pd.DataFrame, int]:
    """Query each point once. Returns (results, exit_code). Stops early on an invalid key or exhausted rate limit."""
    rows, code = [], 0
    for n, p in enumerate(points.itertuples(index=False), 1):
        base = p._asdict()
        try:
            s = client.get_flow(p.lat, p.lon)
            rows.append({**base, **vars(s), "status": "ok", "error": ""})
            log(f"  [{n:2d}/{len(points)}] {p.location:<22s} {s.current_speed_kmph:5.1f}/{s.free_flow_speed_kmph:5.1f} km/h  {s.congestion_level}")
        except TomTomAuthError as exc:                      # a bad key will fail every call: stop at once
            rows.append({**base, "status": "auth_error", "error": redact(exc, key)})
            log(f"  [{n:2d}/{len(points)}] {p.location}: {redact(exc, key)}  -> stopping")
            return pd.DataFrame(rows), 2
        except (TomTomRateLimitError, TomTomBudgetExceeded) as exc:   # more calls would only make it worse
            rows.append({**base, "status": type(exc).__name__, "error": redact(exc, key)})
            log(f"  [{n:2d}/{len(points)}] {p.location}: {redact(exc, key)}  -> stopping")
            return pd.DataFrame(rows), 1
        except TomTomError as exc:                          # this point failed; others may still work
            rows.append({**base, "status": type(exc).__name__, "error": redact(exc, key)})
            log(f"  [{n:2d}/{len(points)}] {p.location}: {redact(exc, key)}")
            code = 1
    return pd.DataFrame(rows), code


def collect_once(registry: pd.DataFrame, make_client: Callable[[int], TomTomFlowClient], key: str | None, root: Path,
                 monthly_cap: int, per_cycle_cap: int, log=print, now: Callable[[], datetime] = H.utc_now) -> tuple[int, Path | None]:
    """One collection cycle: quota check -> fetch -> save as a new immutable run file. Returns (exit_code, file)."""
    t0 = now()
    used = H.requests_this_month(root, t0)
    room = monthly_cap - used
    if room < len(registry):
        log(f"Monthly request budget reached ({used}/{monthly_cap} counted this UTC month): not fetching.")
        return EXIT_QUOTA, None
    client = make_client(min(per_cycle_cap, room))
    run_id = H.new_run_id()
    log(f"[{t0:%Y-%m-%d %H:%M:%SZ}] run {run_id}: {len(registry)} points, {used}/{monthly_cap} requests used this month")
    try:
        df, code = run_batch(registry, client, key, log=log)
    finally:
        H.add_requests(client.requests_sent, root, t0)        # count what was actually sent, even on an error
    ok = int((df.status == "ok").sum()) if len(df) else 0
    if code == 2 and ok == 0:
        return EXIT_CONFIG, None                              # rejected key: nothing worth storing
    path = H.write_run(H.to_run_frame(df, registry, run_id, t0), run_id, t0, root)
    log(f"  saved {ok}/{len(registry)} readings -> {path.relative_to(root) if root in path.parents else path}")
    return (EXIT_OK if code == 0 and ok == len(registry) else (EXIT_CONFIG if code == 2 else EXIT_PARTIAL)), path


def collect_loop(registry: pd.DataFrame, make_client: Callable[[int], TomTomFlowClient], key: str | None, root: Path, *,
                 interval_s: float, count: int | None, duration_s: float | None, monthly_cap: int, per_cycle_cap: int,
                 log=print, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 now: Callable[[], datetime] = H.utc_now) -> int:
    """Run cycles on a fixed cadence until ``count`` cycles / ``duration_s`` elapse, the budget is spent, or the key is rejected."""
    lock = H.CollectorLock(root)
    if not lock.acquire():
        log("Another collector appears to be running (collector.lock exists); exiting.")
        return EXIT_LOCKED
    worst, cycles, start = EXIT_OK, 0, clock()
    try:
        while True:
            cycle_start = clock()
            code, _ = collect_once(registry, make_client, key, root, monthly_cap, per_cycle_cap, log=log, now=now)
            cycles += 1
            lock.touch()
            if code in (EXIT_CONFIG, EXIT_QUOTA):
                return code                                   # won't fix itself: stop instead of retrying forever
            worst = max(worst, code)
            if (count is not None and cycles >= count) or (duration_s is not None and clock() - start + interval_s > duration_s):
                return worst
            wait = interval_s - (clock() - cycle_start)       # fixed cadence: a slow cycle shortens the next wait
            if wait > 0:
                log(f"  next run in {wait / 60:.1f} min")
                sleep(wait)
    except KeyboardInterrupt:
        log("Stopped by user.")
        return worst
    finally:
        lock.release()
