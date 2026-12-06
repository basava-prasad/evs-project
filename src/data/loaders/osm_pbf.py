"""Streaming inspection of OpenStreetMap PBF files.

Two modes:

* ``header`` - decodes only the PBF header block (declared bounding box,
  generator, replication timestamp). Instant, but says nothing about entities.
* ``full``   - scans EVERY block of the file once, in parallel, with the native
  block reader in :mod:`src.data.loaders.pbf_blocks` (entity counts, highway
  classes, tag-key coverage, node-reference statistics, relation types).

Memory: the file is never loaded. Each worker holds one decompressed block
(typically < 1 MiB) and small counters; the parent only merges counters.

Progress: a byte-based progress bar (tqdm, stderr) with live counts and an ETA,
plus INFO lines in ``logs/ecoroute.log`` every few seconds.

Results of a full scan of a large file are cached in
``data/interim/road_network/pbf_inspection/`` keyed by size and modification
time, so ``inspect`` followed by ``validate`` scans only once. A lock file stops
two processes from scanning the same file at the same time (the second waits for
the first and then reads its cache). Small files (e.g. test fixtures) are never
cached or locked.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.data.loaders import pbf_blocks
from src.utils.logging_utils import get_logger
from src.utils.paths import INTERIM_DIR

log = get_logger("osm_pbf")

CACHE_DIR = INTERIM_DIR / "road_network" / "pbf_inspection"
CACHE_MIN_BYTES = 50 * 1024 * 1024
CACHE_SCHEMA_VERSION = 2
TASK_TARGET_BYTES = 8 * 1024 * 1024      # blobs per worker task: small enough for smooth progress
PARALLEL_MIN_BYTES = 32 * 1024 * 1024    # smaller files are scanned in-process (no process start-up cost)
LOG_EVERY_SECONDS = 10.0
LOCK_WAIT_SECONDS = 3 * 3600
TOP_KEYS = 200

_PROGRESS = True


def set_progress(enabled: bool) -> None:
    """Enable/disable the progress bar for PBF scans (set by the inspect / validate runners)."""
    global _PROGRESS
    _PROGRESS = bool(enabled)


def osmium_available() -> bool:
    try:
        import osmium  # noqa: F401
        return True
    except ImportError:
        return False


def osmium_versions() -> dict[str, str]:
    import osmium.version as v

    return {"pyosmium": v.pyosmium_release, "libosmium": v.libosmium_version}


def _iso_from_epoch(seconds: int | None) -> str | None:
    if not seconds or seconds <= 0:
        return None
    return dt.datetime.fromtimestamp(seconds, dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def read_header(path: Path) -> dict[str, Any]:
    """PBF header only: declared bounding box and header options (native decoder)."""
    h = pbf_blocks.parse_header(Path(path))
    options = {"generator": h.get("generator"), "source": h.get("source"),
               "osmosis_replication_timestamp": _iso_from_epoch(h.get("replication_timestamp")),
               "osmosis_replication_sequence_number": h.get("replication_sequence_number"),
               "osmosis_replication_base_url": h.get("replication_base_url")}
    options = {k: v for k, v in options.items() if v not in (None, "")}
    return {"header_bounds_wgs84": h.get("bounds_wgs84"), "header_options": options,
            "required_features": h["required_features"], "optional_features": h["optional_features"],
            "has_multiple_object_versions": "HistoricalInformation" in h["optional_features"]}


# =============================================================================
# Scan (parallel, progress-reporting)
# =============================================================================
def _plan_tasks(path: Path) -> tuple[list[list[tuple[int, int, str]]], int]:
    """Group consecutive blobs into tasks of ~TASK_TARGET_BYTES. Returns (tasks, blob_count)."""
    tasks: list[list[tuple[int, int, str]]] = []
    current: list[tuple[int, int, str]] = []
    size = 0
    count = 0
    for ref in pbf_blocks.iter_blobs(path):
        count += 1
        current.append((ref.offset, ref.end, ref.kind))
        size += ref.end - ref.offset
        if size >= TASK_TARGET_BYTES:
            tasks.append(current)
            current, size = [], 0
    if current:
        tasks.append(current)
    return tasks, count


def default_workers(settings_value: Any = "auto") -> int:
    if isinstance(settings_value, int) and settings_value > 0:
        return settings_value
    return max(1, min(8, (os.cpu_count() or 2) - 2))


def _total_rss_mb() -> float | None:
    try:
        import psutil

        me = psutil.Process()
        total = me.memory_info().rss
        for child in me.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return round(total / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def full_scan(path: Path, workers: int | None = None, progress: bool | None = None) -> dict[str, Any]:
    """Scan every blob once. Data errors are reported in ``parse_errors`` (never raised)."""
    path = Path(path)
    show = _PROGRESS if progress is None else progress
    workers = workers or default_workers()
    size = path.stat().st_size
    start = time.perf_counter()
    total = pbf_blocks.BlockStats()
    errors: list[str] = []
    peak_rss = _total_rss_mb() or 0.0
    try:
        tasks, blob_count = _plan_tasks(path)
    except pbf_blocks.PbfFormatError as exc:
        return {"scan_complete": False, "parse_errors": [f"{type(exc).__name__}: {exc}"], "scan_seconds": 0.0}
    parallel = workers > 1 and size >= PARALLEL_MIN_BYTES and len(tasks) > 1
    workers_used = workers if parallel else 1
    log.info("PBF scan of %s: %d blobs in %d tasks, %d worker(s)", path.name, blob_count, len(tasks), workers_used)

    bar = None
    if show:
        from tqdm import tqdm

        bar = tqdm(total=size, unit="B", unit_scale=True, unit_divisor=1024, desc=f"Scanning {path.name}",
                   file=sys.stderr, mininterval=1.0, leave=True, dynamic_ncols=True)
        tqdm.write(f"Scanning {path.name}: {size / 2**20:,.0f} MiB, {blob_count:,} blocks, "
                   f"{workers_used} worker(s); memory use stays small (one block per worker).", file=sys.stderr)
    last_log = time.perf_counter()

    def absorb(part: dict[str, Any]) -> None:
        nonlocal peak_rss, last_log
        total.merge_dict(part)
        rss = _total_rss_mb()
        if rss:
            peak_rss = max(peak_rss, rss)
        if bar is not None:
            bar.update(part["bytes"])
            bar.set_postfix_str(f"nodes={total.nodes:,} ways={total.ways:,} highway={total.hw_ways:,}", refresh=False)
        now = time.perf_counter()
        if now - last_log >= LOG_EVERY_SECONDS:
            last_log = now
            done = total.bytes
            log.info("PBF scan %.1f%% (%.0f/%.0f MiB) nodes=%d ways=%d highway_ways=%d rss=%s MB",
                     100 * done / size, done / 2**20, size / 2**20, total.nodes, total.ways, total.hw_ways, rss)

    try:
        if parallel:
            with ProcessPoolExecutor(max_workers=workers_used) as pool:
                futures = [pool.submit(pbf_blocks.scan_range, str(path), t) for t in tasks]
                try:
                    for fut in as_completed(futures):
                        absorb(fut.result())
                except BaseException:
                    for f in futures:
                        f.cancel()
                    raise
        else:
            for t in tasks:
                absorb(pbf_blocks.scan_range(str(path), t))
    except KeyboardInterrupt:
        if bar is not None:
            bar.close()
        raise
    except Exception as exc:  # noqa: BLE001 - corrupt blocks are reported, not raised
        errors.append(f"{type(exc).__name__}: {exc}")
        log.exception("PBF scan failed for %s", path)
    finally:
        if bar is not None:
            bar.close()

    elapsed = time.perf_counter() - start
    result = _summarise(total)
    result.update({"scan_seconds": round(elapsed, 1), "scan_complete": not errors, "parse_errors": errors,
                   "scan_workers": workers_used, "scan_throughput_mib_s": round(size / 2**20 / elapsed, 1) if elapsed else None,
                   "peak_total_rss_mb": peak_rss or None, "blocks_scanned": total.data_blobs})
    return result


def _summarise(t: "pbf_blocks.BlockStats") -> dict[str, Any]:
    hw = t.hw_ways
    keys = sorted(t.hw_keys.items(), key=lambda kv: -kv[1])
    return {
        "entity_counts": {"nodes": t.nodes, "ways": t.ways, "relations": t.relations,
                          "total": t.nodes + t.ways + t.relations},
        "highway_ways": hw,
        "highway_way_share_pct": round(100 * hw / t.ways, 3) if t.ways else None,
        "highway_tag_values": dict(sorted(t.hw_values.items(), key=lambda kv: -kv[1])),
        "highway_way_tag_keys": dict(keys[:TOP_KEYS]),
        "highway_way_tag_key_count": len(keys),
        "highway_way_tag_key_coverage_pct": {k: round(100 * v / hw, 3) for k, v in keys[:TOP_KEYS]} if hw else {},
        "highway_way_node_refs": {"total": t.refs_total, "min": t.refs_min, "max": t.refs_max,
                                  "mean": round(t.refs_total / hw, 3) if hw else None,
                                  "ways_with_fewer_than_2_refs": t.refs_lt2, "closed_ways": t.closed},
        "highway_way_id_range": {"min": t.id_min, "max": t.id_max},
        "highway_way_timestamp_range": [_iso_from_epoch(t.ts_min), _iso_from_epoch(t.ts_max)],
        "highway_ways_with_version": t.with_version,
        "relation_types": dict(sorted(t.rel_types.items(), key=lambda kv: -kv[1])[:TOP_KEYS]),
        "road_route_relations": t.road_routes,
    }


# =============================================================================
# Cache + lock
# =============================================================================
def _fingerprint(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {"name": path.name, "size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
            "cache_schema": CACHE_SCHEMA_VERSION}


def _cache_file(path: Path, cache_dir: Path) -> Path:
    return cache_dir / f"{path.name}.inspection.json"


def load_cached(path: Path, cache_dir: Path = CACHE_DIR) -> dict[str, Any] | None:
    f = _cache_file(path, cache_dir)
    if not f.exists():
        return None
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if data.get("fingerprint") == _fingerprint(path) else None


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid)
    except Exception:  # noqa: BLE001
        return False


class _ScanLock:
    """Cross-process lock so two inspect/validate runs never scan the same big file concurrently."""

    def __init__(self, path: Path):
        self.path = path
        self.held = False

    def try_acquire(self) -> int | None:
        """Return None if acquired, else the PID of the live holder."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                self.held = True
                return None
            except FileExistsError:
                try:
                    pid = int(self.path.read_text().strip() or 0)
                except (OSError, ValueError):
                    pid = 0
                if pid and pid != os.getpid() and _pid_alive(pid):
                    return pid
                try:                                  # stale lock from a crashed run
                    self.path.unlink()
                except OSError:
                    return pid or -1
        return -1

    def release(self) -> None:
        if self.held:
            try:
                self.path.unlink()
            except OSError:
                pass
            self.held = False


def inspect_pbf(path: Path, mode: str = "full", use_cache: bool = True, refresh: bool = False,
                cache_dir: Path = CACHE_DIR, workers: int | None = None,
                progress: bool | None = None) -> dict[str, Any]:
    """Inspect an OSM PBF. ``mode`` is 'full' or 'header'. Never loads the file into memory."""
    path = Path(path)
    with path.open("rb") as fh:
        head = fh.read(64)
    details: dict[str, Any] = {"pbf_header_detected": b"OSMHeader" in head, "notes": []}
    if not details["pbf_header_detected"]:
        details["notes"].append("'OSMHeader' block not found in the first bytes - file may be corrupt or not a PBF.")
    details["parser"] = {"reader": "native block reader (src/data/loaders/pbf_blocks.py)"}
    if osmium_available():
        details["parser"].update(osmium_versions())
    try:
        details.update(read_header(path))
    except pbf_blocks.PbfFormatError as exc:
        details.update({"inspection_mode": "failed", "scan_complete": False,
                        "parse_errors": [f"PbfFormatError: {exc}"]})
        return details
    if details.get("header_bounds_wgs84"):
        details["bounds_wgs84"] = details["header_bounds_wgs84"]
        details["bounds_source"] = "pbf header"
    else:
        details["notes"].append("The PBF header declares no bounding box; extent unknown.")
    if mode == "header":
        details.update({"inspection_mode": "header_only", "scan_complete": False, "parse_errors": []})
        details["notes"].append("Header-only inspection: entity counts and tags were NOT read.")
        return details

    size = path.stat().st_size
    cacheable = use_cache and size >= CACHE_MIN_BYTES
    scan = None
    if cacheable and not refresh:
        cached = load_cached(path, cache_dir)
        if cached is not None:
            scan = cached["scan"]
            details["cache"] = {"used": True, "file": str(_cache_file(path, cache_dir)), "created": cached["created"]}
            log.info("PBF inspection of %s served from cache (%s)", path.name, cached["created"])
    if scan is None:
        lock = _ScanLock(cache_dir / f"{path.name}.scan.lock") if cacheable else None
        waited_since = time.perf_counter()
        while lock is not None:
            holder = lock.try_acquire()
            if holder is None:
                break
            msg = f"another process (PID {holder}) is already scanning {path.name}; waiting for its result"
            log.info(msg)
            if (progress if progress is not None else _PROGRESS) and time.perf_counter() - waited_since < 3:
                print(f"NOTE: {msg}.", file=sys.stderr)
            if time.perf_counter() - waited_since > LOCK_WAIT_SECONDS:
                details["notes"].append(f"Gave up waiting for PID {holder}; scanning anyway.")
                lock = None
                break
            time.sleep(2)
            cached = None if refresh else load_cached(path, cache_dir)
            if cached is not None:
                scan = cached["scan"]
                details["cache"] = {"used": True, "file": str(_cache_file(path, cache_dir)),
                                    "created": cached["created"], "waited_for_pid": holder}
                lock = None
                break
        if scan is None:
            try:
                scan = full_scan(path, workers=workers, progress=progress)
            finally:
                if lock is not None:
                    lock.release()
            if cacheable and scan["scan_complete"]:
                cache_dir.mkdir(parents=True, exist_ok=True)
                payload = {"fingerprint": _fingerprint(path),
                           "created": dt.datetime.now().isoformat(timespec="seconds"),
                           "parser": details["parser"], "scan": scan}
                tmp = _cache_file(path, cache_dir).with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
                tmp.replace(_cache_file(path, cache_dir))
                details["cache"] = {"used": False, "written": str(_cache_file(path, cache_dir))}
    details.update(scan)
    details["inspection_mode"] = "full" if scan.get("scan_complete") else "full_incomplete"
    if scan.get("parse_errors"):
        details["notes"].append(f"Scan stopped with an error; counts are partial: {scan['parse_errors'][0]}")
    elif scan.get("highway_ways") == 0:
        details["notes"].append("No ways tagged 'highway' were found.")
    return details
