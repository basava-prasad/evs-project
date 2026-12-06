"""Extract every ``highway``-tagged OSM way from a PBF into chunked GeoParquet.

Design (memory-conscious, single streaming pass):

* libosmium reads the PBF block by block. All node locations go into a
  DISK-BACKED index (``sparse_file_array``: a memory-mapped temporary file of
  sorted (id, lon/lat) pairs) - nodes are never held as Python objects.
  libosmium creates that file with the C runtime's ``tmpfile()`` (delete on
  close) and keeps it open for the life of the process, so the operating system
  removes it automatically when the process ends - also after a crash. (A named
  index file cannot be used reliably on Windows: libosmium never closes its
  handle, so the file stays locked and cannot be deleted by this process.)
* Node and non-highway objects are dropped in C++ (``EntityFilter`` +
  ``KeyFilter('highway')``); only highway ways reach Python.
* Ways are buffered for at most ``chunk_rows`` rows, then written as one
  GeoParquet part file and released. Nothing accumulates across chunks except
  small counters.
* Output goes to ``<out_dir>.partial`` and is renamed only after success, so an
  interrupted run never leaves a half-written dataset in place.

No highway value is discarded: every way carrying a ``highway`` tag is written,
whatever its value. Ways whose node locations are missing from the extract keep
their row (id, tags, node refs) with a NULL geometry and an explicit
``geometry_status``.

Schema columns that come from OSM tags are chosen from the actual file: the
``highway`` tag plus every tag key present on at least
``promote_min_coverage_pct`` % of highway ways (from the full inspection scan).
All tags - promoted or not - are also kept losslessly in the ``tags`` map column.
Tag values are kept as the original strings (no unit parsing or type coercion).
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.data.loaders.osm_pbf import inspect_pbf, osmium_versions
from src.utils.logging_utils import get_logger
from src.utils.paths import INTERIM_DIR, PROJECT_ROOT, get_raw_dir

log = get_logger("road_extraction")

DEFAULT_OUT_DIR = INTERIM_DIR / "road_network" / "osm_highways"
GEOPARQUET_VERSION = "1.1.0"
EXTRACTOR_VERSION = "1.0.0"
NODE_INDEX_SPEC = "sparse_file_array"
STATUS_COMPLETE = "complete"
STATUS_INCOMPLETE = "incomplete_missing_node_locations"
STATUS_TOO_FEW = "too_few_nodes"
# Core column names; an OSM tag key equal to one of these is promoted as 'tag_<key>'.
CORE_COLUMNS = ("osm_way_id", "osm_version", "osm_timestamp", "highway", "n_node_refs", "n_missing_locations",
                "is_closed", "geometry_status", "node_refs", "tags", "bbox", "geometry", "source_pbf",
                "extraction_id")


class ExtractionError(RuntimeError):
    """Raised when the extraction cannot run or the source cannot be parsed."""


@dataclass
class ExtractionConfig:
    source: Path
    out_dir: Path = DEFAULT_OUT_DIR
    chunk_rows: int = 100_000          # ~2.6 KB buffered per way -> ~260 MB per chunk (table copy doubles it)
    promote_min_coverage_pct: float = 1.0
    overwrite: bool = False
    progress: bool = True
    compression: str = "zstd"
    max_ways: int | None = None         # debugging aid: stop after N highway ways (output marked partial)
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def _peak_rss_mb() -> float | None:
    """Peak working set of this process so far (Windows 'peak_wset'; falls back to current RSS)."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        return round(getattr(info, "peak_wset", info.rss) / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def _memory_mb() -> dict[str, float | None]:
    """Process memory split into what matters: private (commit) memory vs. mapped-file pages.

    ``peak_wset`` includes the memory-mapped node index (file-backed pages the OS may evict at any
    time); ``peak_private`` (Windows peak pagefile usage) is the real allocation high-water mark.
    """
    try:
        import psutil

        info = psutil.Process().memory_info()
        mb = lambda v: None if v is None else round(v / 2**20, 1)  # noqa: E731
        return {"working_set": mb(info.rss), "peak_working_set": mb(getattr(info, "peak_wset", info.rss)),
                "private": mb(getattr(info, "private", None)),
                "peak_private": mb(getattr(info, "peak_pagefile", None))}
    except Exception:  # noqa: BLE001
        return {"working_set": None, "peak_working_set": None, "private": None, "peak_private": None}


def _temp_dir_free_bytes() -> int:
    import tempfile

    return shutil.disk_usage(tempfile.gettempdir()).free


# Measured constants (see docs/datasets/ROAD_NETWORK_OSM.md, "Extraction benchmark").
INDEX_BYTES_PER_NODE = 16            # sparse_file_array: 8-byte id + 8-byte location
BUFFER_BYTES_PER_WAY = 2_700         # python-side buffer per way (measured 2.6 KB)
# Private (commit) memory measured on the real India PBF with chunk_rows=100,000: ~1.0-1.1 GB steady, 1.35 GB peak,
# flat across 6 chunks (no growth). Modelled as a fixed part plus a per-buffered-way part.
BASE_PRIVATE_BYTES = 750 * 2**20
PEAK_PRIVATE_BYTES_PER_WAY = 6_000


def estimate_extraction(source: Path, chunk_rows: int = 100_000, out_dir: Path = DEFAULT_OUT_DIR,
                        measured: dict[str, float] | None = None) -> dict[str, Any]:
    """Dry run: requirements from the (cached) full inspection plus measured per-unit costs.

    ``measured`` may supply benchmark constants: ``us_per_way`` (python add + table + write),
    ``index_mnodes_per_s`` and ``out_bytes_per_way``; without them only sizes that follow from the
    inspection are returned.
    """
    insp = inspect_pbf(source, mode="full")
    if not insp.get("scan_complete"):
        raise ExtractionError(f"PBF could not be fully inspected: {insp.get('parse_errors')}")
    nodes = insp["entity_counts"]["nodes"]
    ways = insp["highway_ways"]
    refs = insp["highway_way_node_refs"]["total"]
    est: dict[str, Any] = {
        "highway_ways": ways, "nodes": nodes, "node_refs": refs,
        "temp_disk_bytes_node_index": nodes * INDEX_BYTES_PER_NODE,
        "temp_dir_free_bytes": _temp_dir_free_bytes(),
        "output_dir_free_bytes": shutil.disk_usage(Path(out_dir).anchor or ".").free,
        "ram_bytes_chunk_buffer": chunk_rows * BUFFER_BYTES_PER_WAY,
        "ram_bytes_peak_private": BASE_PRIVATE_BYTES + chunk_rows * PEAK_PRIVATE_BYTES_PER_WAY,
        "ram_bytes_mapped_index_max": nodes * INDEX_BYTES_PER_NODE,   # evictable file-backed pages
    }
    if measured:
        est["runtime_seconds"] = (nodes / (measured["index_mnodes_per_s"] * 1e6)
                                  + ways * measured["us_per_way"] * 1e-6)
        est["output_bytes"] = ways * measured["out_bytes_per_way"]
    return est


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def choose_promoted_keys(inspection: dict[str, Any], min_pct: float) -> list[str]:
    cov = inspection.get("highway_way_tag_key_coverage_pct", {})
    return sorted(k for k, pct in cov.items() if pct >= min_pct and k != "highway")


def _column_for_key(key: str) -> str:
    return f"tag_{key}" if key in CORE_COLUMNS else key


def build_schema(promoted: list[str], with_version: bool, with_timestamp: bool):
    import pyarrow as pa

    fields = [pa.field("osm_way_id", pa.int64(), nullable=False)]
    if with_version:
        fields.append(pa.field("osm_version", pa.int32()))
    if with_timestamp:
        fields.append(pa.field("osm_timestamp", pa.timestamp("s", tz="UTC")))
    fields.append(pa.field("highway", pa.string(), nullable=False))
    fields += [pa.field(_column_for_key(k), pa.string()) for k in promoted]
    fields += [
        pa.field("tags", pa.map_(pa.string(), pa.string())),
        pa.field("node_refs", pa.list_(pa.int64())),
        pa.field("n_node_refs", pa.int32()),
        pa.field("n_missing_locations", pa.int32()),
        pa.field("is_closed", pa.bool_()),
        pa.field("geometry_status", pa.dictionary(pa.int8(), pa.string())),
        pa.field("bbox", pa.struct([("xmin", pa.float64()), ("ymin", pa.float64()),
                                    ("xmax", pa.float64()), ("ymax", pa.float64())])),
        pa.field("geometry", pa.binary()),
        pa.field("source_pbf", pa.dictionary(pa.int8(), pa.string())),
        pa.field("extraction_id", pa.dictionary(pa.int8(), pa.string())),
    ]
    return pa.schema(fields)


class _ChunkBuffer:
    """Column buffers for at most ``chunk_rows`` ways."""

    def __init__(self, promoted: list[str], with_version: bool, with_timestamp: bool):
        self.promoted = promoted
        self.with_version = with_version
        self.with_timestamp = with_timestamp
        self.reset()

    def reset(self) -> None:
        self.ids: list[int] = []
        self.versions: list[int | None] = []
        self.timestamps: list[Any] = []
        self.highway: list[str] = []
        self.promoted_vals: dict[str, list[str | None]] = {k: [] for k in self.promoted}
        self.tags: list[list[tuple[str, str]]] = []
        self.refs: list[list[int]] = []
        self.n_missing: list[int] = []
        self.closed: list[bool] = []
        self.status: list[str] = []
        self.coords: list[float] = []      # flat lon, lat, lon, lat ... for complete ways only
        self.coord_counts: list[int] = []  # points per complete way
        self.geom_rows: list[int] = []     # row index of each complete way

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, w) -> str:
        row = len(self.ids)
        tags = [(t.k, t.v) for t in w.tags]
        tagd = dict(tags)
        refs, lonlat, missing = [], [], 0
        for n in w.nodes:
            refs.append(n.ref)
            loc = n.location
            if loc.valid():
                lonlat.append(loc.lon)
                lonlat.append(loc.lat)
            else:
                missing += 1
        self.ids.append(w.id)
        if self.with_version:
            self.versions.append(w.version or None)
        if self.with_timestamp:
            ts = w.timestamp
            self.timestamps.append(ts if ts is not None and ts.year > 1970 else None)
        self.highway.append(tagd["highway"])
        for k in self.promoted:
            self.promoted_vals[k].append(tagd.get(k))
        self.tags.append(tags)
        self.refs.append(refs)
        self.n_missing.append(missing)
        self.closed.append(len(refs) >= 2 and refs[0] == refs[-1])
        if len(refs) < 2:
            status = STATUS_TOO_FEW
        elif missing:
            status = STATUS_INCOMPLETE
        else:
            status = STATUS_COMPLETE
            self.coords.extend(lonlat)
            self.coord_counts.append(len(refs))
            self.geom_rows.append(row)
        self.status.append(status)
        return status

    def to_table(self, schema, source_ref: str, extraction_id: str):
        import numpy as np
        import pyarrow as pa
        import shapely

        n = len(self.ids)
        wkb = [None] * n
        bbox = [None] * n
        if self.geom_rows:
            coords = np.asarray(self.coords, dtype=np.float64).reshape(-1, 2)
            indices = np.repeat(np.arange(len(self.geom_rows)), self.coord_counts)
            geoms = shapely.linestrings(coords, indices=indices)
            blobs = shapely.to_wkb(geoms)
            bounds = shapely.bounds(geoms)
            for i, row in enumerate(self.geom_rows):
                wkb[row] = blobs[i]
                b = bounds[i]
                bbox[row] = {"xmin": float(b[0]), "ymin": float(b[1]), "xmax": float(b[2]), "ymax": float(b[3])}
        cols: dict[str, Any] = {"osm_way_id": pa.array(self.ids, pa.int64())}
        if self.with_version:
            cols["osm_version"] = pa.array(self.versions, pa.int32())
        if self.with_timestamp:
            cols["osm_timestamp"] = pa.array(self.timestamps, pa.timestamp("s", tz="UTC"))
        cols["highway"] = pa.array(self.highway, pa.string())
        for k in self.promoted:
            cols[_column_for_key(k)] = pa.array(self.promoted_vals[k], pa.string())
        cols.update({
            "tags": pa.array(self.tags, pa.map_(pa.string(), pa.string())),
            "node_refs": pa.array(self.refs, pa.list_(pa.int64())),
            "n_node_refs": pa.array([len(r) for r in self.refs], pa.int32()),
            "n_missing_locations": pa.array(self.n_missing, pa.int32()),
            "is_closed": pa.array(self.closed, pa.bool_()),
            "geometry_status": pa.array(self.status, pa.string()).dictionary_encode(),
            "bbox": pa.array(bbox, schema.field("bbox").type),
            "geometry": pa.array(wkb, pa.binary()),
            "source_pbf": pa.DictionaryArray.from_arrays(pa.array(np.zeros(n, dtype=np.int8)),
                                                         pa.array([source_ref])),
            "extraction_id": pa.DictionaryArray.from_arrays(pa.array(np.zeros(n, dtype=np.int8)),
                                                            pa.array([extraction_id])),
        })
        arrays = [cols[f.name].cast(f.type) for f in schema]
        return pa.Table.from_arrays(arrays, schema=schema)


def _geo_metadata(bbox: list[float] | None) -> dict[str, Any]:
    # 'crs' is omitted on purpose: per the GeoParquet spec that means OGC:CRS84 (WGS84 lon/lat), which is
    # exactly what OSM coordinates are.
    col: dict[str, Any] = {
        "encoding": "WKB",
        "geometry_types": ["LineString"],
        "covering": {"bbox": {"xmin": ["bbox", "xmin"], "ymin": ["bbox", "ymin"],
                              "xmax": ["bbox", "xmax"], "ymax": ["bbox", "ymax"]}},
    }
    if bbox:
        col["bbox"] = bbox
    return {"version": GEOPARQUET_VERSION, "primary_column": "geometry", "columns": {"geometry": col}}


def _write_part(table, path: Path, extraction_meta: dict[str, Any], compression: str) -> dict[str, Any]:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    bb = table.column("bbox")
    bbox = None
    if table.num_rows and bb.null_count < table.num_rows:
        bbox = [pc.min(pc.struct_field(bb, [0])).as_py(), pc.min(pc.struct_field(bb, [1])).as_py(),
                pc.max(pc.struct_field(bb, [2])).as_py(), pc.max(pc.struct_field(bb, [3])).as_py()]
    meta = dict(table.schema.metadata or {})
    meta[b"geo"] = json.dumps(_geo_metadata(bbox)).encode()
    meta[b"ecoroute:extraction"] = json.dumps(extraction_meta).encode()
    table = table.replace_schema_metadata(meta)
    pq.write_table(table, path, compression=compression, row_group_size=min(100_000, max(1, table.num_rows)))
    return {"file": path.name, "rows": table.num_rows, "size_bytes": path.stat().st_size, "bbox": bbox}


def extract_roads(cfg: ExtractionConfig) -> dict[str, Any]:
    """Run the extraction. Returns the manifest (also written to the output folder)."""
    try:
        import osmium
    except ImportError as exc:
        raise ExtractionError("PyOsmium ('osmium' package) is required: pip install -r requirements.txt") from exc

    source = Path(cfg.source)
    if not source.is_file():
        raise ExtractionError(f"Source PBF not found: {source}")
    if cfg.chunk_rows < 1:
        raise ExtractionError("chunk_rows must be >= 1")
    out_dir = Path(cfg.out_dir)
    resolved = out_dir.resolve()
    if resolved.is_relative_to(source.parent.resolve()) or resolved.is_relative_to(get_raw_dir().resolve()):
        raise ExtractionError("Output directory must not be inside the raw source folder or data/raw/.")
    if cfg.max_ways and resolved == DEFAULT_OUT_DIR.resolve():
        raise ExtractionError("max_ways produces a truncated dataset; choose a different out_dir for it.")
    if out_dir.exists() and any(out_dir.iterdir()) and not cfg.overwrite:
        raise ExtractionError(f"Output directory {out_dir} already contains files; pass overwrite=True "
                              "(--overwrite) to replace it.")

    started = dt.datetime.now(dt.timezone.utc)
    t0 = time.perf_counter()
    extraction_id = started.strftime("%Y%m%dT%H%M%SZ")
    source_ref = _rel(source)
    inspection = inspect_pbf(source, mode="full")
    if not inspection.get("scan_complete"):
        raise ExtractionError(f"PBF could not be fully inspected: {inspection.get('parse_errors')}")
    promoted = choose_promoted_keys(inspection, cfg.promote_min_coverage_pct)
    hw_total = inspection["highway_ways"]
    with_version = inspection.get("highway_ways_with_version", 0) > 0
    with_timestamp = inspection.get("highway_way_timestamp_range", [None])[0] is not None
    schema = build_schema(promoted, with_version, with_timestamp)
    need_index = inspection["entity_counts"]["nodes"] * INDEX_BYTES_PER_NODE
    free = _temp_dir_free_bytes()
    if free < need_index * 1.25:
        raise ExtractionError(f"Not enough free disk space in the temp folder for the node-location index: need "
                              f"~{need_index / 2**30:.1f} GiB (+25% margin), have {free / 2**30:.1f} GiB.")

    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)

    part_meta = {"extraction_id": extraction_id, "source_pbf": source_ref,
                 "source_replication_timestamp": inspection.get("header_options", {}).get("osmosis_replication_timestamp"),
                 "extractor_version": EXTRACTOR_VERSION}
    buf = _ChunkBuffer(promoted, with_version, with_timestamp)
    parts: list[dict[str, Any]] = []
    hw_counts: Counter = Counter()
    status_counts: Counter = Counter()
    status_by_highway: dict[str, Counter] = {}
    mem_samples: list[dict[str, float | None]] = []
    seen = 0
    truncated = False

    def flush() -> None:
        if not len(buf):
            return
        table = buf.to_table(schema, source_ref, extraction_id)
        parts.append(_write_part(table, partial / f"part-{len(parts):05d}.parquet", part_meta, cfg.compression))
        mem = _memory_mb()                    # sampled while buffer and table are still alive
        mem_samples.append(mem)
        del table
        buf.reset()
        log.info("wrote part %d (%d rows total so far): working set %s MB, private %s MB, peak private %s MB",
                 len(parts), seen, mem["working_set"], mem["private"], mem["peak_private"])

    bar = None
    if cfg.progress:
        from tqdm import tqdm

        bar = tqdm(total=hw_total, desc="Extracting highway ways", unit="way", file=sys.stderr, mininterval=2)
    index = fp = None
    index_stats: dict[str, Any] = {}
    try:
        index = osmium.index.create_map(NODE_INDEX_SPEC)
        fp = (osmium.FileProcessor(str(source), osmium.osm.NODE | osmium.osm.WAY)
              .with_locations(index)
              .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
              .with_filter(osmium.filter.KeyFilter("highway")))
        for w in fp:
            status = buf.add(w)
            hv = buf.highway[-1]
            hw_counts[hv] += 1
            status_counts[status] += 1
            if status != STATUS_COMPLETE:
                status_by_highway.setdefault(hv, Counter())[status] += 1
            seen += 1
            if bar is not None and seen % 10_000 == 0:
                bar.update(10_000)
            if len(buf) >= cfg.chunk_rows:
                flush()
            if cfg.max_ways and seen >= cfg.max_ways:
                truncated = True
                break
        flush()
        # For sparse_file_array this is the size of the on-disk (memory-mapped) index, 16 bytes per node.
        index_stats = {"node_index_bytes": int(index.used_memory())}
    except ExtractionError:
        raise
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(partial, ignore_errors=True)
        raise ExtractionError(f"Extraction failed after {seen:,} ways: {type(exc).__name__}: {exc}") from exc
    finally:
        if bar is not None:
            bar.update(seen % 10_000)
            bar.close()
        fp = index = None

    verification = {"expected_highway_ways": hw_total, "written": seen}
    if not truncated:
        expected_classes = inspection.get("highway_tag_values", {})
        if seen != hw_total or dict(hw_counts) != expected_classes:
            diff = {k: (expected_classes.get(k, 0), hw_counts.get(k, 0)) for k in set(expected_classes) | set(hw_counts)
                    if expected_classes.get(k, 0) != hw_counts.get(k, 0)}
            raise ExtractionError(f"Verification failed: wrote {seen:,} highway ways, inspection counted "
                                  f"{hw_total:,}; per-class differences (expected, written): {dict(list(diff.items())[:10])}. "
                                  f"Partial output left in {partial} for diagnosis; nothing was published.")
        verification["counts_match_inspection"] = True
    finished = dt.datetime.now(dt.timezone.utc)
    manifest = {
        "extraction_id": extraction_id,
        "extractor": {"module": "src.data.preprocessing.road_extraction", "version": EXTRACTOR_VERSION,
                      **osmium_versions()},
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": finished.isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "complete": not truncated,
        "source": {"path": source_ref, "size_bytes": source.stat().st_size,
                   "header_bounds_wgs84": inspection.get("header_bounds_wgs84"),
                   "header_options": inspection.get("header_options"),
                   "entity_counts": inspection.get("entity_counts"), **cfg.extra_metadata},
        "selection": {"rule": "every OSM way with a 'highway' tag (any value); relations and nodes are not "
                              "extracted as features", "highway_ways_in_source": hw_total},
        "schema": {"columns": [{"name": f.name, "type": str(f.type)} for f in schema],
                   "promoted_tag_keys": promoted,
                   "promote_min_coverage_pct": cfg.promote_min_coverage_pct,
                   "crs": "OGC:CRS84 (WGS84 lon/lat)", "geometry_encoding": "WKB LineString",
                   "geoparquet_version": GEOPARQUET_VERSION},
        "counts": {"ways_written": seen, "highway_classes": dict(hw_counts.most_common()),
                   "geometry_status": dict(status_counts),
                   "non_complete_geometry_by_highway": {k: dict(v) for k, v in status_by_highway.items()}},
        "processing": {"chunk_rows": cfg.chunk_rows,
                       "node_location_index": f"{NODE_INDEX_SPEC} (anonymous temporary file, memory-mapped, "
                                              "removed by the OS when the process exits)",
                       **index_stats, "memory_mb_at_end": _memory_mb(),
                       "memory_mb_per_part": mem_samples,
                       "peak_private_mb": max([m["peak_private"] or 0 for m in mem_samples] + [0]) or None,
                       "peak_working_set_mb": max([m["peak_working_set"] or 0 for m in mem_samples] + [0]) or None,
                       "parts_written": len(parts)},
        "verification": verification,
        "parts": parts,
        "total_output_bytes": sum(p["size_bytes"] for p in parts),
    }
    (partial / "_manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    backup = None
    if out_dir.exists():                      # never delete the previous output before the new one is in place
        backup = out_dir.with_name(out_dir.name + ".previous")
        if backup.exists():
            shutil.rmtree(backup)
        out_dir.rename(backup)
    partial.rename(out_dir)
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)
    log.info("Extraction %s finished: %d ways in %d parts -> %s", extraction_id, seen, len(parts), out_dir)
    return manifest
