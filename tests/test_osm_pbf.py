"""Tests for OSM PBF inspection and highway extraction.

Every PBF used here is generated with ``osmium.SimpleWriter`` inside pytest's
temporary directory. Nothing is written to data/raw/ (or anywhere in data/).

Run:  python -m pytest -q tests/test_osm_pbf.py
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

osmium = pytest.importorskip("osmium")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from src.data.inspection import run_inspection  # noqa: E402
from src.data.loaders import osm_pbf  # noqa: E402
from src.data.preprocessing import road_extraction as rx  # noqa: E402
from src.data.validators.validator import run_validation  # noqa: E402

TS = dt.datetime(2024, 5, 1, 12, 0, tzinfo=dt.timezone.utc)

# Nodes around Bengaluru (lon, lat). Node 99 is referenced by a way but NOT written (missing location).
NODES = {1: (77.50, 12.90), 2: (77.51, 12.91), 3: (77.52, 12.92), 4: (77.53, 12.93),
         5: (77.54, 12.94), 6: (77.55, 12.95)}
WAYS = [
    # id, node refs, tags
    (100, [1, 2, 3], {"highway": "primary", "name": "MG Road", "lanes": "4", "oneway": "yes",
                      "maxspeed": "50", "surface": "asphalt"}),
    (101, [3, 4], {"highway": "residential", "name": "1st Cross"}),
    (102, [4, 5], {"highway": "service", "service": "driveway"}),
    (103, [5, 6], {"highway": "track", "tracktype": "grade2"}),
    (104, [1, 99, 2], {"highway": "tertiary"}),               # incomplete: node 99 missing
    (105, [6], {"highway": "footway"}),                        # degenerate: single node
    (106, [2, 3, 4, 2], {"highway": "pedestrian", "area": "yes"}),  # closed way
    (107, [1, 2, 3], {"highway": "some_rare_value"}),          # unusual value must not be dropped
    (200, [1, 2, 3, 1], {"building": "yes"}),                  # not a road
    (201, [4, 5], {"waterway": "stream"}),                     # not a road
]


def write_pbf(path: Path, nodes=NODES, ways=WAYS, relations: bool = True) -> Path:
    from osmium.osm.mutable import Node, Relation, Way

    w = osmium.SimpleWriter(str(path))
    try:
        for nid, (lon, lat) in sorted(nodes.items()):
            tags = {"highway": "traffic_signals"} if nid == 3 else {}
            w.add_node(Node(id=nid, location=(lon, lat), tags=tags, version=1, timestamp=TS))
        for wid, refs, tags in ways:
            w.add_way(Way(id=wid, nodes=refs, tags=tags, version=2, timestamp=TS))
        if relations:
            w.add_relation(Relation(id=500, members=[("w", 100, "")], tags={"type": "route", "route": "road"},
                                    version=1, timestamp=TS))
    finally:
        w.close()
    return path


@pytest.fixture()
def pbf(tmp_path: Path) -> Path:
    (tmp_path / "source").mkdir()
    return write_pbf(tmp_path / "source" / "sample.osm.pbf")


def extract(pbf: Path, tmp_path: Path, **kw) -> dict:
    cfg = rx.ExtractionConfig(source=pbf, out_dir=tmp_path / "out" / "highways", progress=False, **kw)
    return rx.extract_roads(cfg)


def read_output(tmp_path: Path):
    import pandas as pd

    files = sorted((tmp_path / "out" / "highways").glob("part-*.parquet"))
    return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True), files


# =============================================================================
# Inspection
# =============================================================================
def test_pbf_full_inspection_counts(pbf: Path):
    d = osm_pbf.inspect_pbf(pbf, mode="full", use_cache=False)
    assert d["inspection_mode"] == "full" and d["scan_complete"] and d["parse_errors"] == []
    assert d["entity_counts"] == {"nodes": 6, "ways": 10, "relations": 1, "total": 17}
    assert d["highway_ways"] == 8
    assert d["highway_tag_values"]["primary"] == 1 and d["highway_tag_values"]["some_rare_value"] == 1
    assert "building" not in d["highway_way_tag_keys"]
    assert d["highway_way_tag_keys"]["name"] == 2
    assert d["relation_types"] == {"route": 1} and d["road_route_relations"] == 1
    assert d["highway_way_node_refs"]["ways_with_fewer_than_2_refs"] == 1
    assert d["highway_way_node_refs"]["closed_ways"] == 1
    assert d["highway_way_timestamp_range"][0].startswith("2024-05-01")


def test_pbf_header_only_is_distinguished(pbf: Path):
    d = osm_pbf.inspect_pbf(pbf, mode="header")
    assert d["inspection_mode"] == "header_only" and d["scan_complete"] is False
    assert "entity_counts" not in d


def test_corrupt_pbf_reports_error(tmp_path: Path):
    bad = tmp_path / "bad.osm.pbf"
    bad.write_bytes(b"\x00\x00\x00\x0d\n\tOSMHeader" + b"garbage" * 100)
    d = osm_pbf.inspect_pbf(bad, mode="full", use_cache=False, progress=False)
    assert d["scan_complete"] is False and d["parse_errors"]       # reported, not raised
    assert d["inspection_mode"] in ("failed", "full_incomplete")


def test_truncated_pbf_reports_error(pbf: Path, tmp_path: Path):
    cut = tmp_path / "cut.osm.pbf"
    data = pbf.read_bytes()
    cut.write_bytes(data[: len(data) - 20])
    d = osm_pbf.inspect_pbf(cut, mode="full", use_cache=False, progress=False)
    assert d["scan_complete"] is False and any("truncated" in e for e in d["parse_errors"])


def test_inspection_and_validation_integration(tmp_path: Path):
    raw = tmp_path / "raw"
    (raw / "road_network").mkdir(parents=True)
    write_pbf(raw / "road_network" / "x.osm.pbf")
    insp = run_inspection(raw, progress=False, catalog_path=tmp_path / "c.csv",
                          manifest_path=tmp_path / "m.csv", overrides_path=tmp_path / "o.yaml")
    rec = next(r for r in insp["records"] if r["kind"] == "osm_pbf")
    assert rec["status"] in ("OK", "WARNING") and rec["status"] != "NOT_PARSED"
    assert rec["details"]["highway_ways"] == 8

    val = run_validation(raw, progress=False, overrides_path=tmp_path / "o.yaml")
    vrec = next(r for r in val["records"] if r["kind"] == "osm_pbf")
    assert vrec["status"] != "SKIPPED"
    assert any(i["check"] == "readability" and i["severity"] == "PASS" for i in vrec["issues"])


def test_corrupt_pbf_is_error_in_validation(tmp_path: Path):
    raw = tmp_path / "raw"
    (raw / "road_network").mkdir(parents=True)
    (raw / "road_network" / "bad.osm.pbf").write_bytes(b"\x00\x00\x00\x0d\n\tOSMHeader" + b"xx" * 200)
    val = run_validation(raw, progress=False, overrides_path=tmp_path / "o.yaml")
    assert val["records"][0]["status"] == "ERROR"


# =============================================================================
# Extraction
# =============================================================================
def test_highway_filtering_and_classes(pbf: Path, tmp_path: Path):
    m = extract(pbf, tmp_path)
    df, _ = read_output(tmp_path)
    assert set(df["osm_way_id"]) == {100, 101, 102, 103, 104, 105, 106, 107}  # buildings/waterways excluded
    assert m["counts"]["ways_written"] == 8
    assert m["counts"]["highway_classes"] == {"primary": 1, "residential": 1, "service": 1, "track": 1,
                                              "tertiary": 1, "footway": 1, "pedestrian": 1,
                                              "some_rare_value": 1}


def test_missing_and_degenerate_geometry(pbf: Path, tmp_path: Path):
    m = extract(pbf, tmp_path)
    df, _ = read_output(tmp_path)
    df = df.set_index("osm_way_id")
    assert df.loc[104, "geometry_status"] == rx.STATUS_INCOMPLETE
    assert df.loc[104, "geometry"] is None and df.loc[104, "n_missing_locations"] == 1
    assert list(df.loc[104, "node_refs"]) == [1, 99, 2]          # refs preserved even without geometry
    assert df.loc[105, "geometry_status"] == rx.STATUS_TOO_FEW and df.loc[105, "geometry"] is None
    assert df.loc[100, "geometry_status"] == rx.STATUS_COMPLETE
    assert bool(df.loc[106, "is_closed"]) is True
    assert m["counts"]["geometry_status"] == {"complete": 6, rx.STATUS_INCOMPLETE: 1, rx.STATUS_TOO_FEW: 1}


def test_attribute_and_geometry_preservation(pbf: Path, tmp_path: Path):
    import shapely

    extract(pbf, tmp_path, promote_min_coverage_pct=20.0)
    df, _ = read_output(tmp_path)
    row = df.set_index("osm_way_id").loc[100]
    assert dict(row["tags"]) == WAYS[0][2]                         # every tag kept losslessly
    assert row["name"] == "MG Road"                                # promoted: on 2/8 = 25% of highway ways
    assert "surface" not in df.columns                             # 1/8 = 12.5% < 20%: only in 'tags'
    assert dict(row["tags"])["surface"] == "asphalt"
    assert row["osm_version"] == 2 and row["osm_timestamp"].year == 2024
    geom = shapely.from_wkb(row["geometry"])
    assert list(geom.coords) == [NODES[1], NODES[2], NODES[3]]
    assert row["bbox"]["xmin"] == pytest.approx(77.50) and row["bbox"]["ymax"] == pytest.approx(12.92)
    assert row["source_pbf"].endswith("sample.osm.pbf")


def test_promotion_threshold_from_source(pbf: Path, tmp_path: Path):
    m = extract(pbf, tmp_path, promote_min_coverage_pct=20.0)
    # name appears on 2 of 8 highway ways (25%), every other key on at most 1 (12.5%).
    assert m["schema"]["promoted_tag_keys"] == ["name"]


def test_output_is_valid_chunked_geoparquet(pbf: Path, tmp_path: Path):
    import geopandas as gpd

    m = extract(pbf, tmp_path, chunk_rows=3)
    df, files = read_output(tmp_path)
    assert len(files) == 3 and [p["rows"] for p in m["parts"]] == [3, 3, 2]
    meta = pq.read_metadata(files[0]).metadata
    geo = json.loads(meta[b"geo"])
    assert geo["primary_column"] == "geometry" and geo["columns"]["geometry"]["encoding"] == "WKB"
    gdf = gpd.read_parquet(files[0])
    assert gdf.crs == "OGC:CRS84" and len(gdf) == 3  # GeoParquet default CRS: WGS84 lon/lat
    manifest = json.loads((tmp_path / "out" / "highways" / "_manifest.json").read_text())
    assert manifest["complete"] is True and manifest["counts"]["ways_written"] == 8
    assert not (tmp_path / "out" / "highways.partial").exists()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["highways"]  # no stray files


def test_source_is_untouched(pbf: Path, tmp_path: Path):
    before = (pbf.stat().st_size, pbf.read_bytes())
    extract(pbf, tmp_path)
    assert (pbf.stat().st_size, pbf.read_bytes()) == before


def test_error_handling(pbf: Path, tmp_path: Path):
    with pytest.raises(rx.ExtractionError, match="not found"):
        extract(tmp_path / "missing.osm.pbf", tmp_path)
    with pytest.raises(rx.ExtractionError, match="chunk_rows"):
        extract(pbf, tmp_path, chunk_rows=0)
    with pytest.raises(rx.ExtractionError, match="raw source folder"):
        rx.extract_roads(rx.ExtractionConfig(source=pbf, out_dir=pbf.parent / "x", progress=False))
    extract(pbf, tmp_path)
    with pytest.raises(rx.ExtractionError, match="overwrite"):
        extract(pbf, tmp_path)
    extract(pbf, tmp_path, overwrite=True)
    bad = tmp_path / "bad.osm.pbf"
    bad.write_bytes(b"\x00\x00\x00\x0d\n\tOSMHeader" + b"xx" * 200)
    with pytest.raises(Exception):
        extract(bad, tmp_path / "b")
    assert not (tmp_path / "b" / "out" / "highways").exists()


def test_memory_conscious_design(pbf: Path, tmp_path: Path, monkeypatch):
    """Chunks are flushed and released (buffer never exceeds chunk_rows) and the
    node index is disk-backed (sparse_file_array), not an in-memory map."""
    sizes: list[int] = []
    real_to_table = rx._ChunkBuffer.to_table

    def spy(self, *a, **k):
        sizes.append(len(self))
        return real_to_table(self, *a, **k)

    monkeypatch.setattr(rx._ChunkBuffer, "to_table", spy)
    created: list[str] = []
    real_create = osmium.index.create_map
    monkeypatch.setattr(osmium.index, "create_map", lambda spec: created.append(spec) or real_create(spec))
    m = extract(pbf, tmp_path, chunk_rows=2)
    assert max(sizes) <= 2 and sum(sizes) == 8
    assert created == ["sparse_file_array"]  # disk-backed, not an in-memory map
    assert m["processing"]["node_location_index"].startswith("sparse_file_array")
    assert m["processing"]["node_index_bytes"] >= 16 * len(NODES)


def test_large_file_cache_only_for_big_files(pbf: Path, tmp_path: Path):
    osm_pbf.inspect_pbf(pbf, mode="full", cache_dir=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()  # fixture is far below CACHE_MIN_BYTES


# =============================================================================
# Fast native scanner: parity with libosmium, parallelism, progress, cache, lock
# =============================================================================
def test_native_scan_matches_libosmium(pbf: Path):
    """The block reader must agree exactly with libosmium (the reference implementation)."""
    d = osm_pbf.inspect_pbf(pbf, mode="full", use_cache=False, progress=False)
    hv, keys, refs, closed, lt2, ver = {}, {}, 0, 0, 0, 0
    counts = {"nodes": 0, "ways": 0, "relations": 0}
    names = {"n": "nodes", "w": "ways", "r": "relations"}
    for o in osmium.FileProcessor(str(pbf)):
        counts[names[o.type_str()]] += 1
        if o.type_str() == "w" and "highway" in o.tags:
            hv[o.tags["highway"]] = hv.get(o.tags["highway"], 0) + 1
            for t in o.tags:
                keys[t.k] = keys.get(t.k, 0) + 1
            n = len(o.nodes)
            refs += n
            lt2 += n < 2
            closed += n >= 2 and o.nodes[0].ref == o.nodes[n - 1].ref
            ver += bool(o.version)
    assert {k: d["entity_counts"][k] for k in counts} == counts
    assert d["highway_tag_values"] == hv
    assert {k: round(100 * v / d["highway_ways"], 3) for k, v in keys.items()} == d["highway_way_tag_key_coverage_pct"]
    r = d["highway_way_node_refs"]
    assert (r["total"], r["ways_with_fewer_than_2_refs"], r["closed_ways"]) == (refs, lt2, closed)
    assert d["highway_ways_with_version"] == ver


def test_native_header_matches_libosmium(tmp_path: Path):
    path = tmp_path / "h.osm.pbf"
    header = osmium.io.Header()
    header.add_box(osmium.osm.Box(osmium.osm.Location(68.0, 6.5), osmium.osm.Location(97.5, 35.5)))
    header.set("generator", "unit-test")
    header.set("osmosis_replication_timestamp", "2026-11-09T21:22:17Z")
    header.set("osmosis_replication_sequence_number", "4962")
    header.set("osmosis_replication_base_url", "https://example.invalid/updates")
    w = osmium.SimpleWriter(str(path), 4_000_000, header)
    w.close()
    d = osm_pbf.read_header(path)
    assert d["header_bounds_wgs84"] == pytest.approx((68.0, 6.5, 97.5, 35.5))
    o = d["header_options"]
    assert o["generator"] == "unit-test" and o["osmosis_replication_timestamp"] == "2026-11-09T21:22:17Z"
    assert str(o["osmosis_replication_sequence_number"]) == "4962"
    assert o["osmosis_replication_base_url"] == "https://example.invalid/updates"
    r = osmium.io.Reader(str(path), osmium.osm.osm_entity_bits.NOTHING)
    try:
        assert r.header().get("osmosis_replication_timestamp") == o["osmosis_replication_timestamp"]
    finally:
        r.close()


def test_parallel_scan_equals_serial(pbf: Path, monkeypatch):
    serial = osm_pbf.full_scan(pbf, workers=1, progress=False)
    monkeypatch.setattr(osm_pbf, "PARALLEL_MIN_BYTES", 0)
    monkeypatch.setattr(osm_pbf, "TASK_TARGET_BYTES", 1)          # one blob per task -> several tasks
    parallel = osm_pbf.full_scan(pbf, workers=2, progress=False)
    assert parallel["scan_workers"] == 2 and serial["scan_workers"] == 1
    drop = {"scan_seconds", "scan_workers", "scan_throughput_mib_s", "peak_total_rss_mb"}
    assert {k: v for k, v in parallel.items() if k not in drop} == {k: v for k, v in serial.items() if k not in drop}


def test_progress_is_reported(pbf: Path, capsys):
    osm_pbf.full_scan(pbf, workers=1, progress=True)
    err = capsys.readouterr().err
    assert "Scanning sample.osm.pbf" in err and "100%" in err and "ways=10" in err
    osm_pbf.full_scan(pbf, workers=1, progress=False)
    assert capsys.readouterr().err == ""


def test_scan_is_blockwise_not_whole_file(pbf: Path, monkeypatch):
    """Memory design: blobs are read one at a time and tasks stay near TASK_TARGET_BYTES."""
    calls = []
    real = osm_pbf.pbf_blocks.read_blob_payload
    monkeypatch.setattr(osm_pbf.pbf_blocks, "read_blob_payload", lambda fh, ref: calls.append(ref) or real(fh, ref))
    tasks, nblobs = osm_pbf._plan_tasks(pbf)
    osm_pbf.full_scan(pbf, workers=1, progress=False)
    assert len(calls) == nblobs - 1                                   # every data blob exactly once, header skipped
    assert all(sum(e - o for o, e, _ in t) < osm_pbf.TASK_TARGET_BYTES + 10_000 for t in tasks)


def test_cache_is_reused_and_invalidated(pbf: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(osm_pbf, "CACHE_MIN_BYTES", 0)
    cache = tmp_path / "cache"
    first = osm_pbf.inspect_pbf(pbf, cache_dir=cache, progress=False)
    assert first["cache"]["used"] is False and (cache / "sample.osm.pbf.inspection.json").exists()
    assert not list(cache.glob("*.lock"))                             # lock released
    monkeypatch.setattr(osm_pbf, "full_scan", lambda *a, **k: pytest.fail("cache was not used"))
    second = osm_pbf.inspect_pbf(pbf, cache_dir=cache, progress=False)
    assert second["cache"]["used"] is True and second["entity_counts"] == first["entity_counts"]
    pbf.write_bytes(pbf.read_bytes() + b"\0")                         # file changed -> cache must not be trusted
    assert osm_pbf.load_cached(pbf, cache) is None


def test_scan_lock_detects_live_holder_and_clears_stale(tmp_path: Path):
    import subprocess
    import sys

    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        lock_path = tmp_path / "x.lock"
        lock_path.write_text(str(holder.pid))
        lock = osm_pbf._ScanLock(lock_path)
        assert lock.try_acquire() == holder.pid and lock_path.exists()   # live holder -> not acquired
    finally:
        holder.kill()
        holder.wait()
    assert lock.try_acquire() is None and lock.held                      # holder gone -> stale lock replaced
    lock.release()
    assert not lock_path.exists()


# =============================================================================
# Extraction safety: estimate, verification gate, truncated-run guard, safe swap
# =============================================================================
def test_estimate_extraction(pbf: Path, tmp_path: Path):
    e = rx.estimate_extraction(pbf, chunk_rows=1000, out_dir=tmp_path / "o")
    assert e["highway_ways"] == 8 and e["nodes"] == 6
    assert e["temp_disk_bytes_node_index"] == 6 * rx.INDEX_BYTES_PER_NODE
    assert "runtime_seconds" not in e                                  # no invented numbers without benchmark constants
    e2 = rx.estimate_extraction(pbf, 1000, tmp_path / "o", {"us_per_way": 100.0, "index_mnodes_per_s": 5.0,
                                                           "out_bytes_per_way": 500.0})
    assert e2["runtime_seconds"] == pytest.approx(6 / 5e6 + 8 * 100e-6) and e2["output_bytes"] == 4000


def test_manifest_records_verification(pbf: Path, tmp_path: Path):
    m = extract(pbf, tmp_path)
    assert m["verification"] == {"expected_highway_ways": 8, "written": 8, "counts_match_inspection": True}
    assert m["processing"]["peak_private_mb"] > 0


def test_count_mismatch_blocks_publication(pbf: Path, tmp_path: Path, monkeypatch):
    real = rx.inspect_pbf

    def lying(*a, **k):
        d = real(*a, **k)
        d["highway_ways"] += 1
        d["highway_tag_values"] = {**d["highway_tag_values"], "primary": d["highway_tag_values"]["primary"] + 1}
        return d

    monkeypatch.setattr(rx, "inspect_pbf", lying)
    with pytest.raises(rx.ExtractionError, match="Verification failed"):
        extract(pbf, tmp_path)
    assert not (tmp_path / "out" / "highways").exists()               # nothing published
    assert (tmp_path / "out" / "highways.partial").exists()           # diagnostics kept


def test_truncated_run_cannot_target_default_dir(pbf: Path):
    cfg = rx.ExtractionConfig(source=pbf, max_ways=3, progress=False)   # default out_dir
    with pytest.raises(rx.ExtractionError, match="truncated"):
        rx.extract_roads(cfg)


def test_overwrite_swaps_without_leftovers(pbf: Path, tmp_path: Path):
    extract(pbf, tmp_path)
    first = json.loads((tmp_path / "out" / "highways" / "_manifest.json").read_text())["extraction_id"]
    extract(pbf, tmp_path, overwrite=True)
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["highways"]                                       # no .previous / .partial left behind
    assert (tmp_path / "out" / "highways" / "_manifest.json").exists()
    assert first
