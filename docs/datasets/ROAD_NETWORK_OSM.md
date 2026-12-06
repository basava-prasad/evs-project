# Road network - OpenStreetMap India extract (RN-001)

Everything below was **measured from the file** (scan 2026-11-11T12:46:50, `python main.py inspect`) or copied from
the Geofabrik source page on 2026-11-11. Nothing is assumed. Catalog row: `RN-001` in `DATASET_CATALOG.csv`.

## 1. Provenance

| Item | Value |
|---|---|
| Source | Geofabrik GmbH regional extract of OpenStreetMap |
| Source page | https://download.geofabrik.de/asia/india.html |
| File | `data/raw/road_network/india-latest.osm.pbf` (never modified; 1,714,622,832 bytes = 1.60 GiB) |
| Downloaded | 2026-11-11 |
| Data currency | "contains all OSM data up to 2026-11-09T21:22:17Z" (Geofabrik page); identical to the PBF header's `osmosis_replication_timestamp` (sequence 4962) |
| License | **ODbL 1.0** - the Geofabrik page footer reads "License: ODbL 1.0" (http://opendatacommons.org/licenses/odbl/) |
| Required attribution (as worded on the page) | "Data processed by Geofabrik GmbH and created by OpenStreetMap Contributors" |
| Generator | `osmium/1.16.0` |
| PBF features | required: OsmSchema-V0.6, DenseNodes; optional: Sort.Type_then_ID |

ODbL obligations (attribution, share-alike for derived databases) were **not** reviewed in legal detail; confirm them
before publishing any derived dataset. The licence name and attribution text above are as stated by the source.

## 2. What is in the file (full scan, all 36,556 data blocks)

| Entity | Count |
|---|---|
| Nodes | 262,069,188 |
| Ways | 30,165,635 |
| Relations | 206,257 |
| **Total** | **292,441,080** |

* Declared bounding box (PBF header, WGS84): lon 67.67457 .. 97.41989, lat 5.89607 .. 35.73091.
  Node coordinates were not decoded by the inspector, so the extent is the header's declaration.
* Highway-tagged ways: **10,824,037** (35.882% of all ways), 56 distinct `highway` values.
* Node references on highway ways: total 140,935,018, min 1,
  max 2000, mean 13.021;
  1 way(s) with fewer than 2 refs (no line geometry);
  26,028 closed ways.
* Highway way ids range 3,191,425 .. 1,577,261,145.
* Time: this is a **snapshot** (latest version of each object), not a time series. The last-edit timestamps of highway
  ways span 2007-10-09T23:03:29Z .. 2026-11-09T20:21:10Z; that is edit history, not
  coverage.
* Relation types (top 10 of 71); 10,387 are `type=route` + `route=road`:

| `type` | Relations |
|---|---|
| `multipolygon` | 95,293 |
| `boundary` | 83,587 |
| `route` | 17,768 |
| `public_transport` | 3,541 |
| `restriction` | 2,683 |
| `waterway` | 1,061 |
| `route_master` | 899 |
| `site` | 289 |
| `tracks` | 225 |
| `superroute` | 219 |

### 2.1 `highway` values (all kept; none discarded)

| `highway` | Ways | % of highway ways |
|---|---|---|
| `residential` | 6,708,612 | 61.9788 |
| `unclassified` | 1,225,620 | 11.3231 |
| `service` | 1,036,923 | 9.5798 |
| `track` | 622,937 | 5.7551 |
| `tertiary` | 440,116 | 4.0661 |
| `trunk` | 142,276 | 1.3144 |
| `secondary` | 139,683 | 1.2905 |
| `path` | 112,070 | 1.0354 |
| `primary` | 105,361 | 0.9734 |
| `footway` | 85,142 | 0.7866 |
| `living_street` | 84,906 | 0.7844 |
| `trunk_link` | 24,005 | 0.2218 |
| `motorway` | 20,022 | 0.1850 |
| `steps` | 15,293 | 0.1413 |
| `construction` | 11,577 | 0.1070 |
| `primary_link` | 10,318 | 0.0953 |
| `tertiary_link` | 8,963 | 0.0828 |
| `road` | 8,378 | 0.0774 |
| `secondary_link` | 6,715 | 0.0620 |
| `pedestrian` | 4,941 | 0.0456 |
| `motorway_link` | 4,603 | 0.0425 |
| `cycleway` | 2,097 | 0.0194 |
| `corridor` | 824 | 0.0076 |
| `busway` | 680 | 0.0063 |
| `services` | 582 | 0.0054 |
| `proposed` | 352 | 0.0033 |
| `bridleway` | 348 | 0.0032 |
| `platform` | 259 | 0.0024 |
| `rest_area` | 128 | 0.0012 |
| `bus_stop` | 105 | 0.0010 |
| `raceway` | 96 | 0.0009 |
| `bus_guideway` | 41 | 0.0004 |
| `elevator` | 27 | 0.0002 |
| `planned` | 6 | 0.0001 |
| `escape` | 4 | 0.0000 |
| `traffic_island` | 3 | 0.0000 |
| `crossing` | 2 | 0.0000 |
| `classification` | 2 | 0.0000 |
| `yes` | 2 | 0.0000 |
| `P` | 2 | 0.0000 |
| `tsec` | 1 | 0.0000 |
| `Sri Lakshmi Apartments` | 1 | 0.0000 |
| `U` | 1 | 0.0000 |
| `emergency_access_point` | 1 | 0.0000 |
| `disused` | 1 | 0.0000 |
| `NH 709A` | 1 | 0.0000 |
| `NH 44` | 1 | 0.0000 |
| `bridge` | 1 | 0.0000 |
| `Ganga Expressway, UP` | 1 | 0.0000 |
| `ap` | 1 | 0.0000 |
| `stop` | 1 | 0.0000 |
| `private` | 1 | 0.0000 |
| `junction` | 1 | 0.0000 |
| `separator` | 1 | 0.0000 |
| `traffic_sign` | 1 | 0.0000 |
| `escalator` | 1 | 0.0000 |

Standard road classes dominate. The tail contains non-road and malformed values (e.g. `platform`, `bus_stop`,
`proposed`, and free-text entries such as `NH 44`, `yes`). They are **kept** in the extraction so nothing is silently
lost; filter them in feature engineering, where the decision can be documented.

### 2.2 Tag keys on highway ways

1,179 distinct keys. Coverage = share of the 10,824,037 highway ways carrying the key
(top 30; the cache JSON holds the top 200):

| Key | Coverage % |
|---|---|
| `highway` | 100.0 |
| `source` | 49.563 |
| `surface` | 9.416 |
| `oneway` | 3.943 |
| `layer` | 3.839 |
| `bridge` | 3.7 |
| `access` | 3.519 |
| `name` | 3.178 |
| `ref` | 2.629 |
| `lanes` | 1.926 |
| `ref:old` | 0.976 |
| `maxspeed` | 0.817 |
| `source:surface` | 0.383 |
| `sidewalk` | 0.363 |
| `motorroad` | 0.344 |
| `service` | 0.337 |
| `import` | 0.308 |
| `bicycle` | 0.295 |
| `name:kn` | 0.295 |
| `foot` | 0.295 |
| `dual_carriageway` | 0.238 |
| `lit` | 0.234 |
| `lane_markings` | 0.21 |
| `name:etymology:wikidata` | 0.208 |
| `motor_vehicle` | 0.192 |
| `smoothness` | 0.184 |
| `tunnel` | 0.179 |
| `int_ref` | 0.178 |
| `name:ur` | 0.169 |
| `name:hi` | 0.167 |

Important for modelling: `maxspeed` is present on only 0.817% and `lanes` on 1.926% of highway ways, so speed limits
and lane counts cannot be taken from OSM alone for most of India.

## 3. Validation (`python main.py validate`)

Status **WARNING**, 0 errors. The only warning: 1 highway way has fewer than 2 node references (no line geometry).
Coordinates: header extent is valid WGS84. Study-area coverage check (Bengaluru bbox) reports 100% inside the extent.

## 4. Inspection tooling (how the numbers were produced)

* `src/data/loaders/pbf_blocks.py` reads the PBF block by block (native protobuf walk), in parallel; one decompressed
  block per worker is in memory. Results are cross-checked against libosmium in `tests/test_osm_pbf.py`.
* Full scan of this file: 53.5 s with 8 workers, peak 386.8 MB across all processes.
  The earlier PyOsmium per-object approach ran at ~23,000 nodes/s (hours) and was replaced.
* Result is cached in `data/interim/road_network/pbf_inspection/`; `inspect` then `validate` scans once.

## 5. Extraction to GeoParquet (`python main.py extract-roads`)

**Status: benchmarked, full extraction NOT yet run** (awaiting approval of the estimate in section 5.3).

### 5.1 Design

* Engine: PyOsmium. libosmium resolves node coordinates through a **disk-backed** `sparse_file_array` index (16 bytes
  per node = 3.91 GiB in the system temp folder, deleted by the OS when the process ends). Nodes are
  never held as Python objects; C++ filters pass only `highway` ways to Python.
* Output: `data/interim/road_network/osm_highways/part-NNNNN.parquet` (100,000 ways per part by default) plus
  `_manifest.json`. Written to `osm_highways.partial/` first and renamed only after verification; an existing output is
  renamed aside, never deleted before the new one is in place.
* Verification gate: the number of ways written, **and the count of every `highway` value**, must equal the inspection
  result above, otherwise nothing is published.
* Geometry: WKB `LineString`, OGC:CRS84 (lon/lat), `bbox` struct column (GeoParquet 1.1 covering). Ways with unresolved
  nodes keep their row with `geometry` NULL and `geometry_status = incomplete_missing_node_locations`; ways with
  fewer than 2 nodes get `too_few_nodes`.

### 5.2 Schema (from the benchmark manifest; promoted tag columns = keys on >= 1% of highway ways)

`osm_way_id` int64 | `osm_version` int32 | `osm_timestamp` timestamp[s, UTC] | `highway` string | promoted tags (strings,
original values, no parsing): `access, bridge, lanes, layer, name, oneway, ref, source, surface` | `tags` map<string,string>
(**all** original tags) | `node_refs` list<int64> | `n_node_refs`, `n_missing_locations` int32 | `is_closed` bool |
`geometry_status` dictionary | `bbox` struct(xmin, ymin, xmax, ymax) | `geometry` WKB | `source_pbf`, `extraction_id`
dictionary.

### 5.3 Benchmark and estimate (measured 2026-11-11; 12 logical CPUs, 15.6 GB RAM, ~3 GB typically free)

Measured by a real, truncated run (`--max-ways 600000`, output deleted afterwards) on this file:

| Measure | Result |
|---|---|
| Node-location index | 4,193,107,008 bytes (= 262,069,188 nodes x 16 B), built at 5.7-7.5 M nodes/s, ~35-45 s |
| Per-way cost with geometry | ~262 us/way (500,000 ways after the first chunk took 131 s) |
| Private memory | 0.98-1.09 GB steady, **1.35 GB peak**, flat across 6 chunks (no growth) |
| Working set | grows to 3.7 GB because the index file is memory-mapped; file-backed and evictable |
| Output | 344 bytes/way (zstd) - 196.8 MB for 600,000 ways |
| Geometry | 600,000 of 600,000 complete in the sample (the sample is the lowest way ids only) |

Estimate for all 10,824,037 ways (`python main.py extract-roads --estimate`): **~48 min** (plan for 45-75 min), peak private
memory **~1.3 GB**, **~3.5 GiB** output (plan for up to ~4.5 GiB), **3.9 GiB** temporary disk. Free space on C: was 163 GiB.
The sample covers the oldest way ids only, so later ways (more tags, more nodes) may be somewhat slower and larger.

## 6. Limitations

* One highway way has fewer than 2 node references; one malformed way is expected to be reported `too_few_nodes`.
* The scan reports key coverage for the top 200 of 1,179 keys; all keys are still stored in the `tags` map on extraction.
* OSM values (`maxspeed`, `lanes`, `surface`...) are free text; no unit normalisation is done here.
* The extraction is single-process and not resumable: an interrupted run must be restarted (the partial folder is replaced).
* Node-level attributes (traffic signals, crossings, elevation) are not extracted.

## 7. Reproduce

```
python main.py inspect --category road_network      # ~1 min, cached afterwards
python main.py validate --category road_network
python main.py extract-roads --estimate             # dry run: runtime / memory / disk
python main.py extract-roads                        # full extraction (after approval)
python -m pytest -q
```
