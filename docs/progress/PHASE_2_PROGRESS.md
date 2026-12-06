# Phase 2 Progress — Project Foundation & Data Management

**Status as of 2026-11-10:** foundation complete. Waiting for manually downloaded datasets.

## Completed

### Environment
- [x] Inspected the system Python. 3.14.0 is the default, and 3.11.9 is also installed.
- [x] Chose **Python 3.11.9** for the project venv (see the decision log below).
- [x] Created the virtual environment `.venv/`.
- [x] Pinned and installed dependencies (`requirements.txt`). All imports verified.
- [x] Verified GDAL 3.9 / PROJ 9.4 (EPSG:32643 resolves) and the CUDA-enabled XGBoost build (RTX 4050).

### Project structure
- [x] Created the modular folder structure (data / notebooks / src / models / scripts / configs / docs / tests / logs).
- [x] Added `__init__.py` packages in `src/` and `tests/`, and `.gitkeep` in folders that start empty.
- [x] Created `.gitignore`. It excludes datasets, models, logs, generated reports, `.env` and the venv.
- [x] Created `.env.example`.
- [x] Created the category registry `configs/dataset_categories.yaml` (single source of truth) and the tool settings `configs/settings.yaml`.

### Dataset management
- [x] `docs/datasets/DATASET_GUIDE.md`: the placement guide for all 9 categories.
- [x] `docs/datasets/DATASET_REQUIREMENTS.md`: requirements with priorities, integration rules and project units.
- [x] `docs/datasets/DATASET_CATALOG.csv`: an empty template with the 16 required fields.
- [x] `docs/datasets/CATALOG_README.md`: how to maintain the catalog.
- [x] A `_FOLDER_GUIDE.md` in each `data/raw/<category>/` folder, generated from the YAML.

### Tooling
- [x] Inspection engine and `scripts/inspect_datasets.py`. Supports CSV/TSV, Excel, JSON/JSONL, Parquet/GeoParquet, NetCDF (incl. groups), GeoJSON/Shapefile/GeoPackage, GraphML, OSM XML, OSM PBF (header only), GeoTIFF/ASCII/DEM rasters, XML, images (as collections) and archives (listing only).
- [x] Validation engine and `scripts/validate_datasets.py`. Covers readability, missing values, duplicates, invalid numbers, coordinates, timestamps, units, dtype consistency and geospatial checks, plus cross-dataset compatibility analysis.
- [x] Markdown + JSON reports in `docs/datasets/reports/`.
- [x] `scripts/check_environment.py` and the `main.py` CLI (`inspect`, `validate`, `check`, `env`).
- [x] Test suite (`tests/`): 12 tests, all passing, using only temporary files.
- [x] Ran both tools against the empty `data/raw/` with success.

### Improvements (2026-11-11)
- [x] **Folder-level inspection.** Every file of a collection is inspected and validated. The report shows total / OK / failed / not-parsed / skipped counts and compares schemas, dtypes and date formats across the files. An optional sampling mode (`--sample-collections N` or `collection_mode: sample`) lists every skipped file with its reason.
- [x] **Per-file read overrides** (`configs/read_overrides.yaml`, `src/data/read_config.py`): delimiter, encoding, header row, skip rows, Excel sheet, decimal and thousands separators, NA values. These apply in both inspection and validation. Invalid entries are reported and ignored.
- [x] **Raw-data checksums** (`src/data/checksums.py`, `python main.py checksums record|verify`). A SHA-256 manifest in `docs/datasets/raw_checksums.csv` detects changed, missing, new and duplicate files. Changes are never accepted silently.
- [x] **Catalog integration** (`src/data/catalog.py`, `python main.py catalog`). New `raw_path` and `expected_columns` columns link files to datasets. The check covers unique IDs, incomplete provenance, unregistered files and multi-file datasets. The catalog is read-only for the tools.
- [x] **Multi-file dataset consistency** (`src/data/consistency.py`). It compares schemas and dtypes and detects inconsistent date formats and day/month order, missing expected columns and duplicate files. It produces a collection-level summary.
- [x] Test suite extended to 31 tests (12 original + 19 new), all passing.

## Pending — Phase 2 (requires your manual action)

- [ ] Download and place the road network (OSM extract or GraphML for Bengaluru) → `data/raw/road_network/`
- [ ] Download and place traffic data → `data/raw/traffic/`
- [ ] Download and place vehicle specifications (incl. EV) → `data/raw/vehicle/`
- [ ] Download and place fuel-consumption data → `data/raw/fuel_consumption/`
- [ ] Download and place emission factors (+ grid emission factor for EVs) → `data/raw/emissions/`
- [ ] Download and place air-quality data (CPCB/KSPCB stations, + station metadata) → `data/raw/air_quality/`
- [ ] Download and place weather data → `data/raw/weather/`
- [ ] Download and place a DEM covering the study area → `data/raw/elevation/`
- [ ] Fill one `DATASET_CATALOG.csv` row per dataset (including `raw_path`)
- [ ] Run `python main.py checksums record` after each download, and commit `docs/datasets/raw_checksums.csv`
- [ ] Run `python main.py check` and review both reports
- [ ] Confirm the units, CRS and time zone of every dataset from its documentation

## Next phases (not started — intentionally)

- Phase 3: data cleaning & harmonisation (`src/data/preprocessing/`). This covers CRS reprojection, unit conversion, time alignment and vehicle-class mapping tables → `data/processed/`.
- Phase 4: feature engineering (segment-level features: gradient, congestion, emissions).
- Phase 5: ML models (RF, Gradient Boosting, XGBoost) with evaluation and comparison.
- Phase 6: routing (Dijkstra / A*) and multi-objective optimisation (fastest / eco / balanced).
- Phase 7: backend API (Flask or FastAPI), plus evaluation and documentation.

## Decision log

| Decision | Reason |
|---|---|
| Python 3.11 rather than the system default 3.14 | 3.14 is very new. The GDAL-backed packages (pyogrio, rasterio), netCDF4 and xgboost have their most mature, tested Windows wheels for 3.11, and 3.11 is supported until Oct 2027. |
| No Flask/FastAPI yet | Backend choice is kept separate from the data pipeline, as specified. |
| pyogrio instead of Fiona | It is GeoPandas 1.x's default engine, faster, and ships GDAL inside the wheel (no separate GDAL install on Windows). |
| rasterio included | Needed to read DEM GeoTIFFs for road gradients. |
| PBF inspection uses a native block reader, not PyOsmium objects (2026-11-11) | A first PyOsmium `SimpleHandler` scan stalled at 0%: libosmium builds a Python object per entity and each costs 50-200 us here (about 23,000 nodes/s measured), i.e. hours for ~290 M nodes, and the progress bar only counted files. `src/data/loaders/pbf_blocks.py` now reads the protobuf blocks directly, in parallel, with exact results cross-checked against libosmium in the tests. PyOsmium stays for geometry extraction (`extract-roads`), where its C++ node-location index does the heavy lifting. |
| ~~No PBF parser~~ → PyOsmium 4.3.2 (2026-11-11) | Superseded. `osmium` 4.3.2 ships a native `cp311-win_amd64` wheel (libosmium 2.23.1), verified working in this venv. It streams PBF block by block in C++ and offers a disk-backed node-location index, which the 1.6 GiB India extract needs (only ~3 GB RAM free). GDAL's OSM driver (via pyogrio) was the fallback, but it drops tags not listed in its osmconf.ini into an `other_tags` string and offers no control over node-location storage. |
| pyparsing pinned to 3.2.3 | pyparsing 3.3 prints deprecation noise when matplotlib 3.9 is imported. |
| Image folders summarised as collections | Camera datasets can contain thousands of frames. One summary item keeps reports readable. |

## Known limitations / open issues

- `.7z` / `.rar` archive contents are not listed. (`.pbf` files are now fully parsed; see `docs/datasets/ROAD_NETWORK_OSM.md`.)
- Legacy `.xls` files need `pip install xlrd`, which is not installed by default.
- Coordinate, timestamp, unit and non-negativity detection uses column-name patterns plus value tests. These heuristics are labelled in the reports and must be confirmed manually.
- Duplicate counts for files above `large_file_mb` (250 MB) are hash-based approximations.
- Date-format comparison uses format "shapes" (e.g. `9/9/Y` vs `Y-9-9`) and day/month evidence (a value > 12). Files whose dates never exceed 12 are reported as "undetermined" order.
- Collection consistency compares files within one folder. Catalog datasets compare all files matched by `raw_path`. Same-type files in different folders are only compared when one catalog entry covers them.
- Full collection inspection costs about 13 ms per small CSV (about 15 ms to validate). Use `--sample-collections` for collections of tens of thousands of files.
- The project folder is inside OneDrive. Large datasets will be synced to the cloud, and syncing can lock files during scans. Consider excluding `data/` from sync, or moving the project out of OneDrive.
- The Git repository root is currently the whole user folder (`C:\Users\basu1`), not this project.
