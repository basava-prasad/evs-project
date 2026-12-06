# EcoRoute AI — Dataset Guide

This guide explains **where every downloaded dataset belongs**, which formats are accepted, and how to check a dataset after you add it.

> **Datasets are added manually.** The project never downloads, generates or fabricates data. Paste each file exactly as downloaded into the right folder, then run the inspection.

---

## 1. Data folder layout and lifecycle

```
data/
├── raw/          <- YOU paste downloaded files here. Never edited by code. Never committed to Git.
│   ├── road_network/   traffic/   vehicle/   fuel_consumption/   emissions/
│   └── air_quality/    weather/   elevation/ external/
├── interim/      <- temporary intermediate outputs (e.g. reprojected / filtered copies)
├── processed/    <- cleaned, harmonised, analysis-ready datasets (created by code in later phases)
│   ├── road_network/  traffic/  vehicle/  fuel_consumption/  emissions/  environmental/
└── reference/    <- small lookup tables you build yourself (e.g. vehicle-class mappings, unit conversion tables)
```

| Folder | Who writes it | Rule |
|---|---|---|
| `data/raw/` | You (manual copy/paste) | Read-only for code. Keep files exactly as downloaded. |
| `data/interim/` | Processing scripts | Disposable; can be regenerated at any time. |
| `data/processed/` | Processing scripts | Reproducible from raw + code. Never edit by hand. |
| `data/reference/` | You / scripts | Small, documented mapping and lookup tables. |

`air_quality` and `weather` are both processed into `processed/environmental/`. Elevation-derived gradients end up in `processed/road_network/`.

---

## 2. General placement rules

1. **One sub-folder per source** is recommended inside a category, e.g. `data/raw/air_quality/<source>_<YYYY-MM-DD>/`. The inspector scans sub-folders recursively, and the category is always taken from the **first folder level** under `data/raw/`.
2. **Extract archives** (`.zip`, `.7z`, `.tar.gz`) into the folder. The inspector lists archive contents but does not read inside them.
3. **Keep companion files together.** A Shapefile needs `.shp + .shx + .dbf` (and `.prj` for its CRS) in the same folder with the same name. GeoTIFF world files (`.tfw`) and `.aux.xml` stay next to their raster.
4. **Keep the licence / README / data dictionary** that came with the dataset next to it. Documentation files are recognised and skipped as data.
5. **Do not rename columns, edit values or "fix" files** in `data/raw/`. All cleaning happens later in code that writes to `data/processed/`.
6. **Do not place files directly in `data/raw/`** (outside a category folder). They will be flagged.
7. Add a row to `DATASET_CATALOG.csv` for each dataset (see `CATALOG_README.md`).
8. Each `data/raw/<category>/` folder contains a `_FOLDER_GUIDE.md` reminder. It is ignored by the tools; leave it there.

---

## 3. Category-by-category guide

The expected formats below come from `configs/dataset_categories.yaml`, the single source of truth used by the tools. A file in an unexpected format is still inspected, but it is flagged so you can double-check its placement.

The "candidate sources" lists below are well-known public providers, offered as **starting points only**. Verify each one's current availability, licence and coverage before use, and record what you actually downloaded in the catalog.

### A. Road network → `data/raw/road_network/`

| What | Examples of content |
|---|---|
| OpenStreetMap road network | Road segment geometry, connectivity (nodes/edges), road class (`highway` tag), lanes, length, surface, `maxspeed` |
| Road elevation / gradient | Per-segment elevation, gradient, slope (if a source provides it pre-computed) |

**Formats:** `.osm` `.pbf` / `.osm.pbf` `.graphml` `.geojson` `.shp` (+ `.shx` `.dbf` `.prj`) `.gpkg` `.csv`

**Candidate sources:** OpenStreetMap extracts (Geofabrik regional downloads, the BBBike extract service for a custom area), or a graph you export yourself with OSMnx to `.graphml` in a later phase.

**Notes**
- `.osm` XML files are streamed (element counts, bounds, `highway` tag distribution).
- `.pbf` / `.osm.pbf` files are scanned block by block with a native parallel reader (`src/data/loaders/pbf_blocks.py`; PyOsmium is not used for inspection because creating a Python object per node costs hours on a country extract). By default (`inspection.osm_pbf_mode: full`) every block is scanned once: exact node / way / relation counts, `highway` class counts, tag-key coverage on highway ways, node-reference statistics, relation types, declared header bounds and parse errors. A progress bar with live counts shows during the scan, `inspection.osm_pbf_workers` sets the worker count, and the file is never loaded into memory (one block per worker). Node coordinates are not decoded, so the extent is the bounding box declared in the PBF header (reported as such). Results for large files are cached in `data/interim/road_network/pbf_inspection/` (invalidated when the file's size or modification time changes). Set `osm_pbf_mode: header` for a fast header-only check (declared bounds and replication timestamp only); reports label which mode was used.
- `python main.py extract-roads` writes every `highway`-tagged way to chunked GeoParquet in `data/interim/road_network/osm_highways/` (see `docs/datasets/ROAD_NETWORK_OSM.md`).
- GraphML files are loaded with OSMnx when possible. The report shows nodes, edges, connectivity and the coverage % of every edge attribute, which tells you how complete `maxspeed`, `lanes` and similar attributes really are.

### B. Traffic → `data/raw/traffic/`

| What | Examples of content |
|---|---|
| Historical traffic | Volume, vehicle counts, average speed, density, flow |
| Congestion | Congestion levels / indices, peak-hour and time-dependent traffic |
| Camera datasets | Traffic-camera images with vehicle-detection annotation files |

**Formats:** `.csv` `.parquet` `.json` `.xml` `.jpg` `.jpeg` `.png` `.txt` (annotation label files)

**Candidate sources:** open-data portals (e.g. data.gov.in), dataset repositories such as Kaggle or Zenodo for Bengaluru / Indian-city traffic datasets, and vehicle-detection research datasets. Commercial traffic APIs usually restrict redistribution, so check their licences.

**Notes**
- Image datasets: keep the original folder structure (`images/`, `labels/`, class list files). Large folders of same-type files are summarised as a **collection**: the report shows the count and image dimensions, and fully inspects a few sample files.
- Record the **time zone** and **aggregation interval** of every traffic dataset in the catalog.

**Registered datasets in this category**

| ID | File | Content |
|---|---|---|
| `TR-001` | `data/raw/traffic/Banglore_traffic_Dataset.csv` | Bengaluru daily traffic per road/intersection, 2022-01-01 to 2024-08-09 (8,936 rows, 16 columns) |

`TR-001` details (inspected and validated 2026-11-12):

- Source: Kaggle, <https://www.kaggle.com/datasets/preethamgouda/banglore-city-traffic-dataset/data>, uploaded by `preethamgouda`.
- Coverage: 8 areas, 16 roads/intersections, daily records. No coordinates in the file. `Date` is ISO `YYYY-MM-DD` (the validator's day/month ambiguity warning does not apply).
- Quality: no missing values or duplicates. Several columns are saturated: Congestion Level = 100 in 43.5% of rows, Road Capacity Utilization = 100 in 73.7%, Travel Time Index = 1.5 in 58.5%.
- Units are not stated in the file and remain `VERIFY` in the catalog.
- **Provenance warning:** `preethamgouda` is the Kaggle **uploader, not a verified author**. The original creators, the collection method (real sensors or synthetic/simulated) and the **licence (`VERIFY`)** are unconfirmed. Check the Kaggle page before relying on this data or citing it as observed traffic.

### C. Vehicle → `data/raw/vehicle/`

| What | Examples of content |
|---|---|
| Specifications | Category, dimensions, engine capacity, weight, fuel type, engine specs, efficiency |
| Electric vehicles | Battery capacity, EV energy consumption, EV specifications |

**Formats:** `.csv` `.xlsx` `.xls` `.json`

**Candidate sources:** Indian manufacturer specification sheets, government vehicle registration statistics (e.g. VAHAN dashboard exports), published fuel-economy / EV-efficiency databases (e.g. US EPA fueleconomy.gov, Natural Resources Canada fuel-consumption ratings). Foreign datasets use **different vehicle classes and test cycles** than India.

**Notes**
- Legacy `.xls` files need `pip install xlrd`, or re-save them as `.xlsx`.
- Vehicle classes are **never assumed to match** across sources. The validation report lists each classification column's unique values so you can build an explicit mapping table in `data/reference/`.

### D. Fuel consumption → `data/raw/fuel_consumption/`

| What | Examples of content |
|---|---|
| Fuel economy | Combined, urban (city), highway consumption |
| Driving-condition effects | Idle consumption, speed-dependent and acceleration-dependent consumption curves |

**Formats:** `.csv` `.xlsx` `.xls` `.json`

**Notes:** Units vary widely (km/L, L/100 km, mpg). The validator detects units written in column names and warns when the same quantity appears in different units. Always confirm units from the documentation.

### E. Emissions → `data/raw/emissions/`

| What | Examples of content |
|---|---|
| Emission factors | CO2, CO, NOx, PM2.5, PM10 per vehicle type / fuel / speed |
| Inventories | Road-transport emission inventories (tabular or gridded NetCDF) |
| EV emissions | Grid-electricity CO2 emission factors |

**Formats:** `.csv` `.xlsx` `.xls` `.json` `.nc` `.netcdf` `.parquet`

**Candidate sources:** ARAI / CPCB published emission-factor studies for Indian vehicles, the EMEP/EEA air pollutant emission inventory guidebook (COPERT methodology), EDGAR gridded emission inventories (NetCDF), and the Central Electricity Authority (CEA) CO2 baseline database for Indian grid emission factors.

**Notes:** Factors from PDF reports must be transcribed into a table **by you**. Record the page / table number in `data_quality_notes`.

### F. Air quality → `data/raw/air_quality/`

| What | Examples of content |
|---|---|
| Pollutants | PM2.5, PM10, NO2, SO2, CO, O3, AQI |
| Station data | Station-based measurements with station coordinates |
| Spatial data | Gridded / satellite products (e.g. NO2 columns) |

**Formats:** `.csv` `.xlsx` `.xls` `.json` `.geojson` `.nc`

**Candidate sources:** CPCB Central Control Room for Air Quality Management (station data for Bengaluru CAAQMS stations), KSPCB, OpenAQ, and Copernicus Sentinel-5P (TROPOMI) NetCDF products.

**Notes**
- Station files often lack coordinates. Keep the station metadata file in the same folder.
- Satellite NetCDF files often store data in **groups**. The inspector walks groups automatically.
- Units differ (µg/m³ vs ppb vs mol/m²). Check the `units` attribute shown in the report.

**Registered datasets in this category**

| ID | File | Content |
|---|---|---|
| `AQ-001` | `data/raw/air_quality/co2_emission.nc` | Bengaluru gridded daily CO2 emissions, 2021 (NetCDF) |

`AQ-001` details (read from the file on 2026-11-11):

- Dimensions: `time` (365 daily steps, 2021-01-01 to 2021-12-31) × `lat` (62, 12.834–13.139°N) × `lon` (64, 77.460–77.775°E). One data variable: `co2` (float64).
- File attributes: `title: CO2 emissions`, `units: tonnes`, `city: Bengaluru`, `state: Karnataka`, `year: 2021`, `author: Rohith Teja`.
- Values: min 0.0085, max 8.93, mean 2.32; 540,930 of 1,448,320 cells are NaN (37.4%), so mask them before aggregating.
- Source: CHETNA-Road dataset (Figshare), by Rohith Teja Mittakola and co-authors. Licence: CC BY 4.0 (attribution required). The exact Figshare URL is still `VERIFY` in the catalog.
- Units: tonnes per grid cell per day, as described in the publication (the file itself only says `tonnes`).
- `*.nc` is in `.gitignore`, so this file is not committed to Git.

### G. Weather → `data/raw/weather/`

| What | Examples of content |
|---|---|
| Meteorology | Temperature, humidity, rainfall, wind speed, atmospheric conditions |
| Road conditions | Weather-related road condition records |

**Formats:** `.csv` `.json` `.nc`

**Candidate sources:** India Meteorological Department (IMD) data services, ERA5 reanalysis (Copernicus Climate Data Store, NetCDF), NASA POWER, Open-Meteo historical API exports.

**Notes:** Reanalysis/satellite data is usually in **UTC**; Indian station data is usually in **IST (UTC+05:30)**. The compatibility section of the validation report flags mixed time-zone handling.

### H. Elevation → `data/raw/elevation/`

| What | Examples of content |
|---|---|
| DEM rasters | Digital Elevation Models covering Bengaluru |
| Terrain | Elevation points, gradient / slope measurements |

**Formats:** `.tif` `.tiff` `.asc` `.dem` `.hgt` `.csv`

**Candidate sources:** SRTM (USGS EarthExplorer), Copernicus DEM GLO-30, NASA ASTER GDEM, ISRO CartoDEM (Bhuvan).

**Notes:** DEM tiles are named by their lower-left corner. Make sure the tiles you download cover roughly 12.7–13.3°N, 77.3–77.95°E (the study-area box in `configs/settings.yaml`). The report shows each raster's CRS, resolution, nodata value and study-area coverage.

### I. External / reference → `data/raw/external/`

Research datasets from papers, benchmark datasets, and supplementary or third-party data that fits no other category. **Any format** is accepted. Put each dataset in its own sub-folder with its paper / README.

---

## 4. After adding a dataset

Run all commands in PowerShell from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py checksums record   # fingerprint new raw files (SHA-256)
python main.py inspect            # what is in the files?  -> docs/datasets/reports/inspection_latest.md
python main.py validate           # is it usable?          -> docs/datasets/reports/validation_latest.md
```

Then update `DATASET_CATALOG.csv` (see `CATALOG_README.md`). The required content for each category is in `DATASET_REQUIREMENTS.md`.

### Datasets made of many files

A folder with more than 50 files of the same type (e.g. one CSV per station or per month) is treated as a **collection**. **Every file** is inspected and validated, and the report shows:

- total / inspected / failed / skipped counts;
- whether all files share the same columns, and which files deviate;
- data-type conflicts and inconsistent date formats;
- byte-identical duplicate files.

For very large collections you can inspect an evenly spaced sample instead. Every skipped file is still listed:

```powershell
python main.py inspect --sample-collections 200
```

or set `collection_mode: sample` in `configs/settings.yaml`.

### Files the reader gets wrong (read overrides)

If the inspection report shows garbled characters, a single column, `Unnamed: N` headers, numbers stored as text, or the wrong Excel sheet, add an entry to `configs/read_overrides.yaml`. You can set delimiter, encoding, header row, skipped rows, sheet, decimal and thousands separators, and NA values. The original file is never modified; only the way it is read changes. Invalid entries are reported in the inspection report and ignored.

### Checking raw files have not changed

```powershell
python main.py checksums verify          # full SHA-256 re-check; exit code 1 if anything changed or is missing
python main.py checksums verify --quick  # fast: re-hash only files whose size/date changed
```

The manifest `docs/datasets/raw_checksums.csv` holds only paths, sizes and hashes. Commit it to Git as provenance evidence. A changed file is **never** accepted silently: `record` keeps the original checksum unless you pass `--update-changed`.

## 5. Status meanings in the reports

| Status | Meaning |
|---|---|
| `OK` / `PASS` | Read successfully; no warnings |
| `WARNING` / `WARN` | Readable, but something needs your attention (placement, format, data quality) |
| `ERROR` | Unreadable, empty, or a serious data problem (e.g. latitude outside ±90) |
| `NOT_PARSED` / `SKIPPED` | Documentation, companion files, archives, or PBF: recognised but not read as data |
