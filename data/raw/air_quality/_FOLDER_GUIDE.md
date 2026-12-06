# Air Quality - raw data folder

Pollutant concentrations and AQI (PM2.5, PM10, NO2, SO2, CO, O3), from monitoring stations or spatial / satellite products, historical and time-dependent.

## Place here
- PM2.5, PM10, NO2, SO2, CO, O3, AQI
- Station-based measurements (with station coordinates)
- Spatial / gridded air-quality products
- Historical, time-dependent observations

**Expected formats:** .csv, .xlsx, .xls, .json, .geojson, .nc

## Rules
- Paste files exactly as downloaded; never edit them here (cleaning goes to data/processed/).
- One sub-folder per source is recommended, e.g. `<source>_<yyyy-mm-dd>/`.
- Extract .zip archives here; keep the licence / readme that came with the data next to it.
- Add a row to docs/datasets/DATASET_CATALOG.csv for every dataset.
- Then run `python main.py inspect` from the project root.

See docs/datasets/DATASET_GUIDE.md for full details.
