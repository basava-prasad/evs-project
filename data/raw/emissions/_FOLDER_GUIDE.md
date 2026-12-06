# Emissions - raw data folder

Vehicle and fuel emission factors (CO2, CO, NOx, PM2.5, PM10), road transport emission inventories (tabular or gridded), and grid-electricity emission factors for EV emissions.

## Place here
- CO2, CO, NOx, PM2.5, PM10 emission factors
- Vehicle-specific and fuel-based emission factors
- Road-transport emission inventories (incl. gridded NetCDF)
- Electricity-grid emission factors for EVs

**Expected formats:** .csv, .xlsx, .xls, .json, .nc, .netcdf, .parquet

## Rules
- Paste files exactly as downloaded; never edit them here (cleaning goes to data/processed/).
- One sub-folder per source is recommended, e.g. `<source>_<yyyy-mm-dd>/`.
- Extract .zip archives here; keep the licence / readme that came with the data next to it.
- Add a row to docs/datasets/DATASET_CATALOG.csv for every dataset.
- Then run `python main.py inspect` from the project root.

See docs/datasets/DATASET_GUIDE.md for full details.
