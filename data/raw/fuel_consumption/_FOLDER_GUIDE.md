# Fuel Consumption - raw data folder

Fuel economy and consumption under different driving conditions (urban, highway, idle), and speed- / acceleration-dependent consumption.

## Place here
- Vehicle fuel economy (combined / urban / highway)
- Idle fuel consumption
- Speed-dependent and acceleration-dependent fuel consumption

**Expected formats:** .csv, .xlsx, .xls, .json

## Rules
- Paste files exactly as downloaded; never edit them here (cleaning goes to data/processed/).
- One sub-folder per source is recommended, e.g. `<source>_<yyyy-mm-dd>/`.
- Extract .zip archives here; keep the licence / readme that came with the data next to it.
- Add a row to docs/datasets/DATASET_CATALOG.csv for every dataset.
- Then run `python main.py inspect` from the project root.

See docs/datasets/DATASET_GUIDE.md for full details.
