# Vehicle Specifications - raw data folder

Vehicle characteristics: category, dimensions, engine capacity, weight, fuel type, engine specs, efficiency, EV specifications, battery capacity and EV energy consumption.

## Place here
- Vehicle categories, dimensions, weight
- Engine capacity and specifications, fuel type
- Vehicle efficiency ratings
- Electric vehicle specifications, battery capacity, energy consumption

**Expected formats:** .csv, .xlsx, .xls, .json

## Rules
- Paste files exactly as downloaded; never edit them here (cleaning goes to data/processed/).
- One sub-folder per source is recommended, e.g. `<source>_<yyyy-mm-dd>/`.
- Extract .zip archives here; keep the licence / readme that came with the data next to it.
- Add a row to docs/datasets/DATASET_CATALOG.csv for every dataset.
- Then run `python main.py inspect` from the project root.

See docs/datasets/DATASET_GUIDE.md for full details.
