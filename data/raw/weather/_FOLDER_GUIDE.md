# Weather - raw data folder

Meteorological observations or reanalysis: temperature, humidity, rainfall, wind speed, atmospheric and weather-related road conditions.

## Place here
- Temperature, humidity, rainfall, wind speed
- Atmospheric conditions
- Weather-related road conditions

**Expected formats:** .csv, .json, .nc

## Rules
- Paste files exactly as downloaded; never edit them here (cleaning goes to data/processed/).
- One sub-folder per source is recommended, e.g. `<source>_<yyyy-mm-dd>/`.
- Extract .zip archives here; keep the licence / readme that came with the data next to it.
- Add a row to docs/datasets/DATASET_CATALOG.csv for every dataset.
- Then run `python main.py inspect` from the project root.

See docs/datasets/DATASET_GUIDE.md for full details.
