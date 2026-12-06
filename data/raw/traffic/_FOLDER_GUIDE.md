# Traffic - raw data folder

Observed or historical traffic conditions: volumes, vehicle counts, speeds, density, congestion levels, flow, peak-hour and time-dependent traffic, and traffic-camera vehicle detection datasets (images + labels).

## Place here
- Historical traffic volume / vehicle counts
- Average vehicle speed, traffic density, flow
- Congestion levels, peak-hour and time-dependent traffic
- Traffic camera vehicle-detection datasets (images + annotation files)

**Expected formats:** .csv, .parquet, .json, .xml, .jpg, .jpeg, .png, .txt

## Rules
- Paste files exactly as downloaded; never edit them here (cleaning goes to data/processed/).
- One sub-folder per source is recommended, e.g. `<source>_<yyyy-mm-dd>/`.
- Extract .zip archives here; keep the licence / readme that came with the data next to it.
- Add a row to docs/datasets/DATASET_CATALOG.csv for every dataset.
- Then run `python main.py inspect` from the project root.

See docs/datasets/DATASET_GUIDE.md for full details.
