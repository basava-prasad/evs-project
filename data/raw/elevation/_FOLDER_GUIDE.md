# Elevation - raw data folder

Digital Elevation Models and terrain data used to derive road gradient and slope.

## Place here
- Digital Elevation Models (DEM rasters)
- Terrain elevation points
- Road gradient / slope measurements

**Expected formats:** .tif, .tiff, .asc, .dem, .hgt, .csv

## Rules
- Paste files exactly as downloaded; never edit them here (cleaning goes to data/processed/).
- One sub-folder per source is recommended, e.g. `<source>_<yyyy-mm-dd>/`.
- Extract .zip archives here; keep the licence / readme that came with the data next to it.
- Add a row to docs/datasets/DATASET_CATALOG.csv for every dataset.
- Then run `python main.py inspect` from the project root.

See docs/datasets/DATASET_GUIDE.md for full details.
