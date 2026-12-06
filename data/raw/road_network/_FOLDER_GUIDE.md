# Road Network - raw data folder

OpenStreetMap road network and road attributes: segment geometry, connectivity, road classification, lanes, length, surface, speed limits, and (if available) per-segment elevation / gradient.

## Place here
- OpenStreetMap road network extract
- Road segment geometry and connectivity (nodes / edges)
- Road classification (OSM highway tag), number of lanes, road length
- Road surface type, speed limits (where tagged)
- Road elevation, gradient and slope per segment

**Expected formats:** .osm, .pbf, .osm.pbf, .graphml, .geojson, .shp, .gpkg, .csv

## Rules
- Paste files exactly as downloaded; never edit them here (cleaning goes to data/processed/).
- One sub-folder per source is recommended, e.g. `<source>_<yyyy-mm-dd>/`.
- Extract .zip archives here; keep the licence / readme that came with the data next to it.
- Add a row to docs/datasets/DATASET_CATALOG.csv for every dataset.
- Then run `python main.py inspect` from the project root.

See docs/datasets/DATASET_GUIDE.md for full details.
