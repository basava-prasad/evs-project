# External / Reference - raw data folder

Research, benchmark, supplementary and third-party datasets that do not fit any category above. Any format is accepted.

## Place here
- Research datasets from papers
- Benchmark datasets
- Supplementary / third-party datasets

**Expected formats:** any

## Rules
- Paste files exactly as downloaded; never edit them here (cleaning goes to data/processed/).
- One sub-folder per source is recommended, e.g. `<source>_<yyyy-mm-dd>/`.
- Extract .zip archives here; keep the licence / readme that came with the data next to it.
- Add a row to docs/datasets/DATASET_CATALOG.csv for every dataset.
- Then run `python main.py inspect` from the project root.

See docs/datasets/DATASET_GUIDE.md for full details.
