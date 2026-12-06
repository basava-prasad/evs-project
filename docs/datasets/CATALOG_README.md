# Dataset Catalog — How to Maintain `DATASET_CATALOG.csv`

The catalog records **where every dataset came from and what you know about it**. It is the provenance record you will cite in your project report and viva.

The file starts with only a header row. Add **one row per dataset** whenever you place a new dataset in `data/raw/`.

## Golden rule: never invent metadata

- Copy values **only** from the source website, the dataset's documentation, its licence file, or the inspection report.
- If you don't know a value, leave it **blank** or write `VERIFY` (needs manual verification).
- Never guess units, licences or time coverage. A wrong unit silently corrupts every emission calculation downstream.

## Fields

| Column | What to write | Example of the *form* (not real data) |
|---|---|---|
| `dataset_id` | Unique ID: `<CATEGORY>-<3-digit number>` | `AQ-001`, `RN-001`, `TR-002` |
| `dataset_name` | Name exactly as the publisher gives it | — |
| `dataset_category` | Folder name under `data/raw/` | `air_quality` |
| `raw_path` | **Where the files are**, relative to `data/raw/`. Use a folder (`air_quality/cpcb_2026-11-11/`), a glob (`air_quality/cpcb_2026-11-11/*.csv`) or a file. Separate several with `;`. This is how the inspection tool links files to the dataset. | `air_quality/<source_folder>/` |
| `original_source` | Organisation / portal / paper | — |
| `download_url` | Exact page or API URL you downloaded from | — |
| `license` | Licence name as stated by the source; `VERIFY` if unclear | — |
| `geographic_coverage` | Area covered (city / state / country / bbox) | — |
| `time_coverage` | `YYYY-MM-DD to YYYY-MM-DD` as stated or as seen in the inspection report | — |
| `file_format` | Extension(s) | `.csv` |
| `original_filename` | Filename(s) as downloaded; separate several with `;` | — |
| `units` | Units per key column, from the documentation, e.g. `col_a: ug/m3; col_b: km/h` | — |
| `description` | 1–2 sentences: what the data measures | — |
| `target_variables` | Columns you intend to use (after reading the inspection report) | — |
| `expected_columns` | Optional. Columns that **every file** of the dataset must contain, `;`-separated, copied from the source's data dictionary or the inspection report. Files lacking them are flagged. Leave blank if unknown. | — |
| `collection_date` | Date **you** downloaded it (`YYYY-MM-DD`) | — |
| `processing_status` | One of: `raw`, `inspected`, `validated`, `cleaned`, `processed`, `rejected` | `raw` |
| `data_quality_notes` | Findings from the validation report, known caveats | — |

Dataset ID prefixes: `RN` road_network · `TR` traffic · `VH` vehicle · `FC` fuel_consumption · `EM` emissions · `AQ` air_quality · `WX` weather · `EL` elevation · `EX` external.

## Workflow for every new dataset

1. Download the dataset manually and place it in the correct `data/raw/<category>/` folder (see `DATASET_GUIDE.md`).
2. Add a catalog row: fill `dataset_id`, `dataset_name`, `dataset_category`, **`raw_path`**, `original_source`, `download_url`, `license`, `original_filename`, `collection_date`, and set `processing_status = raw`.
3. Run `python main.py checksums record` to fingerprint the new files, then run `python main.py inspect` and open `docs/datasets/reports/inspection_latest.md`. Section 4 shows unregistered files and incomplete metadata. Section 5 compares files of multi-file datasets.
4. From the report, fill `file_format` and `time_coverage`. Fill `units` from the **source documentation**; the report only shows what is in the file.
5. Run `python main.py validate`, copy the key findings into `data_quality_notes`, and set `processing_status = validated`.
6. Update `processing_status` as the dataset moves through cleaning and processing.

## What the tools check automatically

`python main.py catalog` (and every `python main.py inspect`) **reads** the catalog and never writes it. It checks:

| Check | Severity |
|---|---|
| Missing or duplicate `dataset_id` | ERROR |
| `dataset_id` not in the recommended `AB-001` form | INFO |
| `original_source`, `license`, `geographic_coverage` or `time_coverage` blank or `VERIFY` | WARNING |
| `dataset_category` blank or not a `data/raw/` folder; `raw_path` outside that folder | WARNING |
| `raw_path` blank, or matching no files | WARNING |
| Data file in `data/raw/` not covered by any `raw_path` | WARNING (documentation files: INFO) |
| File covered by several datasets | WARNING |

Shapefile companions (`.shx`, `.dbf`, `.prj`, …) are registered automatically together with their `.shp`.

## Editing tips (Windows)

- Excel can open the CSV directly. When saving, choose **CSV UTF-8 (Comma delimited)** so characters such as `µg/m³` are preserved.
- Wrap values that contain commas in double quotes (Excel does this automatically).
- Keep one dataset per row. If a dataset has several files, list them in `original_filename` separated by `;`.
