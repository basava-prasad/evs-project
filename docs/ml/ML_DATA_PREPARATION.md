# ML dataset preparation for the traffic data

`python main.py prepare-ml` runs: **schema validation -> cleaning -> features -> target -> feature selection -> time-based split**
for both traffic datasets and writes a report (`docs/datasets/reports/traffic_ml_audit_latest.md`). It never trains a model, and it
only reads `data/raw/` and the live store (`data/live_traffic/`). Code: `src/data/traffic_schema.py`, `src/data/traffic_cleaning.py`,
`src/features/{traffic_features,splits,traffic_pipeline,traffic_audit}.py`, `scripts/prepare_ml_data.py`. Tests: `tests/test_ml_prep.py`.

## Outputs (all derived, Git-ignored, safe to regenerate)
| Path | Content |
|---|---|
| `data/processed/traffic/kaggle_traffic_clean.parquet` | typed, snake_case Kaggle data with quality flags (nothing dropped) |
| `data/processed/ml/kaggle_traffic/{train,val,test}.parquet`, `manifest.json` | ML tables: keys + target + selected features |
| `data/processed/ml/tomtom_live/features_all.parquet`, `manifest.json` | all live readings with features (always written) |
| `data/processed/ml/tomtom_live/{train,val,test}.parquet`, `split_manifest.json` | written only once enough live data exists (see below) |

## Decisions
**Kaggle (daily, per road)** - target `average_speed` (km/h; the unit is unverified in the catalog). Eco-routing needs speed;
the alternatives (`congestion_level`, `road_capacity_utilization`, `travel_time_index`) are capped for 43-74% of rows and are
outcomes of the traffic state.
- **Excluded as leakage:** `environmental_impact` (exactly `0.002 x volume + 50`), `congestion_level`, `travel_time_index`,
  `road_capacity_utilization` (simultaneous outcomes).
- **Two feature sets.** *Forecast-safe*: known before the day (location, calendar, weather forecast, planned roadwork) plus past-only history.
  *Nowcast extras*: same-day sensor counts (`traffic_volume`, `incident_reports`, `pedestrian_cyclist_count`), usable only if those
  readings exist at prediction time.
- **Screening on the training split only** (Spearman / Kruskal-Wallis, Bonferroni-corrected, effect >= 1%): kept `location_id`,
  `road_mean_speed_to_date`, and the three nowcast sensors; dropped all calendar features, weather, roadwork and three uniform-noise columns.
- **Honest finding:** location explains only ~5% of speed variance; day-to-day autocorrelation is ~0. Reference baselines (train mean /
  per-location mean) give test R2 of -0.0006 / 0.026. The dataset looks synthetic (exact formula column, uniform-noise columns, no
  temporal structure), so it can support pipeline development but not conclusions about real traffic.

**TomTom live (one reading per location per cycle)** - target `speed_ratio` = current / free-flow speed (scale-free;
`current speed = speed_ratio x free_flow_speed_kmph`). Excluded as leakage: `current_speed_kmph`, `congestion_index`, `congestion_level`,
`delay_s`, travel times, `confidence`, `road_closure`. Features: location/road class, free-flow speed, hour-of-day (IST, sin/cos), day of week,
weekend, minutes since the previous reading, previous-reading lag (only if <= 180 min old), 130-minute rolling mean/count, and
the reading from the same time yesterday (+-60 min). Features are kept by domain rules; statistical screening is reported but not used to prune
until months of data exist.

## Leakage controls
1. **Time split by timestamp, not row.** All roads of one date (Kaggle) / one collection cycle (live) stay together; train < val < test strictly,
   optional purge gap. `check_no_leakage` raises if the splits overlap, share a timestamp, are empty, or violate the gap.
2. **History features look backwards only** (`shift`, `closed="left"` windows). The tests recompute them from strictly earlier rows and
   check that rewriting the *future* never changes any earlier row's features.
3. **Selection and baselines are fitted on train only.**
4. Leaky columns are removed from the ML tables (a test fails if any appears).

## Integrating future live readings safely
- The collector's run files are only read. Unreadable files, files with missing columns, bad `schema_version`, impossible values, future
  timestamps, unknown locations and duplicate readings are **quarantined**: excluded and counted in the manifest, never deleted or edited.
  `.parquet.tmp` files (a run still being written) are ignored.
- **No split is created until >= 14 days and >= 20 cycles exist** (`--min-days`, `--min-cycles`); with less data, validation/test would cover
  a few hours and miss the weekly pattern.
- **Cutoffs are frozen** the first time they are computed (`split_manifest.json`). Later readings are appended to the *test* set; train and
  validation never change, so earlier experiments stay comparable and no old test data leaks into training. `--refreeze-live` recomputes
  the cutoffs (earlier test results are then invalid). Consider refreezing deliberately, e.g. once a month, and re-benchmark.
- At the 40-minute cadence a 70/15/15 split of 14 days is roughly 10 / 2 / 2 days; more data is better before serious modelling.

## Scheduling pitfall: spaces in the project path
The project folder is `final evs` (it contains a space). A task registered as `schtasks /TR C:\...\final evs\...\python.exe ...` without
quotes is split at the space and fails at launch with result `-2147024894` (0x80070002, file not found). Check with
`schtasks /Query /TN "EcoRoute AI Live Traffic Collection" /V /FO LIST` (Last Result should be 0) and fix the action with:

```powershell
$a = New-ScheduledTaskAction -Execute '<project>\.venv\Scripts\python.exe' -Argument 'main.py live-traffic collect --once' -WorkingDirectory '<project>'
Set-ScheduledTask -TaskName 'EcoRoute AI Live Traffic Collection' -Action $a
```
Also note the default task settings stop collection on battery power (`DisallowStartIfOnBatteries`).

See also `docs/ml/KAGGLE_TRAFFIC_FINDINGS.md` (the five Kaggle warnings explained, why the baseline R2 is about zero, and what the features can predict; regenerate with `python scripts/analyze_kaggle_findings.py`).
