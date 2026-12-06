# Live traffic: TomTom Traffic Flow

`python main.py live-traffic` queries TomTom's **Flow Segment Data** API for 10-20 mapped Bengaluru road segments
(default 15: one point per mapped traffic location that has road geometry) and saves the results to
`data/interim/live_traffic/tomtom_flow_<UTC timestamp>.csv` (Git-ignored). Raw datasets and the traffic-to-OSM
mapping are never modified.

## Setup (once)
Create `.env.local` in the project root (it is Git-ignored) with one line:

```
TOMTOM_API_KEY=your_key_here
```

The key is read from the environment first, then `.env.local`. It is never printed, logged, written to a result
file or put into `os.environ`. TomTom requires the key as a URL query parameter, so every error message passes
through a redaction step.

## Commands
```powershell
python main.py live-traffic --dry-run        # list the query points; no key, no network
python main.py live-traffic                  # fetch 15 segments
python main.py live-traffic --limit 12 --max-requests 30 --min-interval 0.5
$env:ECOROUTE_RUN_LIVE=1; python -m pytest tests/test_tomtom_live_traffic.py -k live   # opt-in live test
```

## What is returned (per point)
`current_speed_kmph`, `free_flow_speed_kmph`, `current_travel_time_s`, `free_flow_travel_time_s`, `confidence`,
`road_closure`, `frc` (functional road class) and derived values:
`speed_ratio = current / free-flow`, `congestion_index = 1 - speed_ratio` (0 = free flow, clipped to 0..1),
`delay_s = current - free-flow travel time`, and `congestion_level` (free_flow < 0.10, light < 0.30,
moderate < 0.50, heavy < 0.75, else severe; `closed` if the road is closed). The congestion levels are this
project's own thresholds, not TomTom's. Travel times are for the TomTom segment nearest the query point, whose
length TomTom's response does not state.

## Rate limits and errors
- Client-side throttle: 0.25 s between requests by default (4 per second).
- 429 / 500 / 502 / 503 / 504 / network errors: up to 3 retries with exponential backoff (`Retry-After` honoured, max 60 s).
  If a 429 persists, the batch stops and reports it.
- 401 / 403 (bad key): stops immediately after one request.
- 400-class errors (e.g. no road near the point): recorded for that point; the batch continues.
- `--max-requests` (default 40) is a hard cap that includes retries.
- TomTom's documentation page for this API gives no numeric quota; check your account's limits.

## Caveats
- A query point is snapped by TomTom to the nearest road segment, which may differ from the OSM way
  it was derived from (especially at junctions, where the point is projected onto the best nearby OSM road).
- Results are a snapshot of "now"; they do not describe the 2022-2024 dataset period.

---

# Automatic collection and the historical dataset

## Commands
```powershell
python main.py live-traffic collect --once          # one cycle (15 readings), then exit - for a scheduler
python main.py live-traffic collect                 # keep running, one cycle every 40 minutes (Ctrl+C to stop)
python main.py live-traffic collect --count 6 --interval-min 40
python main.py live-traffic build-history           # consolidate everything stored so far into one ML-ready table
```

## Where things are stored (all Git-ignored)
| Path | What | Rule |
|---|---|---|
| `data/live_traffic/query_points.csv` | The frozen list of the 15 locations (id, OSM way, lat/lon) | Created once; every run uses the same points so readings are comparable. `--refresh-points` rebuilds it (changes the location set). |
| `data/live_traffic/tomtom_flow/date=YYYY-MM-DD/run_<UTC>_<id>.parquet` | **One immutable file per collection run** | Never overwritten or edited: written to a temp file, then moved into place; an existing name raises an error. Failed readings are kept (status column) so gaps are visible. |
| `data/live_traffic/state.json` | Request counter per UTC month | Quota guard. |
| `data/live_traffic/collector.lock` | Lock file | Stops two collectors (e.g. overlapping scheduled tasks) running at once; a lock older than 1 h is treated as abandoned. |
| `data/processed/traffic_history/tomtom_flow_history.parquet` | The consolidated training table | **Derived**: rebuilt from the run files by `build-history`; safe to regenerate. |

`ECOROUTE_LIVE_TRAFFIC_DIR` moves the store elsewhere (the history table then goes beside it).
The live store is deliberately outside `data/raw/`: raw data is "pasted by hand, never written by code", and these
readings are written by code and cannot be re-downloaded later.

## Quota: read this before choosing an interval
TomTom's pricing page lists **20,000 free requests per month** for Flow Segment Data (your plan may differ).
One cycle costs 15 requests (retries count too):

| Interval | Requests/month | Fits 20k? |
|---|---|---|
| 15 min | ~43,000 | No |
| 30 min | ~21,600 | No |
| **40 min (default)** | ~16,200 | Yes |
| 60 min | ~10,800 | Yes |

`--monthly-cap` (default 18000) is a hard stop: the collector refuses to fetch once that many requests are counted in
the current UTC month (the counter resets on the 1st, UTC; TomTom's actual billing period is unknown, so keep a margin).
If you have a larger plan, raise `--monthly-cap` and lower `--interval-min`.

## Running it automatically on Windows
`collect` in a terminal only runs while that terminal is open and the PC is awake. For unattended collection use Task
Scheduler (this project does **not** register a task for you). Example, every 40 minutes, run once per trigger:

```powershell
schtasks /Create /TN "EcoRoute live traffic" /SC MINUTE /MO 40 /TR "cmd /c cd /d \"<project folder>\" && .venv\Scripts\python.exe main.py live-traffic collect --once >> logs\live_traffic.log 2>&1"
schtasks /Delete /TN "EcoRoute live traffic" /F     # to remove it
```
Cautions: the machine must be on; the project is inside OneDrive, which may lock or sync many small files - consider
`ECOROUTE_LIVE_TRAFFIC_DIR` pointing outside OneDrive for long collections.

## Historical dataset: columns
Identity: `run_id`, `collected_at_utc` (when the cycle started), `fetched_at_utc` (when this reading was returned),
`location_id`, `location`, `area`, `kind` (road / junction), `osm_way_id`, `osm_name`, `highway`, `lat`, `lon`.
Readings: `current_speed_kmph`, `free_flow_speed_kmph`, `current_travel_time_s`, `free_flow_travel_time_s`,
`confidence`, `road_closure`, `frc`, `segment_points`.
Derived: `speed_ratio`, `congestion_index`, `delay_s`, `congestion_level` (see above).
Time features (India Standard Time): `local_time_ist`, `date_ist`, `hour_ist`, `minute_of_day_ist`,
`day_of_week` (0 = Monday), `is_weekend`. `schema_version` is stored on every row.
`build-history` keeps only successful readings, drops exact duplicates (same location and timestamp) and sorts by time.

## Things to know before training on it
- **It grows slowly.** At 40-minute cycles you get ~36 readings per location per day; patterns by hour-of-day and
  day-of-week need weeks of data.
- **TomTom may flag a closure.** In the first test cycles, South End Circle reported `road_closure = True` while still
  showing a speed. Decide in the ML stage whether to drop or model closed rows.
- **Junction points are projected onto a nearby road**, which TomTom may snap to a different segment than the OSM way recorded.
- Readings are TomTom's estimates of "now"; they are not comparable one-to-one with the 2022-2024 Kaggle dataset
  (different source, different definitions).
- **TomTom terms:** check TomTom's licence for storing and using results to train models before using this data in a
  published project.
