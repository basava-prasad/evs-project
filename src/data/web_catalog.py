"""The datasets behind the web app, with their provenance and a read-only preview of their rows.

Metadata comes from docs/datasets/DATASET_CATALOG.csv where the dataset is catalogued there; the preview reads the
processed file the app actually uses (raw files are never opened for writing, and the 1.7 GB OSM file and the VED CSVs
are not read at all: their cleaned Parquet versions are previewed instead).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import DOCS_DIR, MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, RAW_DIR

CATALOG_CSV = DOCS_DIR / "datasets" / "DATASET_CATALOG.csv"
MAX_ROWS = 200


@dataclass(frozen=True)
class Dataset:
    id: str
    title: str
    role: str                     # how the app uses it
    used_in_routing: bool
    catalog_ids: tuple[str, ...]  # rows of DATASET_CATALOG.csv
    raw: tuple[Path, ...]         # raw source files (sizes only)
    preview: Path | None          # file whose rows are shown
    source: str = ""              # used when the dataset is not in the catalog
    license: str = ""


DATASETS = (
    Dataset("osm-roads", "OpenStreetMap road network (Bengaluru)",
            "Roads, one-ways, speed limits and place names the routes are searched on.", True, ("RN-001",),
            (RAW_DIR / "road_network" / "india-latest.osm.pbf",),
            PROCESSED_DIR / "road_network" / "bengaluru" / "ways.parquet"),
    Dataset("osm-signals", "OpenStreetMap traffic signals",
            "Signalised junctions: each one adds a waiting time and counts against the stop-and-go score.", True,
            ("RN-001",), (RAW_DIR / "road_network" / "india-latest.osm.pbf",),
            PROCESSED_DIR / "road_network" / "bengaluru" / "signals.parquet"),
    Dataset("osm-places", "OpenStreetMap places (search)", "Names behind the search box.", True, ("RN-001",),
            (RAW_DIR / "road_network" / "india-latest.osm.pbf",),
            PROCESSED_DIR / "road_network" / "bengaluru" / "places.parquet"),
    Dataset("tomtom-live", "TomTom live traffic flow readings",
            "Collected speed readings at monitored Bengaluru roads. They train the congestion model and replace "
            "its prediction when a reading is under 45 minutes old.", True, (),
            (PROJECT_ROOT / "data" / "live_traffic" / "tomtom_flow",),
            PROCESSED_DIR / "traffic_history" / "tomtom_flow_history.parquet",
            source="TomTom Traffic Flow API, collected by this project (python main.py live-traffic collect)",
            license="TomTom API terms of use"),
    Dataset("tomtom-points", "Monitored traffic locations",
            "The places on major roads where TomTom readings are collected, matched to OpenStreetMap roads.", True,
            (), (), PROJECT_ROOT / "data" / "live_traffic" / "query_points.csv",
            source="Chosen by this project; matched to OpenStreetMap ways", license="ODbL (OSM matching)"),
    Dataset("ved", "Vehicle Energy Dataset (VED), 10-second windows",
            "Real driving data from Ann Arbor. The fuel model learnt from it gives fuel use (and so CO₂) at each "
            "road's speed.", True, ("FC-003", "FC-001", "FC-002"),
            (RAW_DIR / "fuel_consumption" / "VED",),
            PROCESSED_DIR / "fuel_consumption" / "ved" / "ved_windows_10s.parquet"),
    Dataset("ved-vehicles", "VED vehicles", "Vehicle types behind the Small car, Hybrid and SUV choices.", True,
            ("FC-001", "FC-002"), (RAW_DIR / "fuel_consumption" / "VED",),
            PROCESSED_DIR / "fuel_consumption" / "ved" / "ved_vehicles.parquet"),
    Dataset("chetna-co2", "CHETNA-Road gridded CO₂ emissions, Bengaluru 2021",
            "Daily CO₂ emitted per grid cell. Averaged by month and weekday into the exposure grid the Eco route "
            "avoids and the clean-air part of the score uses.", True, ("AQ-001",),
            (RAW_DIR / "air_quality" / "co2_emission.nc",), MODELS_DIR / "trained" / "co2_grid" / "exposure_grid.npz"),
    Dataset("kaggle-traffic", "Bangalore traffic dataset (Kaggle)",
            "Trained and reported, but not used for routing: too little signal and unverified provenance.", False,
            ("TR-001",), (RAW_DIR / "traffic" / "Banglore_traffic_Dataset.csv",),
            PROCESSED_DIR / "traffic" / "kaggle_traffic_clean.parquet"),
)
BY_ID = {d.id: d for d in DATASETS}


def _catalog() -> dict[str, dict]:
    if not CATALOG_CSV.is_file():
        return {}
    c = pd.read_csv(CATALOG_CSV, dtype=str).fillna("")
    return {r["dataset_id"]: r for r in c.to_dict("records")}


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return 0


def _rows(path: Path) -> int | None:
    if not path.is_file():
        return None
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).metadata.num_rows
    if path.suffix == ".csv":
        with path.open("rb") as f:
            return max(sum(1 for _ in f) - 1, 0)
    if path.suffix == ".npz":
        with np.load(path) as z:
            g = z["grid"]
            return int(np.prod(g.shape[:2]) * g.shape[2] * g.shape[3])
    return None


def _rel(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def _public(text: str) -> str:
    """Drop the catalog's internal to-do notes ("VERIFY ...") from a semicolon-separated text."""
    return "; ".join(p.strip() for p in str(text).split(";") if p.strip() and "VERIFY" not in p)


def summary(d: Dataset, catalog: dict[str, dict]) -> dict:
    rows = [catalog[i] for i in d.catalog_ids if i in catalog]
    first = rows[0] if rows else {}
    return {
        "id": d.id, "title": d.title, "role": d.role, "used_in_routing": d.used_in_routing,
        "source": _public(first.get("original_source") or d.source),
        "needs_verification": any("VERIFY" in str(v) for r in rows for v in r.values()),
        "url": first.get("download_url", "") if first.get("download_url", "").startswith("http") else "",
        "license": _public(first.get("license") or d.license) or "not confirmed",
        "coverage": "; ".join(x for x in (first.get("geographic_coverage", ""), first.get("time_coverage", "")) if x),
        "quality": first.get("data_quality_notes", ""),
        "catalog_ids": [r["dataset_id"] for r in rows],
        "raw_files": [{"path": _rel(p), "bytes": _size(p)} for p in d.raw],
        "preview_file": _rel(d.preview) if d.preview else None,
        "rows": _rows(d.preview) if d.preview else None,
        "available": bool(d.preview and d.preview.is_file()),
    }


def list_datasets() -> list[dict]:
    catalog = _catalog()
    return [summary(d, catalog) for d in DATASETS]


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (bytes, bytearray)):
        return f"<{len(v)} bytes>"
    if isinstance(v, (np.ndarray, list, tuple)):
        text = str(list(v)[:6])
        return text if len(v) <= 6 else text[:-1] + ", …]"
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else round(float(v), 6)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v if isinstance(v, (int, str, bool)) else str(v)


def _read(path: Path, offset: int, limit: int) -> tuple[list[str], list[list]]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        f = pq.ParquetFile(path)
        frames, pos = [], 0                      # pos: index of the first row of the current batch
        for batch in f.iter_batches(batch_size=max(limit, 1000)):
            end = pos + batch.num_rows
            if end > offset:
                lo, hi = max(offset - pos, 0), min(offset + limit - pos, batch.num_rows)
                frames.append(batch.slice(lo, hi - lo).to_pandas())
            if end >= offset + limit:
                break
            pos = end
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=f.schema_arrow.names)
    elif path.suffix == ".csv":
        df = pd.read_csv(path, skiprows=range(1, offset + 1), nrows=limit)
    elif path.suffix == ".npz":
        with np.load(path) as z:
            grid, lat, lon, scale = z["grid"], z["lat"], z["lon"], float(z["scale"])
        idx = np.arange(offset, min(offset + limit, grid.size))
        mi, wi, yi, xi = np.unravel_index(idx, grid.shape)
        df = pd.DataFrame({"month": mi + 1, "weekday": pd.Series(wi).map(dict(enumerate(
            ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]))), "lat": lat[yi], "lon": lon[xi],
            "co2_t_per_cell_day": grid[mi, wi, yi, xi],
            "exposure_0_to_100": np.clip(grid[mi, wi, yi, xi] / scale, 0, 1) * 100})
    else:
        raise ValueError(f"cannot preview {path.suffix} files")
    cols = [str(c) for c in df.columns]
    return cols, [[_clean(v) for v in row] for row in df.itertuples(index=False, name=None)]


def preview(dataset_id: str, offset: int = 0, limit: int = 50) -> dict:
    d = BY_ID.get(dataset_id)
    if d is None:
        raise KeyError(dataset_id)
    if not d.preview or not d.preview.is_file():
        return {"id": d.id, "columns": [], "rows": [], "offset": 0, "total": 0,
                "message": "This file has not been built on this computer yet."}
    total = _rows(d.preview) or 0
    offset = max(0, min(int(offset), max(total - 1, 0)))
    limit = max(1, min(int(limit), MAX_ROWS))
    cols, rows = _read(d.preview, offset, limit)
    return {"id": d.id, "file": _rel(d.preview), "columns": cols, "rows": rows, "offset": offset, "total": total}
