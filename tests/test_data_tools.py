"""Tests for the inspection and validation toolchain.

IMPORTANT: these tests build tiny throw-away files inside pytest's temporary
directory (``tmp_path``) purely to exercise the code paths of each reader.
Nothing is ever written to data/ - the project's raw-data folders stay untouched.

Run:  python -m pytest -q
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.inspection import run_inspection
from src.data.loaders.formats import detect_kind, full_suffix
from src.data.validators.checks import check_timestamps, detect_units
from src.data.validators.validator import run_validation


@pytest.fixture()
def raw_dir(tmp_path: Path) -> Path:
    """A temporary raw-data tree mirroring the category folders."""
    for cat in ("road_network", "traffic", "vehicle", "air_quality", "weather", "elevation", "emissions"):
        (tmp_path / cat).mkdir()
    return tmp_path


def test_format_detection():
    assert full_suffix(Path("bengaluru.osm.pbf")) == ".osm.pbf"
    assert detect_kind(Path("a.osm.pbf")) == "osm_pbf"
    assert detect_kind(Path("a.GEOJSON")) == "vector"
    assert detect_kind(Path("a.shx")) == "sidecar"
    assert detect_kind(Path("a.xyz")) == "unsupported"


def test_empty_raw_dir(tmp_path: Path):
    report = run_inspection(tmp_path, progress=False)
    assert report["summary"]["total_files"] == 0
    assert all(c["files"] == 0 for c in report["categories"])
    assert run_validation(tmp_path, progress=False)["summary"]["validated_items"] == 0


def test_csv_profile_and_validation(raw_dir: Path):
    df = pd.DataFrame({"station_lat": [12.97, 12.98, 12.98, 91.0],
                       "station_lon": [77.59, 77.60, 77.60, 77.61],
                       "pm25_ugm3": [40.0, -5.0, -5.0, np.nan],
                       "reading_time": ["01/02/2024 10:00", "01/02/2024 11:00", "01/02/2024 11:00", "13/02/2024 12:00"]})
    df = pd.concat([df, df.iloc[[1]]])  # one duplicated row
    df.to_csv(raw_dir / "air_quality" / "aq.csv", index=False)

    rec = run_inspection(raw_dir, progress=False)["records"][0]
    profile = rec["details"]["tables"][0]["profile"]
    assert rec["status"] == "OK"
    assert profile["n_rows"] == 5 and profile["n_columns"] == 4
    assert profile["duplicate_rows"] == 2
    assert [c["name"] for c in profile["columns"]] == list(df.columns)  # columns come from the file

    val = run_validation(raw_dir, progress=False)["records"][0]
    checks = {(i["check"], i["severity"]) for i in val["issues"]}
    assert ("coordinates", "ERROR") in checks          # latitude 91
    assert ("invalid_numeric", "WARNING") in checks    # negative PM2.5
    assert ("timestamps", "WARNING") in checks         # ambiguous day/month


def test_unreadable_file_does_not_stop_scan(raw_dir: Path):
    (raw_dir / "vehicle" / "broken.xlsx").write_bytes(b"this is not an excel file")
    pd.DataFrame({"a": [1, 2]}).to_csv(raw_dir / "vehicle" / "ok.csv", index=False)
    report = run_inspection(raw_dir, progress=False)
    statuses = {r["path"]: r["status"] for r in report["records"]}
    assert statuses["vehicle/broken.xlsx"] == "ERROR"
    assert statuses["vehicle/ok.csv"] == "OK"


def test_misplaced_and_unexpected_files(raw_dir: Path):
    pd.DataFrame({"a": [1]}).to_csv(raw_dir / "root_file.csv", index=False)
    (raw_dir / "weather" / "photo.png").write_bytes(b"\x89PNG\r\n")  # wrong format for weather
    report = run_inspection(raw_dir, progress=False)
    assert report["unregistered_locations"]
    msgs = " ".join(m["text"] for r in report["records"] for m in r["messages"])
    assert "not inside a registered category" in msgs
    assert "is not expected in 'weather'" in msgs


def test_excel_json_parquet(raw_dir: Path):
    pd.DataFrame({"x": [1, 2], "y": ["a", "b"]}).to_excel(raw_dir / "vehicle" / "v.xlsx", index=False)
    (raw_dir / "traffic" / "t.json").write_text(json.dumps({"meta": {}, "records": [{"v": 1}, {"v": 2}]}))
    pd.DataFrame({"z": [1.5, 2.5]}).to_parquet(raw_dir / "traffic" / "t.parquet")
    report = run_inspection(raw_dir, progress=False)
    by_path = {r["path"]: r for r in report["records"]}
    assert by_path["vehicle/v.xlsx"]["details"]["tables"][0]["profile"]["n_rows"] == 2
    assert by_path["traffic/t.json"]["details"]["record_path"] == "$.records"
    assert by_path["traffic/t.parquet"]["status"] == "OK"


def test_geojson_vector(raw_dir: Path):
    import geopandas as gpd
    from shapely.geometry import LineString

    gdf = gpd.GeoDataFrame({"name": ["a", "b"]},
                           geometry=[LineString([(77.5, 12.9), (77.6, 13.0)]), LineString([(77.6, 13.0), (77.7, 13.1)])],
                           crs="EPSG:4326")
    gdf.to_file(raw_dir / "road_network" / "roads.geojson", driver="GeoJSON")
    rec = run_inspection(raw_dir, progress=False)["records"][0]
    layer = rec["details"]["layers"][0]
    assert layer["crs"] == "EPSG:4326"
    assert layer["profile"]["geometry"]["types"] == {"LineString": 2}
    val = run_validation(raw_dir, progress=False)["records"][0]
    assert val["status"] in ("PASS", "WARNING")


def test_raster(raw_dir: Path):
    import rasterio
    from rasterio.transform import from_origin

    data = np.arange(100, dtype="float32").reshape(10, 10)
    with rasterio.open(raw_dir / "elevation" / "dem.tif", "w", driver="GTiff", height=10, width=10, count=1,
                       dtype="float32", crs="EPSG:4326", transform=from_origin(77.5, 13.0, 0.01, 0.01),
                       nodata=-9999) as dst:
        dst.write(data, 1)
    rec = run_inspection(raw_dir, progress=False)["records"][0]
    assert rec["details"]["crs"] == "EPSG:4326"
    assert rec["details"]["band_stats"][0]["max"] == 99.0


def test_netcdf(raw_dir: Path):
    import xarray as xr

    ds = xr.Dataset({"no2": (("time", "lat", "lon"), np.ones((2, 2, 2)), {"units": "mol m-2"})},
                    coords={"time": pd.date_range("2024-01-01", periods=2), "lat": [12.9, 13.0], "lon": [77.5, 77.6]})
    ds.to_netcdf(raw_dir / "air_quality" / "grid.nc")
    rec = run_inspection(raw_dir, progress=False)["records"][0]
    assert rec["details"]["root"]["data_variables"]["no2"]["units"] == "mol m-2"


def test_graphml(raw_dir: Path):
    import networkx as nx

    g = nx.MultiDiGraph(crs="epsg:4326")
    g.add_node(1, x=77.5, y=12.9)
    g.add_node(2, x=77.6, y=13.0)
    g.add_edge(1, 2, length=100.0)
    nx.write_graphml(g, raw_dir / "road_network" / "g.graphml")
    rec = run_inspection(raw_dir, progress=False)["records"][0]
    assert rec["details"]["nodes"] == 2 and rec["details"]["edges"] == 1


def test_detect_units():
    assert ("speed", "km/h") in detect_units("avg_speed_kmph")
    assert ("concentration", "ug/m3") in detect_units("PM2.5 (ug/m3)")
    assert detect_units("station_name") == []


def test_timestamps_interval():
    df = pd.DataFrame({"ts": pd.date_range("2024-01-01", periods=5, freq="15min")})
    _, summaries = check_timestamps(df, 0.9, 100)
    assert summaries[0]["typical_interval"] == "0 days 00:15:00"
