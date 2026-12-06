"""Tests for the five Phase-2 improvements:

1. folder-level (full) collection inspection + sampling mode
2. per-file read overrides
3. raw-data SHA-256 checksums
4. dataset catalog integration
5. multi-file dataset consistency

IMPORTANT: every file used here is created inside pytest's temporary directory
(``tmp_path``) - including the catalog, checksum manifest and override config.
Nothing is written to data/, to the project catalog or to the project manifest.

Run:  python -m pytest -q
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data import checksums
from src.data.catalog import CATALOG_COLUMNS, check_catalog, load_catalog
from src.data.consistency import analyse_group
from src.data.inspection import run_inspection
from src.data.loaders.formats import discover_files
from src.data.loaders.tabular import date_format_profile
from src.data.reporting import render_inspection_markdown, render_validation_markdown
from src.data.validators.validator import run_validation
from src.utils.formatting import sanitize

CATEGORIES = {"road_network", "traffic", "vehicle", "fuel_consumption", "emissions", "air_quality",
              "weather", "elevation", "external"}


# =============================================================================
# Helpers
# =============================================================================
@pytest.fixture()
def env(tmp_path: Path) -> dict[str, Path]:
    raw = tmp_path / "raw"
    for cat in CATEGORIES:
        (raw / cat).mkdir(parents=True)
    return {"raw": raw, "catalog": tmp_path / "catalog.csv", "manifest": tmp_path / "manifest.csv",
            "overrides": tmp_path / "overrides.yaml"}


def inspect(env: dict[str, Path], **kwargs):
    return run_inspection(env["raw"], progress=False, catalog_path=env["catalog"],
                          manifest_path=env["manifest"], overrides_path=env["overrides"], **kwargs)


def write_catalog(path: Path, rows: list[dict[str, str]], columns: list[str] = CATALOG_COLUMNS) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def complete_row(**values: str) -> dict[str, str]:
    """Catalog row with all required metadata filled with obviously test-only text."""
    base = {"dataset_name": "test dataset", "original_source": "test source", "license": "test licence",
            "geographic_coverage": "test area", "time_coverage": "test period", "processing_status": "raw"}
    base.update(values)
    return base


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_station_collection(folder: Path, n: int = 55, extra_col_files: int = 2, empty_files: int = 1) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n - extra_col_files - empty_files):
        pd.DataFrame({"station": [f"s{i}"], "ts": ["2024-01-01 10:00"], "value": [1.0 + i]}).to_csv(
            folder / f"f{i:03d}.csv", index=False)
    for j in range(extra_col_files):
        pd.DataFrame({"station": ["x"], "ts": ["2024-01-01 10:00"], "value": [2.0], "extra": [1]}).to_csv(
            folder / f"g{j:03d}.csv", index=False)
    for k in range(empty_files):
        (folder / f"z{k:03d}.csv").write_bytes(b"")


def collection_record(report: dict) -> dict:
    return next(r for r in report["records"] if r["unit"] == "collection")


# =============================================================================
# 1. Folder-level inspection
# =============================================================================
def test_collection_inspects_every_file(env):
    make_station_collection(env["raw"] / "air_quality" / "stations")
    report = inspect(env)
    rec = collection_record(report)
    counts = rec["details"]["counts"]
    assert counts == {"total_files": 55, "inspected_ok": 54, "failed": 1, "not_parsed": 0, "skipped": 0}
    assert len(rec["details"]["members"]) == 55                      # every file analysed
    schema = rec["details"]["consistency"]["schema"]["(table)"]
    assert schema["consistent"] is False and schema["deviating_file_count"] == 2
    assert all(d["extra_columns"] == ["extra"] for d in schema["deviating_files"])
    assert rec["details"]["consistency"]["failed_files"][0]["path"].endswith("z000.csv")
    assert rec["status"] == "WARNING"
    # Report renders and serialises.
    render_inspection_markdown(report)
    json.dumps(sanitize(report))


def test_collection_sampling_mode_lists_every_skipped_file(env):
    make_station_collection(env["raw"] / "air_quality" / "stations", empty_files=0)
    report = inspect(env, collection_sample=10)
    rec = collection_record(report)
    counts = rec["details"]["counts"]
    assert counts["total_files"] == 55 and counts["skipped"] == 45
    assert counts["inspected_ok"] + counts["failed"] == 10
    skipped = rec["details"]["consistency"]["skipped_files"]
    assert len(skipped) == 45 and all("sampling mode" in s["reason"] for s in skipped)
    inspected = {m["path"] for m in rec["details"]["members"]}
    assert inspected.isdisjoint({s["path"] for s in skipped})        # nothing silently dropped
    assert len(inspected) + len(skipped) == 55
    assert report["summary"]["collection_files_skipped"] == 45


def test_collection_where_nothing_is_readable_is_error(env):
    folder = env["raw"] / "vehicle" / "broken"
    folder.mkdir()
    for i in range(51):
        (folder / f"b{i:02d}.xlsx").write_bytes(b"not an excel file")
    rec = collection_record(inspect(env))
    assert rec["details"]["counts"]["failed"] == 51
    assert rec["status"] == "ERROR"


def test_validation_covers_every_collection_file(env):
    make_station_collection(env["raw"] / "air_quality" / "stations", empty_files=1)
    full = run_validation(env["raw"], progress=False, overrides_path=env["overrides"])
    rec = next(r for r in full["records"] if "*" in r["path"])
    assert len(rec["file_results"]) == 55 and rec["skipped_files"] == []
    assert sum(f["status"] == "ERROR" for f in rec["file_results"]) == 1
    sampled = run_validation(env["raw"], progress=False, collection_sample=10, overrides_path=env["overrides"])
    rec = next(r for r in sampled["records"] if "*" in r["path"])
    assert len(rec["file_results"]) == 10 and len(rec["skipped_files"]) == 45
    render_validation_markdown(full)


# =============================================================================
# 2. Read overrides
# =============================================================================
CSV_WITH_PREAMBLE = "Report title line\nGenerated by some portal\nstation;value;temp\nCafé;1,5;20,1\nB;2,5;21,3\n"


def test_csv_read_overrides(env):
    path = env["raw"] / "weather" / "odd.csv"
    path.write_bytes(CSV_WITH_PREAMBLE.encode("cp1252"))
    before = sha(path)
    env["overrides"].write_text(
        '"overrides":\n  "weather/odd.csv":\n    delimiter: ";"\n    decimal: ","\n'
        '    skip_rows: 2\n    encoding: "cp1252"\n', encoding="utf-8")
    rec = inspect(env)["records"][0]
    profile = rec["details"]["tables"][0]["profile"]
    assert [c["name"] for c in profile["columns"]] == ["station", "value", "temp"]
    assert {c["name"]: c["dtype"] for c in profile["columns"]}["value"] == "float64"
    assert profile["sample"][0]["station"] == "Café"
    assert rec["read_overrides"]["patterns"] == ["weather/odd.csv"]
    assert sha(path) == before                                        # original untouched
    # Without overrides the same file is read differently (proves the override is effective).
    env["overrides"].write_text("overrides: {}\n", encoding="utf-8")
    plain = inspect(env)["records"][0]["details"]["tables"][0]["profile"]
    assert [c["name"] for c in plain["columns"]] != ["station", "value", "temp"]


def test_excel_sheet_and_header_overrides(env):
    from openpyxl import Workbook

    wb = Workbook()
    wb.active.title = "Notes"
    wb["Notes"].append(["free text notes"])
    data = wb.create_sheet("Data")
    for row in (["Title of table"], ["Source line"], ["a", "b"], [1, 2], [3, 4]):
        data.append(row)
    path = env["raw"] / "vehicle" / "book.xlsx"
    wb.save(path)
    env["overrides"].write_text('overrides:\n  "vehicle/":\n    sheet: "Data"\n    header_row: 2\n', encoding="utf-8")
    tables = inspect(env)["records"][0]["details"]["tables"]
    assert len(tables) == 1 and tables[0]["name"] == "Data"
    assert [c["name"] for c in tables[0]["profile"]["columns"]] == ["a", "b"]
    assert tables[0]["profile"]["n_rows"] == 2
    # Sheet by 0-based index gives the same result.
    env["overrides"].write_text('overrides:\n  "vehicle/book.xlsx":\n    sheet: 1\n    header_row: 2\n', encoding="utf-8")
    assert inspect(env)["records"][0]["details"]["tables"][0]["name"] == "Data"


def test_invalid_overrides_are_reported_not_fatal(env):
    pd.DataFrame({"a": [1]}).to_excel(env["raw"] / "vehicle" / "v.xlsx", index=False)
    pd.DataFrame({"a": [1]}).to_csv(env["raw"] / "vehicle" / "v.csv", index=False)
    env["overrides"].write_text(
        'overrides:\n'
        '  "vehicle/v.csv":\n    decimal: "ab"\n    colour: "red"\n'
        '  "vehicle/v.xlsx":\n    sheet: "Nope"\n', encoding="utf-8")
    report = inspect(env)
    errors = report["read_overrides"]["errors"]
    assert len(errors) == 1 and "decimal" in errors[0] and "colour" in errors[0]
    by_path = {r["path"]: r for r in report["records"]}
    assert by_path["vehicle/v.csv"]["status"] == "OK"                  # invalid entry ignored
    xlsx = by_path["vehicle/v.xlsx"]
    assert xlsx["status"] == "ERROR" and "Nope" in " ".join(m["text"] for m in xlsx["messages"])
    # Broken YAML must not crash either.
    env["overrides"].write_text("overrides: [unclosed\n", encoding="utf-8")
    assert "invalid YAML" in inspect(env)["read_overrides"]["errors"][0]


def test_overrides_apply_in_validation(env):
    (env["raw"] / "weather" / "odd.csv").write_bytes(CSV_WITH_PREAMBLE.encode("cp1252"))
    env["overrides"].write_text('overrides:\n  "weather/*.csv":\n    delimiter: ";"\n    decimal: ","\n'
                                '    skip_rows: 2\n    encoding: cp1252\n', encoding="utf-8")
    rec = run_validation(env["raw"], progress=False, overrides_path=env["overrides"])["records"][0]
    checks = {(i["check"], i["severity"]) for i in rec["issues"]}
    assert ("read_overrides", "INFO") in checks
    assert rec["facts"]["columns"]["value"] == "float64"


# =============================================================================
# 3. Checksums
# =============================================================================
def test_checksum_record_and_verify_detects_changes(env):
    raw, manifest = env["raw"], env["manifest"]
    a, b, c = raw / "traffic" / "a.csv", raw / "traffic" / "b.csv", raw / "weather" / "c.csv"
    for p, text in ((a, "x\n1\n"), (b, "y\n2\n"), (c, "z\n3\n")):
        p.write_text(text)
    result = checksums.record(raw, manifest)
    assert result["recorded"]["added"] == 3
    rows = checksums.load_manifest(manifest)
    assert set(rows) == {"traffic/a.csv", "traffic/b.csv", "weather/c.csv"}
    assert rows["traffic/a.csv"]["sha256"] == sha(a) and rows["traffic/a.csv"]["size_bytes"] == str(a.stat().st_size)
    assert rows["traffic/a.csv"]["recorded_at"]
    assert checksums.compare(raw, manifest)["ok"]

    a.write_text("x\n9\n")                                            # changed (same size)
    b.unlink()                                                         # missing
    (raw / "traffic" / "new.csv").write_text("n\n")                    # new
    res = checksums.compare(raw, manifest)
    assert [e["relative_path"] for e in res["changed"]] == ["traffic/a.csv"]
    assert [e["relative_path"] for e in res["missing"]] == ["traffic/b.csv"]
    assert [e["relative_path"] for e in res["new"]] == ["traffic/new.csv"]
    assert res["ok"] is False

    checksums.record(raw, manifest)                                    # default: never accept changes silently
    rows = checksums.load_manifest(manifest)
    assert rows["traffic/a.csv"]["sha256"] != sha(a) and "traffic/b.csv" in rows and "traffic/new.csv" in rows
    checksums.record(raw, manifest, update_changed=True, prune_missing=True)
    rows = checksums.load_manifest(manifest)
    assert rows["traffic/a.csv"]["sha256"] == sha(a) and "traffic/b.csv" not in rows
    assert checksums.compare(raw, manifest)["ok"]


def test_checksum_duplicates_quick_mode_and_integrity_section(env):
    raw, manifest = env["raw"], env["manifest"]
    (raw / "traffic" / "one.csv").write_text("same\n")
    (raw / "external" / "copy.csv").write_text("same\n")
    checksums.record(raw, manifest)
    res = checksums.compare(raw, manifest, quick=True)
    assert res["summary"]["unchanged"] == 2 and res["mode"].startswith("quick")
    assert res["duplicates"] == [["external/copy.csv", "traffic/one.csv"]]
    (raw / "weather" / "late.csv").write_text("late\n")
    integ = inspect(env)["integrity"]
    assert integ["manifest_exists"] and integ["unrecorded_files"] == ["weather/late.csv"]


def test_checksum_errors_and_empty_dir(env, tmp_path):
    from scripts.raw_checksums import main as checksum_cli

    empty = tmp_path / "empty_raw"
    empty.mkdir()
    res = checksums.record(empty, env["manifest"])
    assert res["recorded"]["total_entries"] == 0 and env["manifest"].exists()
    assert checksums.compare(empty, env["manifest"])["ok"]
    # Verify without a manifest -> exit code 1, no crash.
    assert checksum_cli(["verify", "--raw-dir", str(empty), "--manifest", str(tmp_path / "none.csv"), "--quiet"]) == 1
    # Corrupt manifest header -> clear error, exit code 1.
    bad = tmp_path / "bad.csv"
    bad.write_text("path,hash\nx,y\n")
    with pytest.raises(ValueError):
        checksums.load_manifest(bad)
    assert checksum_cli(["verify", "--raw-dir", str(empty), "--manifest", str(bad), "--quiet", "--no-save"]) == 1
    assert "error" in checksums.quick_status(empty, [], bad)


# =============================================================================
# 4. Catalog integration
# =============================================================================
def test_catalog_checks_and_multi_file_registration(env):
    raw = env["raw"]
    (raw / "air_quality" / "cpcb").mkdir()
    for name in ("a.csv", "b.csv"):
        pd.DataFrame({"v": [1]}).to_csv(raw / "air_quality" / "cpcb" / name, index=False)
    pd.DataFrame({"v": [1]}).to_csv(raw / "vehicle" / "specs.csv", index=False)
    (raw / "vehicle" / "readme.txt").write_text("notes")
    write_catalog(env["catalog"], [
        complete_row(dataset_id="AQ-001", dataset_category="air_quality", raw_path="air_quality/cpcb/", license="VERIFY"),
        complete_row(dataset_id="AQ-001", dataset_category="air_quality", raw_path="air_quality/other/"),
        complete_row(dataset_id="", dataset_category="vehicle", raw_path="vehicle/x.csv"),
        complete_row(dataset_id="VH-001", dataset_category="vehicle", raw_path="vehicle/none/*.csv",
                     original_source="", geographic_coverage="", time_coverage=""),
    ])
    catalog_before = sha(env["catalog"])
    report = inspect(env)
    cat = report["catalog"]
    messages = [i["message"] for i in cat["issues"]]
    assert any("used more than once" in m for m in messages)
    assert any(m == "Entry has no dataset_id." for m in messages)
    incomplete = {i["dataset_id"]: i["field"] for i in cat["issues"] if i["message"].startswith("Incomplete metadata")}
    assert incomplete["AQ-001"] == "license"
    assert incomplete["VH-001"] == "original_source,geographic_coverage,time_coverage"
    assert any("matches no files" in i["message"] and i["dataset_id"] == "VH-001" for i in cat["issues"])
    assert cat["unregistered_files"] == ["vehicle/specs.csv"]
    assert cat["unregistered_documentation"] == ["vehicle/readme.txt"]
    aq = next(d for d in cat["datasets"] if d["dataset_id"] == "AQ-001" and d["file_count"])
    assert aq["files"] == ["air_quality/cpcb/a.csv", "air_quality/cpcb/b.csv"]   # several files, one dataset
    by_path = {r["path"]: r for r in report["records"]}
    assert by_path["air_quality/cpcb/a.csv"]["dataset_ids"] == ["AQ-001"]
    assert by_path["vehicle/specs.csv"]["registered"] is False
    assert sha(env["catalog"]) == catalog_before                     # catalog is never written
    render_inspection_markdown(report)


def test_catalog_missing_or_malformed(env):
    pd.DataFrame({"v": [1]}).to_csv(env["raw"] / "traffic" / "t.csv", index=False)
    cat = inspect(env)["catalog"]                                     # catalog file does not exist
    assert cat["exists"] is False and cat["unregistered_files"] == ["traffic/t.csv"]
    write_catalog(env["catalog"], [{"dataset_id": "TR-001"}], columns=["dataset_id", "dataset_name"])
    entries, issues, usable = load_catalog(env["catalog"])
    assert usable is False and any(i["severity"] == "ERROR" and "raw_path" in i["message"] for i in issues)
    assert inspect(env)["catalog"]["unregistered_files"] == ["traffic/t.csv"]


def test_catalog_sidecars_follow_their_shapefile(env):
    import geopandas as gpd
    from shapely.geometry import Point

    gpd.GeoDataFrame({"n": [1]}, geometry=[Point(77.6, 12.97)], crs="EPSG:4326").to_file(
        env["raw"] / "road_network" / "pts.shp")
    write_catalog(env["catalog"], [complete_row(dataset_id="RN-001", dataset_category="road_network",
                                                raw_path="road_network/pts.shp")])
    files = discover_files(env["raw"])
    cat = check_catalog(env["raw"], files, CATEGORIES, env["catalog"])
    assert cat["unregistered_files"] == []
    assert cat["file_to_datasets"]["road_network/pts.dbf"] == ["RN-001"]


# =============================================================================
# 5. Multi-file dataset consistency
# =============================================================================
def test_dataset_consistency_across_files(env):
    folder = env["raw"] / "traffic" / "counts"
    folder.mkdir()
    pd.DataFrame({"date": ["2024-01-05", "2024-01-06"], "count": [10, 12], "speed": [30.0, 31.0]}).to_csv(
        folder / "f1.csv", index=False)
    pd.DataFrame({"date": ["13/01/2024", "14/01/2024"], "count": ["12a", "15"]}).to_csv(
        folder / "f2.csv", index=False)                               # other date format, text counts, no 'speed'
    (folder / "f3.csv").write_bytes((folder / "f1.csv").read_bytes())  # exact duplicate of f1
    pd.DataFrame({"date": ["01/13/2024", "01/14/2024"], "count": [1, 2], "speed": [5.0, 6.0]}).to_csv(
        folder / "f4.csv", index=False)                               # month-first
    write_catalog(env["catalog"], [complete_row(dataset_id="TR-001", dataset_category="traffic",
                                                raw_path="traffic/counts/*.csv",
                                                expected_columns="date;count;speed")])
    report = inspect(env)
    ds = next(d for d in report["dataset_consistency"] if d["dataset_id"] == "TR-001")
    checks = {(i["check"], i["severity"]) for i in ds["issues"]}
    assert ds["counts"]["total_files"] == 4
    assert ("schema", "WARNING") in checks
    assert ("dtype_consistency", "WARNING") in checks                 # int64 vs object
    assert ("date_format", "WARNING") in checks
    assert ds["date_formats"]["(table)"]["date"]["day_month_order"].get("day-first") == 1
    assert ds["date_formats"]["(table)"]["date"]["day_month_order"].get("month-first") == 1
    problems = {p["path"]: p["missing"] for p in ds["expected_columns"]["files_with_problems"]}
    assert problems == {"traffic/counts/f2.csv": ["speed"]}
    assert ds["duplicate_files"] == [["traffic/counts/f1.csv", "traffic/counts/f3.csv"]]
    assert ds["status"] == "WARNING"
    md = render_inspection_markdown(report)
    assert "TR-001" in md and "Multi-file dataset consistency" in md


def test_single_file_dataset_checks_expected_columns(env):
    pd.DataFrame({"Station Name": ["a"], "pm25": [1.0]}).to_csv(env["raw"] / "air_quality" / "s.csv", index=False)
    write_catalog(env["catalog"], [complete_row(dataset_id="AQ-002", dataset_category="air_quality",
                                                raw_path="air_quality/s.csv",
                                                expected_columns="station_name;pm25;no2")])
    ds = inspect(env)["dataset_consistency"][0]
    problem = ds["expected_columns"]["files_with_problems"][0]
    assert problem["missing"] == ["no2"]
    assert problem["different_spelling"] == {"station_name": ["Station Name"]}


def test_consistency_naming_variants_and_properties(tmp_path):
    def member(path, cols, props=None):
        return {"path": path, "status": "OK", "kind": "csv", "extension": ".csv", "size_bytes": 0,
                "tables": {"(table)": {"columns": cols, "n_rows": 1, "date_formats": {}}},
                "properties": props or {}, "error": None}

    result = analyse_group([member("a.csv", {"PM2.5": "float64"}, {"crs": "EPSG:4326"}),
                            member("b.csv", {"pm2_5": "float64"}, {"crs": "EPSG:32643"})], "grp", tmp_path)
    assert result["schema"]["(table)"]["naming_variants"] == {"pm25": ["PM2.5", "pm2_5"]}
    assert "crs" in result["differing_properties"]


def test_date_format_profile():
    prof = date_format_profile(pd.Series(["05/01/2024", "13/02/2024", "1/3/2024"]))
    assert prof["order"] == "day-first" and prof["signatures"] == {"9/9/Y": 3}
    assert date_format_profile(pd.Series(["12", "13", "14"])) is None   # numbers, not dates
    assert date_format_profile(pd.Series(["alpha", "beta"])) is None


# =============================================================================
# Empty data directory with all new features
# =============================================================================
def test_empty_directory_with_new_features(env):
    write_catalog(env["catalog"], [])
    report = inspect(env)
    assert report["summary"]["total_files"] == 0
    assert report["catalog"]["entry_count"] == 0 and report["catalog"]["unregistered_files"] == []
    assert report["dataset_consistency"] == []
    assert report["integrity"]["manifest_exists"] is False
    render_inspection_markdown(report)
    json.dumps(sanitize(report))
    assert checksums.record(env["raw"], env["manifest"])["recorded"]["total_entries"] == 0
    assert run_validation(env["raw"], progress=False, overrides_path=env["overrides"])["summary"]["validated_items"] == 0
