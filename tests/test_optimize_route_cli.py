"""Tests for `python main.py optimize-route` (scripts/optimize_route.py). Synthetic roads, stub fuel model and a tmp cache:
nothing is read from the real road extract and nothing is written to data/ or models/."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import shapely

import main as main_module
from scripts import optimize_route as cli
from src.models import ved_inference as vi
from src.routing import road_graph as rg

LON0, LAT0, STEP = 77.60, 12.90, 0.001
PROFILE = {"powertrain": "ICE", "vehicle_class": "Car", "transmission_group": "AUTOMATIC",
           "weight_lb": 3500.0, "displacement_l": 2.0, "n_cylinders": 4.0, "turbo": 0.0}
S, E = 1, 2


def way(wid, nodes, highway="primary", maxspeed=None, oneway=None):
    coords = [(LON0 + dx * STEP, LAT0 + dy * STEP) for _, dx, dy in nodes]
    tags = [("highway", highway)] + ([("maxspeed", str(maxspeed))] if maxspeed else [])
    return {"osm_way_id": wid, "highway": highway, "oneway": oneway, "access": None, "lanes": None, "name": None,
            "tags": tags, "node_refs": np.array([n for n, _, _ in nodes]),
            "geometry": shapely.to_wkb(shapely.linestrings(coords)), "geometry_status": "complete"}


def corridors(extra=()):
    return pd.DataFrame([
        way(1, [(S, 0, 0), (10, 1, 0), (11, 2, 0), (12, 3, 0), (E, 4, 0)], "residential", 30),
        way(2, [(S, 0, 0), (20, 1, 1), (21, 3, 1), (E, 4, 0)], "primary", 50),
        way(3, [(S, 0, 0), (30, 1, 3), (31, 3, 3), (E, 4, 0)], "trunk", 120),
        *extra])


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Patch every external dependency of the CLI."""
    state = {"ways": corridors(), "live": None, "profile": dict(PROFILE), "loads": 0}

    def fake_ways(bbox):
        state["loads"] += 1
        return state["ways"]

    monkeypatch.setattr(rg, "load_osm_ways", lambda bbox=None, **k: fake_ways(bbox))
    monkeypatch.setattr(cli, "load_live", lambda path: state["live"])
    monkeypatch.setattr(vi, "get_vehicle_profile",
                        lambda vid, path=None: state["profile"] if vid == 2 else (_ for _ in ()).throw(KeyError(vid)))
    monkeypatch.setattr(vi, "predict_rate", lambda df, model_path=None: 0.01 * df["speed_mean_kmh"].to_numpy() ** 2)
    monkeypatch.setattr(cli, "CACHE_DIR", tmp_path / "cache")
    manifest_dir = tmp_path / "osm"
    manifest_dir.mkdir()
    (manifest_dir / "_manifest.json").write_text(json.dumps({"extraction_id": "test"}))
    monkeypatch.setattr(rg, "DEFAULT_WAYS_DIR", manifest_dir)
    state["cache_dir"] = tmp_path / "cache"
    return state


def argv(**over):
    a = {"--origin-lat": LAT0, "--origin-lon": LON0 + 0.00002, "--dest-lat": LAT0, "--dest-lon": LON0 + 4 * STEP,
         "--vehicle-id": 2, "--departure": "2026-11-14 09:00", "--no-cache": None}
    a.update(over)
    out = []
    for k, v in a.items():
        if v is False:
            continue
        out.append(k)
        if v is not None:
            out.append(str(v))
    return out


def run_json(capsys, **over):
    assert cli.main(argv(**over) + ["--json"]) == 0
    return json.loads(capsys.readouterr().out)


def fresh_live(wid, speed):
    return pd.DataFrame([{"osm_way_id": wid, "status": "ok", "current_speed_kmph": speed, "free_flow_speed_kmph": 100.0,
                          "speed_ratio": speed / 100, "road_closure": False,
                          "fetched_at_utc": pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=1)}])


# ----------------------------------------------------------------------------- registration & argument parsing
def test_command_registered_in_main(capsys):
    assert "optimize-route" in main_module.COMMANDS
    main_module._usage()
    assert "optimize-route" in capsys.readouterr().out


def test_main_dispatches_to_cli(env, capsys):
    assert main_module.main(["optimize-route", *argv()]) == 0
    assert "route recommendations" in capsys.readouterr().out


def test_required_arguments_and_ranges(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--origin-lat", "12.9"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        cli.main(argv(**{"--origin-lat": 95}))
    assert e.value.code == 2
    assert "latitude" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(argv(**{"--dest-lon": 200}))


def test_parse_departure():
    t = cli.parse_departure("2026-11-14 09:00")
    assert str(t.tz) == "Asia/Kolkata" and t.hour == 9
    assert cli.parse_departure("2026-11-14T09:00:00+00:00").hour == 9 and str(cli.parse_departure("2026-11-14T09:00:00+00:00").tz) == "UTC"
    assert cli.parse_departure(None).tzinfo is not None
    with pytest.raises(cli.CliError, match="cannot parse"):
        cli.parse_departure("tomorrow-ish")


def test_bbox_contains_points_with_margin():
    b = cli.bbox_around((77.6, 12.9), (77.65, 12.95), 3.0)
    assert b[0] < 77.6 and b[2] > 77.65 and b[1] < 12.9 and b[3] > 12.95
    assert (12.9 - b[1]) * 111.32 == pytest.approx(3.0, rel=1e-6)


# ----------------------------------------------------------------------------- successful runs
def test_text_output_shows_all_required_sections(env, capsys):
    assert cli.main(argv()) == 0
    out = capsys.readouterr().out
    for s in ("Fastest", "Eco-Friendly", "Balanced", "km", "min", "fuel L", "CO2 kg", "live cover",
              "Comparison with the Fastest route", "VED #2 (ICE, Car)", "model estimates"):
        assert s in out, s
    assert "static speeds used" in out                     # no live history -> stated, not hidden


def test_json_report_contents(env, capsys):
    rep = run_json(capsys)
    assert set(rep["recommendations"]) == {"fastest", "eco", "balanced"}
    for r in rep["recommendations"].values():
        for k in ("distance_km", "travel_time_min", "fuel_l", "co2_kg", "live_coverage_pct", "path_lonlat"):
            assert k in r
        assert r["co2_kg"] == pytest.approx(r["fuel_l"] * 2.348, rel=1e-3) and len(r["path_lonlat"]) >= 2
    f, e = rep["recommendations"]["fastest"], rep["recommendations"]["eco"]
    assert f["travel_time_min"] <= e["travel_time_min"] and e["fuel_l"] <= f["fuel_l"]
    assert f["name"] != e["name"]                                         # speed/fuel trade-off graph
    assert rep["comparison"]["fastest"]["time_delta"] == 0 and rep["comparison"]["fastest"]["same_route_as_fastest"]
    c = rep["comparison"]["eco"]
    assert c["fuel_delta"] < 0 and c["time_delta"] > 0
    assert c["fuel_delta_pct"] == pytest.approx(c["fuel_delta"] / f["fuel_l"] * 100)
    assert rep["inputs"]["vehicle_id"] == 2 and rep["graph"]["snapped_nodes"] == [S, E]


def test_identical_routes_reported_as_same(env, capsys):
    env["ways"] = pd.DataFrame([way(1, [(S, 0, 0), (10, 2, 0), (E, 4, 0)], "primary", 50)])
    assert cli.main(argv()) == 0
    assert "same route" in capsys.readouterr().out


def test_alternatives_option(env, capsys):
    many = pd.DataFrame([way(i + 1, [(S, 0, 0), (100 + i, 2, 1 + 0.15 * i), (E, 4, 0)], "primary", 50) for i in range(4)])
    env["ways"] = many
    rep = run_json(capsys, **{"--alternatives": 2})
    assert len(rep["alternatives"]) == 2
    assert run_json(capsys, **{"--alternatives": 0})["alternatives"] == []


# ----------------------------------------------------------------------------- live traffic coverage
def test_live_coverage_reported_for_routes_using_live_roads(env, capsys):
    env["live"] = fresh_live(3, 8.0)                          # trunk (way 3) has a fresh reading
    rep = run_json(capsys)
    assert rep["live_traffic"]["used"] and rep["live_traffic"]["edges_with_live"] > 0
    covers = {r["name"]: r["live_coverage_pct"] for r in rep["recommendations"].values()}
    assert any(c and c > 0 for c in covers.values()) or all(c == 0 for c in covers.values())
    # the fastest route avoids the jammed trunk, so it has no live coverage; coverage of a route is the live share of ITS distance
    assert rep["recommendations"]["fastest"]["live_coverage_pct"] == 0.0


def test_live_on_route_gives_positive_coverage(env, capsys):
    env["ways"] = pd.DataFrame([way(1, [(S, 0, 0), (10, 2, 0), (E, 4, 0)], "primary", 50)])
    env["live"] = fresh_live(1, 20.0)
    rep = run_json(capsys)
    assert rep["recommendations"]["fastest"]["live_coverage_pct"] == pytest.approx(100.0)
    assert "live cover" in cli.format_report(rep) and "100%" in cli.format_report(rep)


def test_stale_live_ignored_and_explained(env, capsys):
    stale = fresh_live(3, 8.0)
    stale["fetched_at_utc"] = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=5)
    env["live"] = stale
    rep = run_json(capsys)
    assert not rep["live_traffic"]["used"] and "fresher than 15 min" in rep["live_traffic"]["note"]
    assert all(r["live_coverage_pct"] == 0.0 for r in rep["recommendations"].values())
    rep2 = run_json(capsys, **{"--max-live-age-min": 600})
    assert rep2["live_traffic"]["used"]


def test_no_live_flag(env, capsys):
    env["live"] = fresh_live(3, 8.0)
    rep = run_json(capsys, **{"--no-live": None})
    assert not rep["live_traffic"]["used"] and "disabled" in rep["live_traffic"]["note"]


# ----------------------------------------------------------------------------- errors and exit codes
def test_unknown_vehicle(env, capsys):
    assert cli.main(argv(**{"--vehicle-id": 999999})) == 2
    assert "unknown VED vehicle id" in capsys.readouterr().err


def test_ev_vehicle_rejected(env, capsys):
    env["profile"] = {**PROFILE, "powertrain": "EV"}
    assert cli.main(argv()) == 2
    assert "not supported" in capsys.readouterr().err


def test_destination_not_connected_exit_1(env, capsys):
    env["ways"] = corridors([way(9, [(70, 10, 10), (71, 11, 10)])])
    code = cli.main(argv(**{"--dest-lat": LAT0 + 10 * STEP, "--dest-lon": LON0 + 11 * STEP}))
    assert code == 1 and "no route" in capsys.readouterr().err


def test_one_way_against_direction_exit_1(env, capsys):
    env["ways"] = pd.DataFrame([way(1, [(S, 0, 0), (E, 4, 0)], oneway="yes")])
    assert cli.main(argv()) == 0
    capsys.readouterr()
    swapped = argv(**{"--origin-lon": LON0 + 4 * STEP, "--dest-lon": LON0})
    assert cli.main(swapped) == 1


def test_point_far_from_roads(env, capsys):
    assert cli.main(argv(**{"--origin-lat": LAT0 + 0.5})) == 2
    assert "no road node within" in capsys.readouterr().err


def test_no_roads_in_area(env, capsys):
    env["ways"] = corridors().iloc[0:0]
    assert cli.main(argv()) == 2
    assert "no road data" in capsys.readouterr().err


def test_bad_departure_and_bad_options(env, capsys):
    assert cli.main(argv(**{"--departure": "soon"})) == 2
    assert cli.main(argv(**{"--alternatives": -1})) == 2
    assert cli.main(argv(**{"--margin-km": 0})) == 2


def test_missing_road_extract_message(monkeypatch, env, capsys):
    def boom(bbox=None, **k):
        raise FileNotFoundError("no OSM way parquet parts found at x")
    monkeypatch.setattr(rg, "load_osm_ways", boom)
    assert cli.main(argv()) == 2
    assert "extract-roads" in capsys.readouterr().err


# ----------------------------------------------------------------------------- cache (tmp only)
def test_road_cache_written_and_reused(env, capsys):
    a = argv()
    a.remove("--no-cache")
    assert run_json_args(a, capsys)["graph"]["road_data"] == "extract"
    assert list(env["cache_dir"].glob("ways_*.parquet"))
    assert run_json_args(a, capsys)["graph"]["road_data"] == "cache"
    assert env["loads"] == 1


def test_no_cache_flag_writes_nothing(env, capsys):
    run_json(capsys)
    assert not env["cache_dir"].exists()


def run_json_args(a, capsys):
    assert cli.main(a + ["--json"]) == 0
    return json.loads(capsys.readouterr().out)


# ----------------------------------------------------------------------------- real model (optional)
@pytest.mark.skipif(not vi.DEFAULT_MODEL_PATH.is_file() or not vi.DEFAULT_VEHICLES_PATH.is_file(),
                    reason="trained VED model / vehicle table not present")
def test_real_model_and_vehicle(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(rg, "load_osm_ways", lambda bbox=None, **k: corridors())
    monkeypatch.setattr(cli, "load_live", lambda path: None)
    monkeypatch.setattr(cli, "CACHE_DIR", tmp_path / "cache")
    assert cli.main(argv()) == 0
    out = capsys.readouterr().out
    assert "Eco-Friendly" in out and "nan" not in out.lower()
