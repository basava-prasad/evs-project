"""City planner, turn-by-turn directions, web API and navigation wording.

Synthetic roads in a temporary folder only: no real data, no trained model, no network.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely

from app import create_app
from src.models import traffic_models as T
from src.routing import city_data as cd
from src.routing import city_router as cr
from src.routing import directions as dr

ROOT = Path(__file__).resolve().parents[1]
LON0, LAT0, STEP = 77.60, 12.90, 0.003           # ~330 m blocks
SIZE = 6


def node(i, j):
    return 1000 + j * SIZE + i


def way(wid, name, refs, coords, highway="secondary", tags=None, oneway=None):
    return {"osm_way_id": wid, "highway": highway, "oneway": oneway, "access": None, "lanes": None, "name": name,
            "tags": list((tags or {}).items()), "node_refs": np.array(refs), "geometry_status": "complete",
            "geometry": shapely.to_wkb(shapely.linestrings(coords))}


def grid_ways():
    rows = []
    for j in range(SIZE):
        rows.append(way(100 + j, f"Cross {j}", [node(i, j) for i in range(SIZE)],
                        [(LON0 + i * STEP, LAT0 + j * STEP) for i in range(SIZE)]))
    for i in range(SIZE):
        rows.append(way(200 + i, f"Main {i}", [node(i, j) for j in range(SIZE)],
                        [(LON0 + i * STEP, LAT0 + j * STEP) for j in range(SIZE)],
                        highway="primary" if i == 0 else "residential"))
    return pd.DataFrame(rows)


class FlatExposure:
    def lookup(self, lon, lat, month, dow):
        return np.clip((np.asarray(lon) - LON0) / (SIZE * STEP), 0, 1)


def fake_rate(speeds, vehicle, departure):
    return 0.6 + 0.0009 * (np.asarray(speeds) - 20) ** 2


def make_router(tmp_path, ways=None, rules=None):
    if rules is not None:
        rules.to_parquet(tmp_path / cd.RESTRICTIONS_FILE.name, index=False)
    cd.build_city_graph(grid_ways() if ways is None else ways, out_dir=tmp_path, bbox=(77.5, 12.8, 77.7, 13.0))
    model = {"model": T.ConstantMean().fit(None, [0.8]), "features": T.CITY_FEATURES, "name": "test"}
    return cr.CityRouter(city_dir=tmp_path, speed_model=model, exposure=FlatExposure(), rate_function=fake_rate,
                         live_root=tmp_path / "no_live")


def at(i, j):
    return LON0 + i * STEP, LAT0 + j * STEP


# ----------------------------------------------------------------------------- three routes
@pytest.mark.parametrize("a,b", [((0, 0), (5, 5)), ((0, 2), (5, 2)), ((1, 1), (4, 3)), ((5, 5), (0, 1))])
def test_three_routes_are_always_different(tmp_path, a, b):
    res = make_router(tmp_path).plan(at(*a), at(*b), departure="2026-11-30 18:00")
    routes = res["routes"]
    assert [r["id"] for r in routes] == ["fastest", "eco", "balanced"]
    assert len({json.dumps(r["coords"]) for r in routes}) == 3
    fast = routes[0]
    for r in routes:
        assert r["coords"][0] == fast["coords"][0] and r["coords"][-1] == fast["coords"][-1]
        assert r["duration_s"] >= fast["duration_s"] - 1e-6                 # "Fastest" is never beaten
        assert r["co2_kg"] == pytest.approx(r["fuel_l"] * 2.348, rel=1e-3)
    assert routes[1]["fuel_l"] <= routes[2]["fuel_l"] + 1e-9                # eco is the thriftier alternative
    assert all(r["shared_with_fastest"] <= 0.97 for r in routes[1:])
    # "Eco" is only ever shown on the route that really burns the least fuel
    eco_labelled = [r for r in routes if "Eco" in r["label"]]
    assert len(eco_labelled) == 1 and eco_labelled[0]["lowest_fuel"]
    if routes[1]["fuel_l"] >= fast["fuel_l"]:
        assert (fast["label"], routes[1]["label"]) == ("Fastest · Eco", "Second Best")
        cleaner = routes[2]["exposure"] < min(fast["exposure"], routes[1]["exposure"]) - 1
        assert routes[2]["label"] == ("Cleaner Air" if cleaner else "Balanced")
    else:
        assert (fast["label"], routes[1]["label"], routes[2]["label"]) == ("Fastest", "Eco", "Balanced")


def test_a_single_road_is_reported_honestly(tmp_path):
    ways = pd.DataFrame([way(1, "Only Road", [1, 2, 3], [at(0, 0), at(1, 0), at(2, 0)])])
    res = make_router(tmp_path, ways).plan(at(0, 0), at(2, 0), departure="2026-11-30 18:00")
    assert [r["id"] for r in res["routes"]] == ["fastest"]
    assert "Only 1 different drivable route" in res["message"]


def test_route_totals_and_steps_agree(tmp_path):
    res = make_router(tmp_path).plan(at(0, 0), at(4, 4), departure="2026-11-30 09:00")
    for r in res["routes"]:
        steps = r["steps"]
        assert steps[0]["type"] == "depart" and steps[-1]["type"] == "arrive"
        assert sum(s["distance_m"] for s in steps) == pytest.approx(r["distance_m"], rel=0.01)
        assert sum(s["duration_s"] for s in steps) == pytest.approx(r["duration_s"], rel=0.01)
        assert any(s["type"] in ("turn", "keep") for s in steps)
        assert r["traffic"][0][0] == 0 and r["traffic"][-1][1] == len(r["coords"]) - 1


def test_bad_requests(tmp_path):
    router = make_router(tmp_path)
    with pytest.raises(cr.RouteError, match="no road within"):
        router.plan((70.0, 10.0), at(1, 1))
    with pytest.raises(cr.RouteError, match="same place"):
        router.plan(at(1, 1), at(1, 1))
    with pytest.raises(cr.RouteError, match="unknown vehicle"):
        router.plan(at(0, 0), at(1, 1), vehicle="rocket")
    with pytest.raises(cr.RouteError, match="departure"):
        router.plan(at(0, 0), at(1, 1), departure="tomorrow-ish")


# ----------------------------------------------------------------------------- turn restrictions and signals
def test_turn_restriction_is_obeyed(tmp_path):
    ways = pd.DataFrame([
        way(1, "West", [1, 2], [at(0, 1), at(1, 1)]),
        way(2, "North", [2, 3], [at(1, 1), at(1, 2)]),
        way(3, "East", [2, 4], [at(1, 1), at(2, 1)]),
        way(4, "Top", [3, 5], [at(1, 2), at(2, 2)]),
        way(5, "Side", [5, 4], [at(2, 2), at(2, 1)]),
    ])
    free = make_router(tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path, ways)
    assert free.plan(at(0, 1), at(1, 2))["routes"][0]["via"].count("North") == 1
    assert len(free.plan(at(0, 1), at(1, 2))["routes"][0]["coords"]) == 3
    (tmp_path / "b").mkdir()
    rules = pd.DataFrame([{"relation_id": 1, "rule": "no_left_turn", "from_way": 1, "via_node": 2, "to_way": 2}])
    banned = make_router(tmp_path / "b", ways, rules)
    route = banned.plan(at(0, 1), at(1, 2))["routes"][0]
    assert len(route["coords"]) == 5                                  # round the block: East, Side, Top
    assert [round(x, 6) for x in route["coords"][2]] == [round(x, 6) for x in at(2, 1)]


def test_signal_cluster_counts_once():
    lon = np.array([77.6000, 77.6001, 77.6030])
    lat = np.array([12.9000, 12.9000, 12.9000])
    zone = cd.signal_zones(lon, lat, np.array([77.6000, 77.6001]), np.array([12.9000, 12.9000]))
    assert zone[0] == zone[1] >= 0 and zone[2] == -1


# ----------------------------------------------------------------------------- directions
def steps_for(points, names, side_roads=(), roundabout=()):
    lon = [p[0] for p in points]
    lat = [p[1] for p in points]
    roads = [dr.Road(n, "", "secondary", i in roundabout) for i, n in enumerate(names)]

    def branches(n):
        out = []
        for k in (n - 1, n + 1):
            if 0 <= k < len(points):
                out.append(dr.Branch(*points[k], k, roads[min(n, k)]))
        out += [dr.Branch(*xy, 100 + i, road) for i, (at_node, xy, road) in enumerate(side_roads) if at_node == n]
        return out

    return dr.build_steps(lon, lat, roads, list(range(len(points))), branches)


def test_turn_right_and_left_wording():
    north_then_east = [at(0, 0), at(0, 1), at(1, 1)]
    steps = steps_for(north_then_east, ["A Road", "B Road"], [(1, at(0, 2), dr.Road("A Road"))])
    assert [s["text"] for s in steps] == ["Head north on A Road", "Turn right onto B Road",
                                          "You have arrived at your destination"]
    assert steps[0]["distance_m"] == pytest.approx(334, abs=4)
    west = steps_for([at(1, 0), at(1, 1), at(0, 1)], ["A Road", "B Road"], [(1, at(1, 2), dr.Road("A Road"))])
    assert west[1]["text"] == "Turn left onto B Road" and west[1]["modifier"] == "left"


def test_a_bend_is_not_a_turn():
    steps = steps_for([at(0, 0), at(0, 1), at(1, 1)], ["Bend Road", "Bend Road"])
    assert [s["type"] for s in steps] == ["depart", "arrive"]


def test_roundabout_counts_exits():
    points = [at(0, 0), at(0, 1), at(0.3, 1.3), at(0.6, 1.6), at(0.6, 2.6)]
    side = [(2, at(-0.5, 1.8), dr.Road("First Exit"))]
    steps = steps_for(points, ["In Road", "", "", "Out Road"], side, roundabout={1, 2})
    assert steps[1]["text"] == "At the roundabout, take the 2nd exit onto Out Road"
    assert [dr.ordinal(n) for n in (1, 2, 3, 4, 11, 21)] == ["1st", "2nd", "3rd", "4th", "11th", "21st"]


# ----------------------------------------------------------------------------- web API
def test_web_api(tmp_path):
    client = create_app(make_router(tmp_path)).test_client()
    page = client.get("/")
    assert page.status_code == 200 and b'id="map"' in page.data
    for ref in ("static/css/style.css", "static/js/guidance.js", "static/js/app.js"):
        assert ref.encode() in page.data and (ROOT / ref).is_file()
    assert client.get("/api/search?q=cross").get_json()["results"][0]["name"].startswith("Cross")
    a, b = at(0, 0), at(5, 5)
    res = client.get(f"/api/route?from={a[1]},{a[0]}&to={b[1]},{b[0]}&departure=2026-11-30T18:00")
    assert res.status_code == 200 and len(res.get_json()["routes"]) == 3
    bad = client.get("/api/route?from=abc&to=1,2")
    assert bad.status_code == 422 and "starting point" in bad.get_json()["error"]
    t = client.get(f"/api/traffic?bbox={LON0 - 0.01},{LAT0 - 0.01},{LON0 + 0.03},{LAT0 + 0.03}")
    assert t.status_code == 200 and t.get_json()["features"]
    assert client.get("/api/status").get_json()["traffic_model"]["name"] == "test"


def test_app_js_uses_only_ids_that_exist():
    import re

    html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "js" / "app.js").read_text(encoding="utf-8")
    missing = {i for i in re.findall(r"\$\('([A-Za-z]+)'\)", js) if f'id="{i}"' not in html}
    assert not missing


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_navigation_wording():
    script = r"""
const G = require(process.argv[1]);
const route = {coords: [[77.6,12.9],[77.6,12.903],[77.603,12.903]], steps: [
  {i:0,type:'depart',modifier:'straight',text:'Head north on A',distance_m:334,duration_s:60},
  {i:1,type:'turn',modifier:'right',text:'Turn right onto B',distance_m:325,duration_s:60},
  {i:2,type:'arrive',modifier:'straight',text:'You have arrived at your destination',distance_m:0,duration_s:0}]};
const p = G.prepare(route), g = G.guidance(p, p.steps[1].at - 100), said = new Set();
console.log(JSON.stringify({d: [G.fmtDistance(96), G.fmtDistance(430), G.fmtDistance(1500)],
  s: G.sentence(g.toNext, g.next), say: G.announcement(g, said), again: G.announcement(g, said),
  now: G.announcement(G.guidance(p, p.steps[1].at - 20), said), eta: Math.round(g.seconds),
  hit: Math.round(G.project(p, [77.6001, 12.9015]).offset), icon: G.icon('turn','left').includes('scale(-1 1)')}));
"""
    out = subprocess.run(["node", "-e", script, str(ROOT / "static" / "js" / "guidance.js")], capture_output=True,
                         text=True, check=True)
    r = json.loads(out.stdout)
    assert r["d"] == ["100 m", "450 m", "1.5 km"]
    assert r["s"] == "In 100 m, turn right onto B" and r["say"] == r["s"] and r["again"] is None
    assert r["now"] == "Turn right onto B" and 70 <= r["eta"] <= 85 and 9 <= r["hit"] <= 13 and r["icon"]


# ----------------------------------------------------------------------------- traffic baseline
def test_hour_profile_fills_unseen_hours():
    hour = np.array([8] * 30 + [18] * 30)
    angle = 2 * np.pi * (hour + 0.5) / 24
    X = pd.DataFrame({"hour_sin": np.sin(angle), "hour_cos": np.cos(angle), "road_class": 2})
    y = np.where(hour == 8, 0.9, 0.6)
    m = T.HourProfile().fit(X, y)
    probe = lambda h: float(m.predict(pd.DataFrame({  # noqa: E731
        "hour_sin": [np.sin(2 * np.pi * (h + 0.5) / 24)], "hour_cos": [np.cos(2 * np.pi * (h + 0.5) / 24)], "road_class": [2]}))[0])
    assert probe(8) > probe(18)
    assert 0.55 < probe(3) < 0.95


# ----------------------------------------------------------------------------- sustainability score and datasets
def test_sustainability_score_parts_add_up(tmp_path):
    from src.routing import sustainability as su

    res = make_router(tmp_path).plan(at(0, 0), at(5, 5), departure="2026-11-30 18:00")
    for r in res["routes"]:
        s = r["sustainability"]
        assert 0 <= s["score"] <= 100 and s["grade"] in "ABCDE"
        assert abs(sum(p["points"] for p in s["parts"]) - s["score"]) <= 0.5
        assert all(0 <= p["points"] <= p["max"] for p in s["parts"])
        assert sum(p["max"] for p in s["parts"]) == 100
        assert r["congestion_profile"][0][0] == 0 and r["congestion_profile"][-1][1] == pytest.approx(1, abs=1e-3)
        assert 0 < r["speed_ratio"] <= 1
    thrifty = min(res["routes"], key=lambda r: r["fuel_l"])
    assert next(p for p in thrifty["sustainability"]["parts"] if p["key"] == "fuel")["points"] == 20
    best = {"distance_m": 1000, "co2_kg": 0.1, "fuel_l": 0.05, "exposure": 0, "signals": 0, "speed_ratio": 1.0}
    worst = {"distance_m": 1000, "co2_kg": 0.6, "fuel_l": 0.5, "exposure": 100, "signals": 5, "speed_ratio": 0.2}
    assert su.score_route(best, 0.05)["score"] == 100 and su.score_route(worst, 0.05)["score"] == 0


def test_web_api_traffic_modes_and_datasets(tmp_path):
    client = create_app(make_router(tmp_path)).test_client()
    box = f"{LON0 - 0.01},{LAT0 - 0.01},{LON0 + 0.03},{LAT0 + 0.03}"
    lines = client.get(f"/api/traffic?bbox={box}").get_json()
    assert all(0 <= f["properties"]["ratio"] <= 1 for f in lines["features"]) and lines["summary"]["km"] > 0
    heat = client.get(f"/api/traffic?bbox={box}&mode=heat").get_json()
    assert heat["features"] and heat["features"][0]["geometry"]["type"] == "Point" and heat["max_jam_km"] >= 0
    assert client.get(f"/api/traffic?bbox={box}&mode=bad").status_code == 422
    assert len(client.get("/api/sustainability").get_json()["parts"]) == 5
    listed = client.get("/api/datasets").get_json()["datasets"]
    assert {"osm-roads", "tomtom-live", "ved", "chetna-co2"} <= {d["id"] for d in listed}
    assert client.get("/api/datasets/nope").status_code == 404
    assert client.get("/api/datasets/osm-roads?offset=x").status_code == 422


def test_dataset_preview_pages(tmp_path, monkeypatch):
    from src.data import web_catalog as W

    df = pd.DataFrame({"a": np.arange(2500), "b": [f"r{i}" for i in range(2500)]})
    df.to_parquet(tmp_path / "t.parquet", row_group_size=700)
    df.to_csv(tmp_path / "t.csv", index=False)
    for name in ("t.parquet", "t.csv"):
        monkeypatch.setitem(W.BY_ID, "x", W.Dataset("x", "X", "", True, (), (), tmp_path / name))
        page = W.preview("x", offset=1395, limit=10)
        assert page["total"] == 2500 and [r[0] for r in page["rows"]] == list(range(1395, 1405))
        assert W.preview("x", offset=9999, limit=500)["rows"] == [[2499, "r2499"]]


# ----------------------------------------------------------------------------- trip insights
def test_departure_profile_covers_the_day(tmp_path):
    router = make_router(tmp_path)
    prof = router.departure_profile(at(0, 0), at(5, 5), departure="2026-11-30 18:00")
    assert prof["hours"] == list(range(24)) and prof["departure_hour"] == 18
    plan = router.plan(at(0, 0), at(5, 5), departure="2026-11-30 18:00", now=pd.Timestamp("2020-01-01", tz="UTC"))
    for r in plan["routes"]:
        v = prof["routes"][r["id"]]
        assert len(v["co2_kg"]) == 24 and all(x > 0 for x in v["co2_kg"])
        assert v["co2_kg"][18] == pytest.approx(r["co2_kg"], rel=1e-3)          # same path, same hour, same cost
        assert prof["best_hour"][r["id"]] == int(np.argmin(v["co2_kg"]))


def test_modes_and_equivalents():
    from src.routing import travel_modes as tm

    metro = {"available": True, "from": {"name": "A", "distance_m": 400}, "to": {"name": "B", "distance_m": 600},
             "ride_straight_m": 5000}
    out = tm.compare_modes(6000, 1200, 1.5, "Small petrol car", metro)
    rows = {m["key"]: m for m in out["modes"]}
    assert list(rows)[0] == "car" and rows["car"]["co2_kg"] == 1.5
    assert rows["cycle"]["co2_kg"] == 0 and rows["walk"]["note"].startswith("Long")
    assert 0 < max(rows["metro"]["co2_kg"], rows["bus"]["co2_kg"]) < rows["two_wheeler"]["co2_kg"] < rows["auto"]["co2_kg"]
    assert rows["metro"]["available"] and "Walk to A" in rows["metro"]["note"]
    none = tm.compare_modes(6000, 1200, 1.5, "car", {"available": False, "from": metro["from"], "to": metro["to"]})
    assert not next(m for m in none["modes"] if m["key"] == "metro")["available"]
    e = tm.equivalents(2.1)
    assert e["commute_year_kg"] == pytest.approx(1050) and e["commute_year_trees"] == 50 and e["tree_days"] == pytest.approx(36.5)


def test_web_api_insights_and_report(tmp_path):
    client = create_app(make_router(tmp_path)).test_client()
    a, b = at(0, 0), at(5, 5)
    q = f"from={a[1]},{a[0]}&to={b[1]},{b[0]}&departure=2026-11-30T18:00"
    res = client.get(f"/api/route?{q}").get_json()
    assert res["modes"]["modes"][0]["key"] == "car" and all("impact" in r for r in res["routes"])
    prof = client.get(f"/api/departure-profile?{q}").get_json()
    assert len(prof["routes"]["fastest"]["co2_kg"]) == 24
    page = client.get(f"/report?{q}&route=eco")
    assert page.status_code == 200 and b"report.js" in page.data and b"insights.js" in page.data
    html = page.data.decode()
    js = (ROOT / "static" / "js" / "report.js").read_text(encoding="utf-8")
    import re
    assert not {i for i in re.findall(r"\$\('([A-Za-z]+)'\)", js) if f'id="{i}"' not in html}
