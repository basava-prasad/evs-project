"""Tests for the 3D web front end's Python side (scripts/web_app.py) and static checks of frontend/.

Synthetic data and a temporary site folder only: nothing is read from the real road extract, nothing is written to data/.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely

import main as main_module
from scripts import optimize_route as cli
from scripts import web_app as web

LON0, LAT0 = 77.60, 12.90
BBOX = (LON0 - 0.01, LAT0 - 0.01, LON0 + 0.01, LAT0 + 0.01)
FRONTEND = Path(web.FRONTEND_DIR)


def way(highway, coords, status="complete"):
    return {"highway": highway, "geometry": shapely.to_wkb(shapely.linestrings(coords)) if coords else None,
            "geometry_status": status}


# ----------------------------------------------------------------------------- payloads
def test_roads_payload_projection_tiers_and_filtering():
    ways = pd.DataFrame([
        way("primary", [(LON0, LAT0), (LON0 + 0.001, LAT0)]),             # ~108 m east of the centre
        way("residential", [(LON0, LAT0), (LON0, LAT0 + 0.001)]),         # ~111 m north
        way("footway", [(LON0, LAT0), (LON0, LAT0 + 0.001)]),             # not drivable -> skipped
        way("trunk", [(LON0, LAT0), (LON0 + 0.001, LAT0)], status="incomplete"),
        {"highway": "secondary", "geometry": b"junk", "geometry_status": "complete"},
    ])
    p = web.roads_payload(ways, BBOX)
    assert p["center"] == pytest.approx([LON0, LAT0]) and p["skipped"] == 3
    tiers = [w[0] for w in p["ways"]]
    assert tiers == sorted(tiers, reverse=True)                            # small roads first, big roads drawn on top
    prim = next(w for w in p["ways"] if w[0] == web.ROAD_TIERS["primary"])
    assert prim[1:3] == [0, 0] and 100 < prim[3] < 115 and prim[4] == 0    # x east positive, y unchanged
    res = next(w for w in p["ways"] if w[0] == web.ROAD_TIERS["residential"])
    assert res[3] == 0 and 105 < res[4] < 115                              # y north positive
    assert all(isinstance(v, int) for w in p["ways"] for v in w)


def test_roads_payload_simplifies_collinear_points():
    coords = [(LON0 + i * 0.0001, LAT0) for i in range(50)]
    p = web.roads_payload(pd.DataFrame([way("primary", coords)]), BBOX)
    assert len(p["ways"][0]) == 1 + 2 * 2                                  # straight line -> 2 points


def test_dumps_turns_nan_into_null():
    out = json.loads(web.dumps({"a": float("nan"), "b": [np.float64("inf"), 1.5], "c": np.int64(3)}))
    assert out == {"a": None, "b": [None, 1.5], "c": 3}


# ----------------------------------------------------------------------------- query validation
def test_route_args_valid_and_invalid():
    a = web.route_args({"origin_lat": "12.95", "origin_lon": "77.59", "dest_lat": "12.97", "dest_lon": "77.62",
                        "vehicle_id": "2", "departure": "2026-11-14T09:00", "no_live": "1"})
    assert (a.origin_lat, a.dest_lon, a.vehicle_id, a.no_live, a.alternatives) == (12.95, 77.62, 2, True, 3)
    assert a.departure == "2026-11-14T09:00"
    with pytest.raises(ValueError, match="missing"):
        web.route_args({"origin_lat": "12.9"})
    with pytest.raises(ValueError):
        web.route_args({"origin_lat": "abc", "origin_lon": "1", "dest_lat": "1", "dest_lon": "1", "vehicle_id": "2"})
    with pytest.raises(ValueError, match="latitude"):                       # argparse error, not SystemExit
        web.route_args({"origin_lat": "95", "origin_lon": "77", "dest_lat": "12", "dest_lon": "77", "vehicle_id": "2"})


# ----------------------------------------------------------------------------- HTTP server (tmp site folder)
@pytest.fixture()
def server(tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<!doctype html><title>t</title>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("do not serve", encoding="utf-8")
    calls = {}

    def fake_plan(q):
        calls["q"] = q
        mode = q.get("mode")
        if mode == "bad":
            raise ValueError("bad input")
        if mode == "noroute":
            raise cli.CliError("no route: unreachable", code=1)
        if mode == "data":
            raise cli.CliError("unknown VED vehicle id 9", code=2)
        if mode == "boom":
            raise RuntimeError("secret internals")
        return {"report": {"ok": True, "x": float("nan")}, "roads": {"ways": []}}

    monkeypatch.setattr(web, "plan_with_roads", fake_plan)
    srv = web.make_server(port=0, directory=site)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield base, calls
    srv.shutdown()
    srv.server_close()


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read().decode(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), e.headers


def test_server_binds_localhost_only():
    srv = web.make_server(port=0)
    try:
        assert srv.server_address[0] == "127.0.0.1"
    finally:
        srv.server_close()


def test_static_files_and_health(server):
    base, _ = server
    code, body, _ = get(base + "/")
    assert code == 200 and "<title>t</title>" in body
    code, body, h = get(base + "/api/health")
    assert code == 200 and json.loads(body)["ok"] is True and h["Content-Type"].startswith("application/json")


def test_path_traversal_blocked(server):
    base, _ = server
    for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt"):
        code, body, _ = get(base + path)
        assert code == 404 and "do not serve" not in body


def test_route_endpoint_success_and_nan_safe(server):
    base, calls = server
    code, body, _ = get(base + "/api/route?origin_lat=12.9&origin_lon=77.6&dest_lat=12.95&dest_lon=77.62&vehicle_id=2")
    assert code == 200 and json.loads(body)["report"] == {"ok": True, "x": None}
    assert calls["q"]["vehicle_id"] == "2"


@pytest.mark.parametrize("mode,status,text", [("bad", 400, "bad input"), ("noroute", 404, "no route"),
                                               ("data", 422, "unknown VED vehicle"), ("boom", 500, "internal error")])
def test_route_endpoint_errors(server, mode, status, text):
    base, _ = server
    code, body, _ = get(f"{base}/api/route?mode={mode}")
    err = json.loads(body)["error"]
    assert code == status and text in err
    assert "secret internals" not in body                                  # no exception details leak


def test_unknown_api_endpoint(server):
    base, _ = server
    code, body, _ = get(base + "/api/nothing")
    assert code == 404 and "unknown API endpoint" in body


# ----------------------------------------------------------------------------- routing graph + place index
STUB_RATE = lambda df: 0.01 * df["speed_mean_kmh"].to_numpy() ** 2  # noqa: E731  (fast roads thirsty -> real trade-off)
PROFILE = {"powertrain": "ICE", "vehicle_class": "Car", "transmission_group": "AUTOMATIC",
           "weight_lb": 3500.0, "displacement_l": 2.0, "n_cylinders": 4.0, "turbo": 0.0}
STEP = 0.001


def osm_way(wid, nodes, highway="primary", maxspeed=None, oneway=None, name=None):
    coords = [(LON0 + dx * STEP, LAT0 + dy * STEP) for _, dx, dy in nodes]
    tags = [("highway", highway)] + ([("maxspeed", str(maxspeed))] if maxspeed else [])
    return {"osm_way_id": wid, "highway": highway, "oneway": oneway, "access": None, "lanes": None, "name": name,
            "tags": tags, "node_refs": np.array([n for n, _, _ in nodes]),
            "geometry": shapely.to_wkb(shapely.linestrings(coords)), "geometry_status": "complete"}


def corridor_ways():
    return pd.DataFrame([
        osm_way(1, [(1, 0, 0), (10, 1, 0), (11, 2, 0), (12, 3, 0), (2, 4, 0)], "residential", 30, name="Slow Street"),
        osm_way(2, [(1, 0, 0), (20, 1, 1), (21, 3, 1), (2, 4, 0)], "primary", 50, name="Middle Road"),
        osm_way(3, [(1, 0, 0), (30, 1, 3), (31, 3, 3), (2, 4, 0)], "trunk", 120, name="Fast Highway"),
        osm_way(4, [(10, 1, 0), (20, 1, 1)], "tertiary", 40),
        osm_way(5, [(21, 3, 1), (31, 3, 3)], "secondary", 60, oneway="yes"),
    ])


def stub_graph_payload():
    from src.routing import road_graph as rg
    g = rg.build_road_graph(corridor_ways())
    presets = [{"key": "small", "label": "Small", "vehicle_id": 8, "profile": PROFILE, "description": "stub"}]
    return g, web.graph_payload(g, presets, pd.Timestamp("2026-11-14 09:00", tz="Asia/Kolkata"), predictor=STUB_RATE)


def test_graph_payload_arrays_aligned_and_integer():
    g, p = stub_graph_payload()
    m = g.n_edges
    assert len(p["lon"]) == len(p["lat"]) == g.n_nodes
    assert len(p["u"]) == len(p["v"]) == len(p["len_dm"]) == len(p["time_cs"]) == len(p["fuel_ul"]["small"]) == m
    assert all(isinstance(x, int) for k in ("u", "v", "len_dm", "time_cs") for x in p[k])
    assert all(isinstance(x, int) and x >= 0 for x in p["fuel_ul"]["small"])
    # edge 0 keeps its real length and endpoints
    e0 = g.edges.iloc[0]
    assert p["len_dm"][0] == round(e0["length_m"] * 10)
    assert (p["lon"][p["u"][0]], p["lat"][p["u"][0]]) == pytest.approx(g.node_xy(int(e0["u"])), abs=1e-6)
    assert p["presets"] == [{"key": "small", "label": "Small", "vehicle_id": 8, "description": "stub"}]
    assert "static" in p["meta"]["speeds"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_router_matches_python_optimiser(tmp_path):
    """The in-browser Dijkstra (frontend/js/routing.js) must pick the same routes as route_optimizer.py."""
    from src.optimization import route_optimizer as ro
    g, payload = stub_graph_payload()
    (tmp_path / "graph.json").write_text(web.dumps(payload), encoding="utf-8")
    origin, dest = (LON0, LAT0), (LON0 + 4 * STEP, LAT0)
    script = tmp_path / "run.mjs"
    script.write_text(
        "import { readFileSync } from 'node:fs';\n"
        f"const R = await import({json.dumps((FRONTEND / 'js' / 'routing.js').as_uri())});\n"
        f"const G = R.buildGraph(JSON.parse(readFileSync({json.dumps(str(tmp_path / 'graph.json'))}, 'utf8')));\n"
        f"const r = R.planRoutes(G, {list(origin)}, {list(dest)}, 'small', {{ maxSnapM: 50 }}).routes;\n"
        "const out = {}; for (const [k, v] of Object.entries(r)) out[k] = { t: v.time_min, f: v.fuel_l, km: v.distance_km, n: v.edges.length };\n"
        "console.log(JSON.stringify(out));\n", encoding="utf-8")
    res = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    js = json.loads(res.stdout)
    py = ro.optimize_routes(g, PROFILE, pd.Timestamp("2026-11-14 09:00", tz="Asia/Kolkata"), origin, dest,
                            n_alternatives=0, max_snap_m=50, predictor=STUB_RATE)
    for pref in ("fastest", "eco", "balanced"):
        t = py.recommendations[pref].totals
        assert js[pref]["t"] == pytest.approx(t["travel_time_min"], rel=1e-3), pref
        assert js[pref]["f"] == pytest.approx(t["fuel_l"], rel=1e-3), pref
        assert js[pref]["km"] == pytest.approx(t["distance_km"], rel=1e-3), pref
        assert js[pref]["n"] == len(py.recommendations[pref].edge_index), pref
    assert js["fastest"]["t"] < js["eco"]["t"] and js["eco"]["f"] < js["fastest"]["f"]   # the trade-off is real


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_router_errors_and_place_search(tmp_path):
    _, payload = stub_graph_payload()
    (tmp_path / "graph.json").write_text(web.dumps(payload), encoding="utf-8")
    script = tmp_path / "err.mjs"
    script.write_text(
        "import { readFileSync } from 'node:fs';\n"
        f"const R = await import({json.dumps((FRONTEND / 'js' / 'routing.js').as_uri())});\n"
        f"const G = R.buildGraph(JSON.parse(readFileSync({json.dumps(str(tmp_path / 'graph.json'))}, 'utf8')));\n"
        "const codes = [];\n"
        f"for (const [a, b] of [[[{LON0}, {LAT0}], [{LON0 + 1}, {LAT0}]], [[{LON0}, {LAT0}], [{LON0}, {LAT0}]]]) "
        "{ try { R.planRoutes(G, a, b, 'small', { maxSnapM: 50 }); codes.push('ok'); } catch (e) { codes.push(e.code); } }\n"
        f"try {{ R.planRoutes(G, [{LON0}, {LAT0}], [{LON0 + 4 * STEP}, {LAT0}], 'truck'); }} catch (e) {{ codes.push(e.code); }}\n"
        "const places = [['Koramangala 3rd Block', 'area', 0, 0], ['Koramangala', 'area', 0, 0], ['Old Koramangala Road', 'road', 0, 0], ['Bus Stand', 'bus stop', 0, 0]];\n"
        "const hits = R.searchPlaces(places, 'koram', 5).map((p) => p[0]);\n"
        "console.log(JSON.stringify({ codes, hits, none: R.searchPlaces(places, 'zzz').length, blank: R.searchPlaces(places, '  ').length }));\n",
        encoding="utf-8")
    res = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    assert out["codes"] == ["NO_ROAD", "SAME", "VEHICLE"]
    assert out["hits"] == ["Koramangala", "Koramangala 3rd Block", "Old Koramangala Road"]    # prefix, shorter first; then word match
    assert out["none"] == 0 and out["blank"] == 0


def test_places_payload_kinds_bbox_dedupe_and_roads():
    named = pd.DataFrame([
        {"name": "Koramangala", "place": "suburb", "highway": "", "lon": LON0, "lat": LAT0},
        {"name": "Koramangala", "place": "suburb", "highway": "", "lon": LON0 + 0.001, "lat": LAT0},   # duplicate
        {"name": "MG Road Metro", "place": "", "highway": "subway_entrance", "lon": LON0, "lat": LAT0},
        {"name": "Depot", "place": "", "highway": "bus_stop", "lon": LON0, "lat": LAT0},
        {"name": "Cafe", "place": "", "highway": "", "lon": LON0, "lat": LAT0},
        {"name": "Bangalore Urban", "place": "county", "highway": "", "lon": LON0, "lat": LAT0},       # too broad
        {"name": "Far Away", "place": "suburb", "highway": "", "lon": LON0 + 1, "lat": LAT0},           # outside bbox
        {"name": "", "place": "suburb", "highway": "", "lon": LON0, "lat": LAT0},                       # no name
    ])
    out = web.places_payload(named, corridor_ways(), BBOX)["places"]
    names = [(p[0], p[1]) for p in out]
    assert names[:3] == [("Koramangala", "area"), ("MG Road Metro", "metro"), ("Fast Highway", "road")]
    assert ("Depot", "bus stop") in names and ("Cafe", "place") in names
    assert names.count(("Koramangala", "area")) == 1
    assert not any(n in ("Bangalore Urban", "Far Away", "") for n, _ in names)
    slow = next(p for p in out if p[0] == "Slow Street")
    assert slow[2] == pytest.approx(LON0 + 2 * STEP) and slow[3] == pytest.approx(LAT0)     # midpoint of the road
    assert web.places_payload(None, corridor_ways().drop(columns=["name"]), BBOX)["places"] == []


# ----------------------------------------------------------------------------- export (tmp folder)
def test_export_writes_valid_json(tmp_path, monkeypatch):
    from src.models import ved_inference
    monkeypatch.setattr(cli, "load_ways", lambda bbox, use_cache=True: (corridor_ways(), "extract"))
    monkeypatch.setattr(ved_inference, "get_vehicle_profile", lambda vid, path=None: PROFILE)
    monkeypatch.setattr(web, "NAMED_PLACES", tmp_path / "missing.parquet")
    monkeypatch.setattr(web, "stats_payload", lambda: {"model": {"test_r2": 0.7}})
    monkeypatch.setattr(web, "DEMO", {**web.DEMO, "origin_lat": LAT0, "origin_lon": LON0, "dest_lat": LAT0, "dest_lon": LON0 + 4 * STEP})
    written = web.export(tmp_path / "data", predictor=STUB_RATE)
    assert set(written) == {"graph.json", "places.json", "roads.json", "stats.json"}
    data = {n: json.loads((tmp_path / "data" / n).read_text(encoding="utf-8")) for n in written}
    assert [p["key"] for p in data["graph.json"]["presets"]] == [p["key"] for p in web.PRESETS]
    assert set(data["graph.json"]["fuel_ul"]) == {"small", "hybrid", "suv"}
    assert {p[0] for p in data["places.json"]["places"]} >= {"Slow Street", "Middle Road", "Fast Highway"}


def test_export_without_roads_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_ways", lambda bbox, use_cache=True: (corridor_ways().iloc[0:0], "extract"))
    with pytest.raises(cli.CliError, match="extract-roads"):
        web.export(tmp_path / "data", predictor=STUB_RATE)


def test_web_command_registered():
    assert "web" in main_module.COMMANDS


# ----------------------------------------------------------------------------- media credits
def test_media_licence_filter_and_credit_parsing():
    from scripts import fetch_web_media as fm
    for ok in ("CC0", "CC BY 2.0", "CC BY-SA 4.0", "Public domain"):
        assert fm.ALLOWED_LICENCES.match(ok), ok
    for bad in ("GFDL 1.2", "CC BY-NC 2.0", "CC BY-ND 4.0", "All rights reserved", ""):
        assert not fm.ALLOWED_LICENCES.match(bad), bad
    meta = fm._meta({"descriptionurl": "https://commons.wikimedia.org/wiki/File:X.jpg", "extmetadata": {
        "Artist": {"value": '<a href="//x">Saad <b>Faruque</b></a>'}, "LicenseShortName": {"value": "CC BY 2.0"},
        "LicenseUrl": {"value": "https://creativecommons.org/licenses/by/2.0"}}})
    assert meta == {"author": "Saad Faruque", "licence": "CC BY 2.0", "licence_url": "https://creativecommons.org/licenses/by/2.0",
                    "source": "https://commons.wikimedia.org/wiki/File:X.jpg"}


def test_every_media_file_used_has_a_credit():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r'"media/([^"]+)"', html))
    credits_path = FRONTEND / "media" / "credits.json"
    if not credits_path.is_file():
        pytest.skip("media not downloaded (run scripts/fetch_web_media.py)")
    credits = json.loads(credits_path.read_text(encoding="utf-8"))
    credited = {c["file"] for c in credits}
    assert used and used <= credited, used - credited
    for c in credits:
        assert c["author"] and c["licence"] and c["source"].startswith("https://commons.wikimedia.org/")
        assert (FRONTEND / "media" / c["file"]).is_file()


# ----------------------------------------------------------------------------- static front-end checks
def test_frontend_files_referenced_by_index_exist():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    local = [m for m in re.findall(r'(?:href|src|poster)="([^"#:]+)"', html) if not m.startswith(("http", "data", "//"))]
    assert {"css/style.css", "css/leaflet.css", "js/app.js"} <= set(local)
    for ref in local:
        if ref.startswith("media/") and not (FRONTEND / "media").is_dir():
            continue
        assert (FRONTEND / ref).is_file(), ref


def test_frontend_cdn_versions_are_pinned_and_allowed():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r'<script[^>]+src="(https://[^"]+)"', html)
    assert scripts, "expected the Leaflet script"
    for url in scripts:
        assert url.startswith("https://cdnjs.cloudflare.com/ajax/libs/"), url
        assert re.search(r"/\d+\.\d+\.\d+/", url), url
    assert "three.module" not in html and "three@" not in html     # the full-3D scene was removed on request


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("name", ["app.js", "routing.js", "scroll3d.js"])
def test_frontend_js_parses(name):
    r = subprocess.run(["node", "--check", str(FRONTEND / "js" / name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_frontend_ids_used_by_app_exist_in_html():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    js = (FRONTEND / "js" / "app.js").read_text(encoding="utf-8")
    ids = set(re.findall(r"\$\('#([a-zA-Z][\w-]*)'\)", js))
    ids |= {f"{w}-{s}" for w in ("from", "to") for s in ("input", "list")}
    missing = [i for i in ids if f'id="{i}"' not in html]
    assert not missing, missing
