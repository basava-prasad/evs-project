"""EcoRoute AI web front end: export the data it uses, and serve it locally.

    python main.py web export                  # write frontend/data/*.json (routing graph, place names, roads, stats)
    python main.py web serve [--port 8000]     # http://127.0.0.1:8000 - the site (+ /api/route, the full optimiser)
    python main.py web serve --open            # ... and open it in the default browser

The site plans routes IN THE BROWSER: graph.json holds every directed road edge of the covered area with its travel
time and its fuel, both computed by the real pipeline (segment features -> VED fuel model -> edge scoring) for three
preset vehicles. The browser runs the same Dijkstra searches (fastest / eco / balanced) on those costs, so it also
works on a static host. places.json is an offline place-name index (OSM named places, stops and roads) for search.
The server binds to 127.0.0.1 only, serves only the frontend/ folder, and never writes to data/raw or models/.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import shapely

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from scripts import optimize_route as cli  # noqa: E402
from src.routing.segment_features import DRIVABLE_HIGHWAYS  # noqa: E402

FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATA_OUT = FRONTEND_DIR / "data"
M_PER_DEG = 111_320.0
# Display tiers (0 = biggest road). The front end styles roads by tier.
ROAD_TIERS = {
    "motorway": 0, "motorway_link": 0, "trunk": 0, "trunk_link": 0,
    "primary": 1, "primary_link": 1, "secondary": 2, "secondary_link": 2, "tertiary": 3, "tertiary_link": 3,
    "unclassified": 4, "residential": 4, "living_street": 4, "road": 4, "service": 5,
}
TIER_NAMES = ["motorway / trunk", "primary", "secondary", "tertiary", "residential", "service"]
DEMO = {"origin_lat": 12.955, "origin_lon": 77.595, "dest_lat": 12.975, "dest_lon": 77.625, "vehicle_id": 2,
        "departure": "2026-11-14 09:00"}
_PLAN_LOCK = threading.Lock()       # one heavy optimisation at a time
# Vehicles offered on the site: real VED vehicles with complete specs (one per common type).
PRESETS = [
    {"key": "small", "label": "Small petrol car", "vehicle_id": 8},
    {"key": "hybrid", "label": "Hybrid car", "vehicle_id": 5},
    {"key": "suv", "label": "Large SUV", "vehicle_id": 7},
]
NAMED_PLACES = PROJECT_ROOT / "data" / "interim" / "osm_named_nodes_relations_cache.parquet"
AREA_PLACES = {"suburb", "neighbourhood", "quarter", "locality", "village", "hamlet"}
KIND_ORDER = {"area": 0, "metro": 1, "road": 2, "place": 3, "bus stop": 4}


# ----------------------------------------------------------------------------- payload builders
def roads_payload(ways: pd.DataFrame, bbox, simplify_m: float = 3.0) -> dict:
    """Compact road geometry in local metres around the bbox centre: {center, ways: [[tier, x0, y0, x1, y1, ...]]}."""
    lon0, lat0 = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    kx, ky = M_PER_DEG * np.cos(np.radians(lat0)), M_PER_DEG
    tol = simplify_m / M_PER_DEG
    out, skipped = [], 0
    for hw, geom, status in zip(ways["highway"], ways["geometry"], ways.get("geometry_status", [None] * len(ways))):
        tier = ROAD_TIERS.get(hw)
        if tier is None or hw not in DRIVABLE_HIGHWAYS or geom is None or (status is not None and status != "complete"):
            skipped += 1
            continue
        try:
            g = shapely.from_wkb(geom) if isinstance(geom, (bytes, bytearray)) else geom
            xy = shapely.get_coordinates(shapely.simplify(g, tol, preserve_topology=False))
        except Exception:
            skipped += 1
            continue
        if len(xy) < 2 or not np.isfinite(xy).all():
            skipped += 1
            continue
        loc = np.column_stack([(xy[:, 0] - lon0) * kx, (xy[:, 1] - lat0) * ky]).round().astype(int)
        out.append([tier, *loc.ravel().tolist()])
    out.sort(key=lambda w: -w[0])                     # draw small roads first, big roads on top
    return {"center": [lon0, lat0], "m_per_deg": M_PER_DEG, "bbox": list(bbox), "tiers": TIER_NAMES,
            "ways": out, "skipped": skipped}


def graph_payload(graph, presets: list[dict], departure, predictor=None) -> dict:
    """Directed road graph + per-edge costs from the real scoring pipeline, compact enough for the browser.

    Arrays are aligned by edge: u/v (node index), len_dm (decimetres), time_cs (centiseconds) and, per preset,
    fuel_ul (microlitres). Integer units keep the JSON small; rounding is < 0.005 s and < 0.5 uL per edge.
    """
    from src.routing import edge_scoring as es
    idx = {int(n): i for i, n in enumerate(graph.node_ids)}
    e = graph.edges
    out = {"lon": np.round(graph.lon, 6).tolist(), "lat": np.round(graph.lat, 6).tolist(),
           "u": [idx[int(x)] for x in e["u"]], "v": [idx[int(x)] for x in e["v"]],
           "len_dm": np.round(e["length_m"].to_numpy() * 10).astype(int).tolist(), "fuel_ul": {}, "presets": []}
    for p in presets:
        seg = es.score_edges(graph, p["profile"], departure, None, "balanced", predictor).segments.sort_values("edge_index")
        if "time_cs" not in out:
            out["time_cs"] = np.round(seg["travel_time_s"].to_numpy() * 100).astype(int).tolist()
        out["fuel_ul"][p["key"]] = np.round(seg["fuel_l"].to_numpy() * 1e6).astype(int).tolist()
        out["presets"].append({k: p[k] for k in ("key", "label", "vehicle_id", "description") if k in p})
    out["meta"] = {"departure": pd.Timestamp(departure).isoformat(), "co2_g_per_l": 2348.0, "edges": int(len(e)),
                   "nodes": int(graph.n_nodes), "speeds": "static (OSM maxspeed / road-type default; no live traffic)",
                   "model": "VED fuel_maf model (hist_gb, unseen-vehicle split)"}
    return out


def places_payload(named, ways: pd.DataFrame, bbox) -> dict:
    """Offline place-name index inside ``bbox``: [[name, kind, lon, lat], ...], best kinds first."""
    x0, y0, x1, y1 = bbox
    rows = []
    if named is not None and len(named):
        n = named[named["lon"].between(x0, x1) & named["lat"].between(y0, y1) & named["name"].fillna("").str.strip().ne("")]
        for name, place, hw, lon, lat in zip(n["name"], n["place"].fillna(""), n["highway"].fillna(""), n["lon"], n["lat"]):
            if place in ("county", "city", "state", "district"):
                continue
            kind = ("area" if place in AREA_PLACES else "metro" if hw in ("subway_entrance", "station") else
                    "bus stop" if hw in ("bus_stop", "stop") else "place")
            rows.append((str(name).strip(), kind, float(lon), float(lat)))
    if "name" in ways.columns:
        named_ways = ways[ways["name"].fillna("").str.strip().ne("") & ways["highway"].isin(DRIVABLE_HIGHWAYS)]
        best = {}
        for name, geom in zip(named_ways["name"], named_ways["geometry"]):
            try:
                g = shapely.from_wkb(geom)
            except Exception:
                continue
            if g is None or g.is_empty:
                continue
            mid = g.interpolate(0.5, normalized=True)
            key = str(name).strip()
            if key not in best or g.length > best[key][0]:
                best[key] = (g.length, mid.x, mid.y)
        rows += [(k, "road", v[1], v[2]) for k, v in best.items() if x0 <= v[1] <= x1 and y0 <= v[2] <= y1]
    seen, out = set(), []
    for name, kind, lon, lat in sorted(rows, key=lambda r: (KIND_ORDER[r[1]], r[0].lower())):
        k = (name.lower(), kind)
        if k in seen:
            continue
        seen.add(k)
        out.append([name, kind, round(lon, 6), round(lat, 6)])
    return {"places": out, "bbox": list(bbox)}


def stats_payload() -> dict:
    """Project figures read from the pipeline's own outputs (nothing typed by hand). Missing files -> omitted."""
    from src.utils.paths import DOCS_DIR, INTERIM_DIR, PROCESSED_DIR
    s: dict = {}
    try:
        m = json.loads((INTERIM_DIR / "road_network" / "osm_highways" / "_manifest.json").read_text(encoding="utf-8"))
        s["osm"] = {"highway_ways": m["counts"]["ways_written"],
                    "snapshot": m["source"]["header_options"].get("osmosis_replication_timestamp")}
    except (OSError, KeyError, ValueError):
        pass
    try:
        v = json.loads((PROCESSED_DIR / "fuel_consumption" / "ved" / "ved_processing_summary.json").read_text(encoding="utf-8"))
        s["ved"] = {"weekly_files": v["weekly_files_processed"], "raw_samples": v["raw_samples"],
                    "windows": v["windows"], "vehicles": v["vehicles_with_windows"], "window_seconds": v["window_seconds"]}
    except (OSError, KeyError, ValueError):
        pass
    try:
        d = json.loads((DOCS_DIR / "ml" / "ved_metrics_latest.json").read_text(encoding="utf-8"))
        sch = d["tasks"]["fuel_maf"]["schemes"]["vehicle"]
        best = sch["best_model_by_val_rmse"]
        mm = sch["models"][best]
        s["model"] = {"name": best, "task": "fuel rate from MAF (L/h)", "split": "unseen vehicles",
                      "test_r2": mm["test"]["r2"], "test_mae_lph": mm["test"]["mae"],
                      "trip_r2_per_100km": mm["test_trip_per_100km"]["r2"], "train_vehicles": d["tasks"]["fuel_maf"]["vehicles"]}
    except (OSError, KeyError, ValueError):
        pass
    return s


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return str(o)


def dumps(obj) -> str:
    """JSON with NaN/inf turned into null (browsers reject NaN in JSON)."""
    def clean(x):
        if isinstance(x, float) and not np.isfinite(x):
            return None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x
    return json.dumps(clean(obj), default=_json_default, separators=(",", ":"))


# ----------------------------------------------------------------------------- route planning (shared by export + API)
def route_args(q: dict) -> argparse.Namespace:
    """Validate query values and build the optimize-route argument namespace (raises ValueError)."""
    try:
        argv = ["--origin-lat", str(float(q["origin_lat"])), "--origin-lon", str(float(q["origin_lon"])),
                "--dest-lat", str(float(q["dest_lat"])), "--dest-lon", str(float(q["dest_lon"])),
                "--vehicle-id", str(int(q["vehicle_id"])), "--alternatives", str(int(q.get("alternatives", 3)))]
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"missing or non-numeric parameter: {e}") from None
    if q.get("departure"):
        argv += ["--departure", str(q["departure"])]
    if str(q.get("no_live", "")).lower() in ("1", "true", "yes"):
        argv.append("--no-live")
    if q.get("max_live_age_min"):
        argv += ["--max-live-age-min", str(float(q["max_live_age_min"]))]
    parser = cli.build_parser()
    parser.error = lambda msg: (_ for _ in ()).throw(ValueError(msg))       # no SystemExit inside the server
    return parser.parse_args(argv)


def plan_with_roads(q: dict) -> dict:
    args = route_args(q)
    with _PLAN_LOCK:
        report = cli.plan(args)
        bbox = cli.bbox_around((args.origin_lon, args.origin_lat), (args.dest_lon, args.dest_lat), args.margin_km)
        ways, _ = cli.load_ways(bbox, use_cache=not args.no_cache)
    return {"report": report, "roads": roads_payload(ways, bbox)}


# ----------------------------------------------------------------------------- export
def export(out_dir: Path = DATA_OUT, predictor=None) -> dict[str, int]:
    """Write the site's data files for the demo area (central Bengaluru around the demo trip)."""
    from src.models import ved_inference
    from src.routing import road_graph as rg
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}

    def write(name, obj):
        txt = dumps(obj)
        (out_dir / name).write_text(txt, encoding="utf-8")
        written[name] = len(txt)

    bbox = cli.bbox_around((DEMO["origin_lon"], DEMO["origin_lat"]), (DEMO["dest_lon"], DEMO["dest_lat"]), 3.0)
    ways, _ = cli.load_ways(bbox)
    if len(ways) == 0:
        raise cli.CliError("no road data for the demo area; run 'python main.py extract-roads' first")
    graph = rg.build_road_graph(ways)
    presets = []
    for p in PRESETS:
        prof = ved_inference.get_vehicle_profile(p["vehicle_id"])
        disp = prof.get("displacement_l")
        desc = f"VED #{p['vehicle_id']} · {prof['powertrain']}" + (f" · {disp:.1f} L" if disp else "")
        presets.append({**p, "profile": prof, "description": desc})
    named = pd.read_parquet(NAMED_PLACES) if NAMED_PLACES.is_file() else None
    write("graph.json", graph_payload(graph, presets, cli.parse_departure(DEMO["departure"]), predictor))
    write("places.json", places_payload(named, ways, bbox))
    write("roads.json", roads_payload(ways, bbox))
    write("stats.json", stats_payload())
    return written


# ----------------------------------------------------------------------------- server
class Handler(SimpleHTTPRequestHandler):
    """Static files from frontend/ plus a tiny JSON API."""

    def __init__(self, *a, directory: str | None = None, **kw):
        super().__init__(*a, directory=directory or str(FRONTEND_DIR), **kw)

    def log_message(self, fmt, *args):            # keep the console readable
        if "/api/" in (self.path or ""):
            sys.stderr.write("api %s\n" % (fmt % args))

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, status: int, obj) -> None:
        body = dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return super().do_GET()
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/api/health":
            from src.models import ved_inference
            return self._json(200, {"ok": True, "model_available": ved_inference.DEFAULT_MODEL_PATH.is_file()})
        if url.path == "/api/route":
            try:
                return self._json(200, plan_with_roads(q))
            except ValueError as e:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            except cli.CliError as e:
                status = HTTPStatus.NOT_FOUND if e.code == 1 else HTTPStatus.UNPROCESSABLE_ENTITY
                return self._json(status, {"error": str(e)})
            except Exception as e:                  # never leak a traceback to the page
                return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"internal error: {type(e).__name__}"})
        return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown API endpoint"})


def make_server(host: str = "127.0.0.1", port: int = 8000, directory: Path = FRONTEND_DIR) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), partial(Handler, directory=str(directory)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="main.py web", description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=["export", "serve"])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open the site in the default browser")
    a = ap.parse_args(argv)
    if a.action == "export":
        try:
            written = export()
        except cli.CliError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        for name, n in written.items():
            print(f"  {name:<16} {n / 1024:8.1f} KiB")
        print(f"web data -> {DATA_OUT}")
        return 0
    if not (DATA_OUT / "roads.json").is_file():
        print("note: frontend/data/ is empty - run 'python main.py web export' first for the demo map.")
    srv = make_server(port=a.port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"EcoRoute AI web app on {url}  (Ctrl+C to stop)")
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
