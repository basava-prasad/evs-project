"""EcoRoute AI - web app: map, place search, three routes and turn-by-turn navigation.

    python main.py build-city      # once: routing graph + place search
    python main.py train           # once, and after collecting more live traffic
    python app.py                  # http://127.0.0.1:5000

The server listens on this computer only. It reads data/ and models/ and writes nothing.
"""
from __future__ import annotations

import argparse
import threading
import webbrowser

import numpy as np
from flask import Flask, jsonify, render_template, request

from src.data import web_catalog
from src.routing import sustainability, travel_modes
from src.routing.city_router import VEHICLES, CityRouter, RouteError

MAX_TRAFFIC_SEGMENTS = 90_000
HEAT_CELLS = 48                  # heatmap: cells across the visible map


def _point(text: str | None, what: str) -> tuple[float, float]:
    """'lat,lon' from the query string -> (lon, lat)."""
    try:
        lat, lon = (float(x) for x in str(text).split(","))
    except (TypeError, ValueError):
        raise RouteError(f"choose a {what}") from None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise RouteError(f"the {what} is not a valid position")
    return lon, lat


def create_app(router: CityRouter | None = None) -> Flask:
    app = Flask(__name__)
    lock = threading.Lock()                     # one heavy computation at a time
    state: dict = {"router": router}

    def get_router() -> CityRouter:
        with lock:
            if state["router"] is None:
                state["router"] = CityRouter()
            return state["router"]

    @app.errorhandler(RouteError)
    def route_error(e):
        return jsonify(error=str(e)), 422

    @app.after_request
    def no_cache(resp):
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/")
    def index():
        return render_template("index.html", vehicles=VEHICLES)

    @app.get("/api/status")
    def status():
        r = get_router()
        live = r.live_readings()
        m = r.speed_model
        return jsonify(live_locations=len(live),
                       live_newest=None if live.empty else live["fetched_at_utc"].max().isoformat(),
                       traffic_model=None if m is None else {"name": m["name"], "rows": m.get("trained_rows"),
                                                             "data_until": m.get("last_reading_ist")},
                       exposure=r.exposure is not None, roads=int(len(r.ways)))

    @app.get("/api/search")
    def search():
        return jsonify(results=get_router().search(request.args.get("q", "")[:100]))

    @app.get("/api/reverse")
    def reverse():
        lon, lat = _point(request.args.get("at"), "place")
        return jsonify(name=get_router().describe(lon, lat), lat=lat, lon=lon)

    @app.get("/api/route")
    def route():
        origin = _point(request.args.get("from"), "starting point")
        dest = _point(request.args.get("to"), "destination")
        r = get_router()
        with lock:
            return jsonify(r.plan(origin, dest, request.args.get("vehicle", "small"), request.args.get("departure") or None))

    @app.get("/api/sustainability")
    def sustainability_method():
        return jsonify({**sustainability.METHOD, "modes": travel_modes.METHOD})

    @app.get("/api/departure-profile")
    def departure_profile():
        """Time and CO2 of the trip's routes for every departure hour of the day."""
        origin = _point(request.args.get("from"), "starting point")
        dest = _point(request.args.get("to"), "destination")
        r = get_router()
        with lock:
            return jsonify(r.departure_profile(origin, dest, request.args.get("vehicle", "small"),
                                               request.args.get("departure") or None))

    @app.get("/report")
    def report():
        """Printable one-page trip report (filled in by static/js/report.js from the same API)."""
        return render_template("report.html")

    @app.get("/api/datasets")
    def datasets():
        return jsonify(datasets=web_catalog.list_datasets())

    @app.get("/api/datasets/<dataset_id>")
    def dataset_rows(dataset_id):
        try:
            offset = int(request.args.get("offset", 0))
            limit = int(request.args.get("limit", 50))
        except ValueError:
            raise RouteError("offset and limit must be whole numbers") from None
        try:
            return jsonify(web_catalog.preview(dataset_id, offset, limit))
        except KeyError:
            return jsonify(error=f"unknown dataset {dataset_id!r}"), 404

    @app.get("/api/traffic")
    def traffic():
        """Predicted congestion inside the visible map area.

        mode=lines (default): road segments grouped in 5 % steps of speed / free-flow speed ("ratio").
        mode=heat: a grid of points weighted by how much congestion (1 - ratio) x road length lies in each cell.
        """
        r = get_router()
        try:
            w, s, e, n = (float(x) for x in request.args.get("bbox", "").split(","))
        except ValueError:
            raise RouteError("bbox must be west,south,east,north") from None
        mode = request.args.get("mode", "lines")
        if mode not in ("lines", "heat"):
            raise RouteError("mode must be lines or heat")
        import pandas as pd

        try:
            when = pd.Timestamp(request.args.get("departure") or pd.Timestamp.now(tz="Asia/Kolkata"))
        except (ValueError, TypeError):
            raise RouteError("cannot read the departure time") from None
        rows = np.flatnonzero(r.original_edge)
        u, v = r.base[r.u[rows]], r.base[r.v[rows]]
        # zoomed out, only the biggest roads are drawn (the heatmap keeps more roads: it is aggregated)
        span = e - w
        lowest = (2 if span > 0.45 else 1) if mode == "heat" else (3 if span > 0.45 else 2 if span > 0.12 else 1)
        inside = ((r.road_class[r.way[rows]] >= lowest) & (r.lon[u] >= w) & (r.lon[u] <= e)
                  & (r.lat[u] >= s) & (r.lat[u] <= n))
        rows, u, v = rows[inside], u[inside], v[inside]
        if mode == "lines" and len(rows) > MAX_TRAFFIC_SEGMENTS:
            return jsonify(features=[], message="Zoom in to see traffic, or switch to the heatmap")
        if len(rows) == 0:
            return jsonify(features=[], summary=None)
        used, back = np.unique(r.way[rows], return_inverse=True)
        with lock:
            ratio = np.clip(r.congestion(used, when)[back], 0.0, 1.0)
        length = r.length[rows].astype("float64")
        summary = {"speed_ratio": round(float((ratio * length).sum() / length.sum()), 3),
                   "km": round(float(length.sum() / 1000), 1),
                   "km_heavy": round(float(length[ratio < 0.65].sum() / 1000), 1),
                   "departure": when.isoformat(timespec="minutes")}
        features = []
        if mode == "heat":
            mx, my = (r.lon[u] + r.lon[v]) / 2, (r.lat[u] + r.lat[v]) / 2
            size = max(span, n - s) / HEAT_CELLS
            ix, iy = np.floor((mx - w) / size).astype(int), np.floor((my - s) / size).astype(int)
            cell = ix * 100_000 + iy
            keys, inv = np.unique(cell, return_inverse=True)
            km = np.bincount(inv, weights=length) / 1000
            # congested km: a road counts fully at 30 % of free-flow speed or below, not at all above 90 %
            jam = np.bincount(inv, weights=np.clip((0.9 - ratio) / 0.6, 0, 1) * length) / 1000
            ratio_km = np.bincount(inv, weights=ratio * length) / 1000
            cx, cy = np.bincount(inv, weights=mx * length), np.bincount(inv, weights=my * length)
            wsum = np.bincount(inv, weights=length)
            for k in range(len(keys)):
                features.append({"type": "Feature",
                                 "properties": {"jam_km": round(float(jam[k]), 3),
                                                "ratio": round(float(ratio_km[k] / km[k]), 3) if km[k] else 1.0},
                                 "geometry": {"type": "Point", "coordinates": [round(float(cx[k] / wsum[k]), 6),
                                                                               round(float(cy[k] / wsum[k]), 6)]}})
            top = float(np.percentile(jam, 98)) if len(jam) else 0.0
            return jsonify(features=features, summary=summary, max_jam_km=round(max(top, 0.05), 3))
        bucket = np.round(ratio * 20) / 20
        for b in np.unique(bucket):
            m = bucket == b
            lines = np.round(np.stack([np.column_stack([r.lon[u[m]], r.lat[u[m]]]),
                                       np.column_stack([r.lon[v[m]], r.lat[v[m]]])], axis=1), 6).tolist()
            level = 0 if b >= 0.85 else 1 if b >= 0.65 else 2
            features.append({"type": "Feature", "properties": {"ratio": float(b), "level": level},
                             "geometry": {"type": "MultiLineString", "coordinates": lines}})
        return jsonify(features=features, summary=summary)

    return app


app = create_app()


def main() -> None:
    ap = argparse.ArgumentParser(description="EcoRoute AI web app")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--open", action="store_true", help="open the app in the default browser")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/"
    print("Loading the Bengaluru road network ...", flush=True)
    client = app.test_client()
    status = client.get("/api/status")
    if status.status_code != 200:
        raise SystemExit(f"error: {status.get_json().get('error')}")
    print(f"EcoRoute AI on {url}  (Ctrl+C to stop)", flush=True)
    if a.open:
        webbrowser.open(url)
    app.run(host="127.0.0.1", port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
