"""Recommend Fastest, Eco-Friendly and Balanced routes for one trip.

    python main.py optimize-route --origin-lat 12.955 --origin-lon 77.595 \\
                                  --dest-lat 12.975 --dest-lon 77.625 --vehicle-id 2 --departure "2026-11-14 09:00"

Needs the extracted OSM roads (``python main.py extract-roads``) and the trained VED fuel model
(``python main.py ved train``). Live TomTom readings are used only when fresh enough (see --max-live-age-min);
otherwise the route is costed with static speeds and the live-traffic coverage column says so. Nothing in data/raw
or models/ is modified; the only file written is an optional road-extract cache in data/interim/road_network/.
Fuel and CO2 are MODEL ESTIMATES (VED model trained on Ann Arbor, USA data); CO2 is gasoline tailpipe only.

Exit codes: 0 routes found, 1 no drivable route between the points, 2 input / data / configuration problem.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.data.live_traffic.history import HISTORY_FILE  # noqa: E402
from src.models import ved_inference  # noqa: E402
from src.optimization import route_optimizer as ro  # noqa: E402
from src.routing import road_graph as rg  # noqa: E402
from src.utils.paths import INTERIM_DIR  # noqa: E402

LOCAL_TZ = "Asia/Kolkata"
CACHE_DIR = INTERIM_DIR / "road_network" / "route_cache"
PREF_TITLES = {"fastest": "Fastest", "eco": "Eco-Friendly", "balanced": "Balanced"}
UNSUPPORTED_POWERTRAINS = {"EV": "the fuel model covers gasoline vehicles (ICE/HEV/PHEV); battery-electric vehicles are not supported"}


class CliError(Exception):
    """A user-facing problem (printed without a traceback); ``code`` is the process exit code."""

    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


# ----------------------------------------------------------------------------- argument handling
def _lat(text: str) -> float:
    v = float(text)
    if not -90 <= v <= 90 or not np.isfinite(v):
        raise argparse.ArgumentTypeError(f"latitude must be within [-90, 90], got {text}")
    return v


def _lon(text: str) -> float:
    v = float(text)
    if not -180 <= v <= 180 or not np.isfinite(v):
        raise argparse.ArgumentTypeError(f"longitude must be within [-180, 180], got {text}")
    return v


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py optimize-route", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--origin-lat", type=_lat, required=True, help="origin latitude (degrees)")
    p.add_argument("--origin-lon", type=_lon, required=True, help="origin longitude (degrees)")
    p.add_argument("--dest-lat", type=_lat, required=True, help="destination latitude (degrees)")
    p.add_argument("--dest-lon", type=_lon, required=True, help="destination longitude (degrees)")
    p.add_argument("--vehicle-id", type=int, required=True, help="VED vehicle id (see data/processed/fuel_consumption/ved)")
    p.add_argument("--departure", default=None,
                   help="departure time, 'YYYY-MM-DD HH:MM' (Asia/Kolkata unless an offset is given); default: now")
    p.add_argument("--alternatives", type=int, default=3, help="extra alternative routes to search for (default 3)")
    p.add_argument("--margin-km", type=float, default=3.0, help="road-network margin around the two points (default 3 km)")
    p.add_argument("--max-snap-m", type=float, default=250.0, help="max distance from a point to the nearest road node")
    p.add_argument("--live-history", type=Path, default=None, help=f"TomTom history parquet (default {HISTORY_FILE.name})")
    p.add_argument("--no-live", action="store_true", help="ignore live traffic entirely")
    p.add_argument("--max-live-age-min", type=float, default=15.0, help="reject live readings older than this (default 15)")
    p.add_argument("--no-cache", action="store_true", help="do not read/write the road-extract cache")
    p.add_argument("--json", action="store_true", help="print machine-readable JSON instead of tables")
    return p


def parse_departure(text: str | None) -> pd.Timestamp:
    if text is None:
        return pd.Timestamp.now(tz=LOCAL_TZ)
    try:
        t = pd.Timestamp(text)
    except (ValueError, TypeError) as e:
        raise CliError(f"cannot parse --departure {text!r}; use e.g. '2026-11-14 09:00'") from e
    if pd.isna(t):
        raise CliError(f"cannot parse --departure {text!r}")
    return t.tz_localize(LOCAL_TZ) if t.tzinfo is None else t


def bbox_around(origin: tuple[float, float], dest: tuple[float, float], margin_km: float) -> tuple[float, float, float, float]:
    """(min_lon, min_lat, max_lon, max_lat) around two (lon, lat) points plus a margin."""
    lat_mid = (origin[1] + dest[1]) / 2
    dlat = margin_km / 111.32
    dlon = margin_km / (111.32 * max(np.cos(np.radians(lat_mid)), 0.05))
    return (min(origin[0], dest[0]) - dlon, min(origin[1], dest[1]) - dlat,
            max(origin[0], dest[0]) + dlon, max(origin[1], dest[1]) + dlat)


# ----------------------------------------------------------------------------- data loading
def _cache_path(bbox) -> Path | None:
    manifest = rg.DEFAULT_WAYS_DIR / "_manifest.json"
    try:
        extraction = json.loads(manifest.read_text(encoding="utf-8")).get("extraction_id", "unknown")
    except (OSError, ValueError):
        return None
    key = hashlib.sha1(f"{extraction}|{','.join(f'{x:.4f}' for x in bbox)}".encode()).hexdigest()[:16]
    return CACHE_DIR / f"ways_{key}.parquet"


def load_ways(bbox, use_cache: bool = True) -> tuple[pd.DataFrame, str]:
    """Drivable OSM ways intersecting ``bbox``; returns (frame, 'cache' | 'extract')."""
    cache = _cache_path(bbox) if use_cache else None
    if cache is not None and cache.is_file():
        try:
            return pd.read_parquet(cache), "cache"
        except Exception:                      # corrupt cache: rebuild from the extract
            pass
    try:
        ways = rg.load_osm_ways(bbox=bbox)
    except FileNotFoundError as e:
        raise CliError(f"{e}. Run 'python main.py extract-roads' first.") from e
    if cache is not None and len(ways):
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            ways.to_parquet(tmp)
            tmp.replace(cache)
        except Exception:
            pass                               # the cache is only an optimisation
    return ways, "extract"


def load_live(path: Path | None) -> pd.DataFrame | None:
    p = path or HISTORY_FILE
    if not p.is_file():
        return None
    try:
        return pd.read_parquet(p)
    except Exception as e:
        raise CliError(f"cannot read live-traffic history {p}: {e}") from e


def load_vehicle(vehicle_id: int) -> dict:
    try:
        profile = ved_inference.get_vehicle_profile(vehicle_id)
    except KeyError:
        raise CliError(f"unknown VED vehicle id {vehicle_id}") from None
    except FileNotFoundError as e:
        raise CliError(str(e)) from e
    pt = profile["powertrain"]
    if pt in UNSUPPORTED_POWERTRAINS:
        raise CliError(f"vehicle {vehicle_id} is a {pt}: {UNSUPPORTED_POWERTRAINS[pt]}")
    return profile


# ----------------------------------------------------------------------------- planning
def plan(args: argparse.Namespace) -> dict:
    """Run the optimiser for parsed args and return a JSON-serialisable report dict."""
    t0 = time.time()
    departure = parse_departure(args.departure)
    profile = load_vehicle(args.vehicle_id)
    origin, dest = (args.origin_lon, args.origin_lat), (args.dest_lon, args.dest_lat)
    bbox = bbox_around(origin, dest, args.margin_km)
    ways, source = load_ways(bbox, use_cache=not args.no_cache)
    if len(ways) == 0:
        raise CliError("no road data in the area around these points (outside the extracted OSM region?)")
    graph = rg.build_road_graph(ways)

    live_info = {"used": False, "edges_with_live": 0, "note": "live traffic disabled (--no-live)"}
    if not args.no_live:
        live = load_live(args.live_history)
        if live is None:
            live_info["note"] = f"no live-traffic history found ({HISTORY_FILE.name}); static speeds used"
        else:
            now = pd.Timestamp.now(tz="UTC")
            n = graph.attach_live(live, now=now, max_age_s=args.max_live_age_min * 60)
            newest = pd.to_datetime(live["fetched_at_utc"], utc=True, errors="coerce").max() if "fetched_at_utc" in live else None
            live_info = {"used": n > 0, "edges_with_live": n, "history_rows": int(len(live)),
                         "newest_reading_utc": None if newest is None or pd.isna(newest) else newest.isoformat(),
                         "note": (f"{n} road edges have a live reading <= {args.max_live_age_min:g} min old" if n else
                                  f"no live reading is fresher than {args.max_live_age_min:g} min; static speeds used")}

    try:
        res = ro.optimize_routes(graph, profile, departure, origin, dest, n_alternatives=args.alternatives,
                                 max_snap_m=args.max_snap_m)
    except ro.NoRouteError as e:
        raise CliError(f"no route: {e}", code=1) from e
    except rg.RoadGraphError as e:
        raise CliError(str(e)) from e
    except ro.OptimizerError as e:
        raise CliError(str(e)) from e

    def route_dict(r: ro.Route) -> dict:
        t = r.totals
        xy = [list(graph.node_xy(n)) for n in r.nodes]
        return {"name": r.name, "labels": r.labels, "n_edges": len(r.edge_index),
                "distance_km": t["distance_km"], "travel_time_min": t["travel_time_min"], "avg_speed_kmh": t["avg_speed_kmh"],
                "fuel_l": t["fuel_l"], "fuel_l_per_100km": t["fuel_l_per_100km"], "co2_kg": t["co2_kg"],
                "co2_g_per_km": t["co2_g_per_km"], "live_coverage_pct": _pct(t["live_distance_share"]),
                "speed_floored_edges": t["n_speed_floored"], "path_lonlat": xy}

    recs = {p: route_dict(r) for p, r in res.recommendations.items()}
    return {
        "inputs": {"origin": {"lat": args.origin_lat, "lon": args.origin_lon}, "destination": {"lat": args.dest_lat, "lon": args.dest_lon},
                   "vehicle_id": args.vehicle_id, "powertrain": profile["powertrain"], "vehicle_class": profile["vehicle_class"],
                   "departure": departure.isoformat()},
        "graph": {"ways": int(len(ways)), "nodes": graph.n_nodes, "edges": graph.n_edges, "road_data": source,
                  "snapped_nodes": [res.origin, res.destination]},
        "live_traffic": live_info,
        "recommendations": recs,
        "alternatives": [route_dict(r) for r in res.candidates if "alternative" in r.labels],
        "comparison": compare(recs),
        "elapsed_s": round(time.time() - t0, 1),
    }


def _pct(share) -> float | None:
    return None if share is None or not np.isfinite(share) else float(share) * 100.0


def compare(recs: dict) -> dict:
    """Each preference's route relative to the Fastest route (absolute and %), plus whether routes coincide."""
    base = recs["fastest"]
    out = {}
    for p, r in recs.items():
        row = {"same_route_as_fastest": r["path_lonlat"] == base["path_lonlat"]}
        for k, label in (("travel_time_min", "time"), ("fuel_l", "fuel"), ("co2_kg", "co2"), ("distance_km", "distance")):
            d = r[k] - base[k]
            row[f"{label}_delta"] = d
            row[f"{label}_delta_pct"] = d / base[k] * 100.0 if base[k] else None
        out[p] = row
    return out


# ----------------------------------------------------------------------------- display
def _fmt(v, spec: str, na: str = "n/a") -> str:
    return na if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, spec)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = lambda cells: "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths)))  # noqa: E731
    return "\n".join([line(headers), "  ".join("-" * w for w in widths), *(line(r) for r in rows)])


def format_report(rep: dict) -> str:
    i, g, lv = rep["inputs"], rep["graph"], rep["live_traffic"]
    L = ["EcoRoute AI - route recommendations", "",
         f"Origin      : {i['origin']['lat']:.5f}, {i['origin']['lon']:.5f}",
         f"Destination : {i['destination']['lat']:.5f}, {i['destination']['lon']:.5f}",
         f"Vehicle     : VED #{i['vehicle_id']} ({i['powertrain']}, {i['vehicle_class']})",
         f"Departure   : {i['departure']}",
         f"Road network: {g['edges']:,} directed edges from {g['ways']:,} OSM ways ({g['road_data']})",
         f"Live traffic: {lv['note']}", ""]
    rows = []
    for p in ("fastest", "eco", "balanced"):
        r = rep["recommendations"][p]
        rows.append([PREF_TITLES[p], r["name"], _fmt(r["distance_km"], ".2f"), _fmt(r["travel_time_min"], ".1f"),
                     _fmt(r["fuel_l"], ".3f"), _fmt(r["fuel_l_per_100km"], ".1f"), _fmt(r["co2_kg"], ".3f"),
                     _fmt(r["live_coverage_pct"], ".0f") + ("%" if r["live_coverage_pct"] is not None else "")])
    L += [_table(["Preference", "Route", "km", "min", "fuel L", "L/100km", "CO2 kg", "live cover"], rows), ""]
    L.append("Comparison with the Fastest route")
    crow = []
    for p in ("eco", "balanced"):
        c = rep["comparison"][p]
        if c["same_route_as_fastest"]:
            crow.append([PREF_TITLES[p], "same route", "-", "-", "-"])
        else:
            crow.append([PREF_TITLES[p], _fmt(c["distance_delta"], "+.2f") + " km",
                         f"{_fmt(c['time_delta'], '+.1f')} min ({_fmt(c['time_delta_pct'], '+.1f')}%)",
                         f"{_fmt(c['fuel_delta'], '+.3f')} L ({_fmt(c['fuel_delta_pct'], '+.1f')}%)",
                         f"{_fmt(c['co2_delta'], '+.3f')} kg ({_fmt(c['co2_delta_pct'], '+.1f')}%)"])
    L += [_table(["Preference", "distance", "time", "fuel", "CO2"], crow)]
    if rep["alternatives"]:
        L += ["", f"Other candidate routes considered: {len(rep['alternatives'])}"]
        L += [_table(["Route", "km", "min", "fuel L", "CO2 kg"],
                     [[a["name"], _fmt(a["distance_km"], ".2f"), _fmt(a["travel_time_min"], ".1f"), _fmt(a["fuel_l"], ".3f"),
                       _fmt(a["co2_kg"], ".3f")] for a in rep["alternatives"]])]
    floored = [PREF_TITLES[p] for p, r in rep["recommendations"].items() if r["speed_floored_edges"]]
    L += ["", "Notes:",
          "  - Fuel and CO2 are model estimates (VED model, Ann Arbor data), not measurements; CO2 is gasoline tailpipe only.",
          "  - Segments without a fresh live reading use static speeds (OSM maxspeed / road-type default), which assume free flow.",
          "  - 'live cover' = share of route distance on roads with a fresh TomTom reading."]
    if floored:
        L.append(f"  - Standstill segments (speed floored at 2 km/h for travel time) on: {', '.join(floored)}.")
    L.append(f"  (computed in {rep['elapsed_s']} s)")
    return "\n".join(L)


# ----------------------------------------------------------------------------- entry point
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.alternatives < 0 or args.margin_km <= 0 or args.max_live_age_min <= 0:
            raise CliError("--alternatives must be >= 0 and --margin-km / --max-live-age-min must be > 0")
        rep = plan(args)
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        return e.code
    print(json.dumps(rep, indent=2, default=float) if args.json else format_report(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
