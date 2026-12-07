"""City-wide route planner: traffic-aware Fastest / Eco-Friendly / Balanced routes with turn-by-turn directions.

Per-edge costs for a departure time and vehicle
------------------------------------------------
* free-flow speed  = OSM maxspeed or road-class default, scaled by the factor TomTom's free-flow speeds show for the
  monitored roads; the monitored corridors use TomTom's own free-flow speed.
* congestion       = speed ratio predicted by the trained traffic model (live reading instead when one is fresh).
* time             = length / speed + up to ``SIGNAL_DELAY_S`` per signalised junction entered (less when roads
                     are empty) + turn delays at junctions
                     (``TURN_DELAY_S``; traffic drives on the left, so right turns wait longer). U-turns are also
                     discouraged in the search. The search runs over road segments, so each turn has its own cost.
* fuel             = VED model rate at that speed x moving time + idle rate x signal delay.
* exposure         = CO2 emission density of the grid cell (0..1), weighted by time spent there.

Why three *different* routes
----------------------------
On many trips the quickest path also burns the least fuel, so three separate optimisations return one path three
times. The planner therefore collects genuinely different candidate paths (each shares at most ``MAX_SHARE`` of its
length with another) and gives each preference the best one *not already shown*. Every number stays the route's real
estimate: if the "Eco" alternative burns more than the fastest route, the result says so, and the labels follow:
the fastest route is shown as "Fastest · Eco", the leftover route as "Second Best", and the third as
"Cleaner Air" when it has the lowest emission exposure.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from src.data.live_traffic import history as H
from src.models import grid_models, traffic_models, ved_inference
from src.routing import city_data as cd
from src.routing import directions as dr
from src.routing import segment_features as sf
from src.routing import sustainability as su
from src.routing import travel_modes as tm
from src.routing.scoring import CO2_G_PER_L_GASOLINE

M_PER_DEG = 111_320.0
SIGNAL_DELAY_S = 15.0            # assumed average wait per signalised junction (not measured)
QUIET_SIGNAL_SHARE = 0.35        # share of that delay left when the roads are empty
MIN_SPEED_KMH = 4.0
TURN_DELAY_S = {"left": 4.0, "right": 10.0, "uturn": 40.0}      # assumed, not measured
UTURN_DETERRENT_S = 60.0         # routing only: extra reluctance to U-turn at a junction or across a median
REVERSE_DETERRENT_S = 240.0      # routing only: turning straight back on the same road
EXPOSURE_WEIGHT = 0.15           # how strongly the eco route avoids high-emission areas
MAX_SHARE = 0.80                 # two shown routes share at most this part of their length (relaxed only if needed)
SAVER_SHARE = 0.95               # a fuel-saving route may share more with the fastest one and still be offered as Eco
SAVING = 0.998                   # ... if it saves at least 0.2 % fuel
END_REACH_M = 1500.0             # alternatives need not differ within about this distance of either end
MAX_DETOUR = 1.6                 # alternatives may cost at most this multiple of the best time / fuel
MAX_SNAP_M = 800.0
SIDE_REACH_M = 35.0              # how much farther than the nearest road point a trip may start / end
LIVE_MAX_AGE_MIN = 45.0
CORRIDOR_M = 600.0               # a live/free-flow measurement applies to same-named ways this close to its point
# Routing-only preference against rat runs (never applied to the reported time or fuel).
CLASS_PENALTY = {"tertiary": 1.04, "tertiary_link": 1.04, "unclassified": 1.12, "road": 1.12, "residential": 1.25,
                 "living_street": 1.5, "service": 1.7}
PREFERENCES = ("fastest", "eco", "balanced")


class RouteError(ValueError):
    """A request that cannot be answered; the message is shown to the user."""


@dataclass
class Vehicle:
    key: str
    label: str
    vehicle_id: int
    note: str


VEHICLES = [Vehicle("small", "Small petrol car", 8, "VED #8, petrol"),
            Vehicle("hybrid", "Hybrid car", 5, "VED #5, hybrid"),
            Vehicle("suv", "Large SUV", 7, "VED #7, petrol")]


@dataclass
class _Query:
    """The search graph for one trip: its states are road segments, its arcs are the turns between them."""
    edges: np.ndarray            # global edge rows
    m: int                       # number of segments
    pf: np.ndarray               # turn: from segment (local)
    pt: np.ndarray               # turn: to segment (local)
    keys: np.ndarray             # pf * m + pt, ascending
    delay: np.ndarray            # seconds lost in each turn
    deter: np.ndarray            # extra routing-only seconds for each turn
    first: np.ndarray            # segments that leave the origin
    last: np.ndarray             # segments that reach the destination
    indices: np.ndarray          # CSR structure of the search graph (origin = m, destination = m + 1)
    indptr: np.ndarray
    perm: np.ndarray

    def turns(self, path: np.ndarray) -> np.ndarray:
        """Row of every turn taken along ``path``."""
        return np.searchsorted(self.keys, path[:-1] * self.m + path[1:])


@dataclass(frozen=True)
class Cost:
    """A search cost: one value per road segment plus one per turn."""
    segment: np.ndarray
    turn: np.ndarray

    def total(self, q: _Query, path: np.ndarray) -> float:
        return float(self.segment[path].sum() + self.turn[q.turns(path)].sum())


class CityRouter:
    def __init__(self, city_dir: Path = cd.CITY_DIR, speed_model: dict | None = None, exposure=None,
                 rate_function=None, live_root: Path | None = None):
        graph_file = city_dir / cd.GRAPH_FILE.name
        if not graph_file.is_file():
            raise RouteError("routing data is missing: run 'python main.py build-city' first")
        z = np.load(graph_file)
        for k in ("lon", "lat", "base", "u", "v", "length", "way", "zone", "main", "original_edge"):
            setattr(self, k, z[k])
        self.n_nodes = len(self.lon)
        self.n_original = int(z["n_original"])
        w = pd.read_parquet(city_dir / cd.WAYS_FILE.name)
        self.ways = w
        self.roads = [dr.Road(n, r, h, bool(b)) for n, r, h, b in zip(w["name"], w["ref"], w["highway"], w["roundabout"])]
        self.speed_model = speed_model if speed_model is not None else traffic_models.load_city_model()
        if exposure is None and grid_models.EXPOSURE_FILE.is_file():
            exposure = grid_models.Exposure()
        self.exposure = exposure
        self.rate_function = rate_function or self._ved_rate
        self.live_root = live_root
        self._rate_cache: dict = {}
        self._prepare_roads()
        self._prepare_snap()
        self._prepare_branches()
        self._prepare_turns()
        places = city_dir / cd.PLACES_FILE.name
        self._prepare_places(pd.read_parquet(places) if places.is_file() else None)

    # ------------------------------------------------------------------ static preparation
    def _prepare_roads(self) -> None:
        w = self.ways
        default = w["highway"].map(sf.HIGHWAY_DEFAULT_KMH).fillna(sf.FALLBACK_DEFAULT_KMH).to_numpy("float64")
        tagged = w["maxspeed_kmh"].to_numpy("float64")
        static = np.where(np.isfinite(tagged), tagged, default)
        self.road_class = w["highway"].map(traffic_models.ROAD_CLASS).fillna(0).to_numpy("int8")
        self.penalty = w["highway"].map(CLASS_PENALTY).fillna(1.0).to_numpy("float64")
        self.corridor: dict[str, np.ndarray] = {}
        self.monitored = pd.DataFrame()
        self.speed_factor = 1.0
        root = self.live_root or H.live_root()
        reg_file = root / "query_points.csv"
        files = H.run_files(root)
        measured = np.full(len(w), np.nan)
        if reg_file.is_file() and files:
            reg = pd.read_csv(reg_file)
            runs = pd.concat([pd.read_parquet(f, columns=["location_id", "status", "free_flow_speed_kmph"]) for f in files],
                             ignore_index=True)
            free = runs[runs["status"] == "ok"].groupby("location_id")["free_flow_speed_kmph"].median()
            reg = reg[reg["location_id"].isin(free.index)].copy()
            reg["free_flow"] = reg["location_id"].map(free)
            row_of = pd.Series(np.arange(len(w)), index=w["osm_way_id"].to_numpy())
            k = M_PER_DEG * np.cos(np.radians(12.97))
            factors = []
            for p in reg.itertuples():
                if p.osm_way_id not in row_of.index:
                    continue
                r = int(row_of.loc[p.osm_way_id])
                near = np.hypot((w["lon"].to_numpy() - p.lon) * k, (w["lat"].to_numpy() - p.lat) * M_PER_DEG) <= CORRIDOR_M
                name = w["name"].iat[r]
                same = near & (w["highway"].to_numpy() == w["highway"].iat[r]) & (w["name"].to_numpy() == name) if name else near & False
                same[r] = True
                rows = np.flatnonzero(same)
                self.corridor[p.location_id] = rows
                measured[rows] = p.free_flow
                factors.append(p.free_flow / static[r])
            self.monitored = reg
            if factors:
                self.speed_factor = float(np.clip(np.median(factors), 0.5, 1.2))
        self.free_kmh = np.where(np.isfinite(measured), measured, static * self.speed_factor)
        self.measured_way = np.isfinite(measured)

    def _xy(self, lon, lat) -> np.ndarray:
        return np.column_stack([np.asarray(lon) * M_PER_DEG * np.cos(np.radians(12.97)), np.asarray(lat) * M_PER_DEG])

    def _prepare_snap(self) -> None:
        usable = self.main & (self.base == np.arange(self.n_nodes))
        street = np.zeros(self.n_nodes, dtype=bool)
        good = ~self.ways["highway"].isin(["service", "motorway", "motorway_link"]).to_numpy()
        m = good[self.way]
        street[self.u[m]] = True
        street[self.v[m]] = True
        self._snap_all = np.flatnonzero(usable)
        self._snap_street = np.flatnonzero(usable & street)
        if len(self._snap_all) == 0:
            raise RouteError("the road graph has no connected roads")
        self._tree_all = cKDTree(self._xy(self.lon[self._snap_all], self.lat[self._snap_all]))
        self._tree_street = (cKDTree(self._xy(self.lon[self._snap_street], self.lat[self._snap_street]))
                             if len(self._snap_street) else None)
        clones: dict[int, list[int]] = {}
        for c in np.flatnonzero(self.base != np.arange(self.n_nodes)):
            clones.setdefault(int(self.base[c]), []).append(int(c))
        self._clones = clones

    def _prepare_branches(self) -> None:
        rows = np.flatnonzero(self.original_edge)
        a = self.base[self.u[rows]]
        order = np.argsort(a, kind="stable")
        self._br_edge = rows[order]
        self._br_start = np.searchsorted(a[order], np.arange(self.n_nodes + 1))

    def _prepare_turns(self) -> None:
        dx = (self.lon[self.v] - self.lon[self.u]) * np.cos(np.radians(self.lat[self.u]))
        dy = self.lat[self.v] - self.lat[self.u]
        self.heading = np.degrees(np.arctan2(dx, dy)).astype("float32")
        rows = np.flatnonzero(self.original_edge)
        a, b = self.base[self.u[rows]].astype("int64"), self.base[self.v[rows]].astype("int64")
        pairs = np.unique(np.minimum(a, b) * self.n_nodes + np.maximum(a, b))
        self.degree = (np.bincount(pairs // self.n_nodes, minlength=self.n_nodes)
                       + np.bincount(pairs % self.n_nodes, minlength=self.n_nodes))

    def branches(self, node: int) -> list[dr.Branch]:
        out = []
        for e in self._br_edge[self._br_start[node]:self._br_start[node + 1]]:
            t = int(self.base[self.v[e]])
            out.append(dr.Branch(float(self.lon[t]), float(self.lat[t]), t, self.roads[self.way[e]]))
        return out

    # ------------------------------------------------------------------ place search
    def _prepare_places(self, places: pd.DataFrame | None) -> None:
        if places is None or places.empty:
            self.places = pd.DataFrame(columns=["name", "alt", "kind", "lon", "lat", "_key", "_rank", "near"])
            return
        rank = {"area": 0, "airport": 0, "metro station": 1, "bus station": 1, "railway station": 1, "mall": 2,
                "hospital": 2, "university": 2, "college": 2, "park": 2, "stadium": 2, "attraction": 2, "road": 2.5,
                "marketplace": 2, "bus stop": 5}
        p = places.reset_index(drop=True).copy()
        p["_key"] = (" " + p["name"].str.lower() + " ; " + p["alt"].fillna("").str.lower()).str.replace(".", "", regex=False)
        p["_rank"] = p["kind"].map(rank).fillna(4)
        areas = p[p["kind"] == "area"]
        if len(areas):
            tree = cKDTree(self._xy(areas["lon"], areas["lat"]))
            d, j = tree.query(self._xy(p["lon"], p["lat"]))
            p["near"] = np.where(d < 4000, areas["name"].to_numpy()[j], "")
        else:
            p["near"] = ""
        self.places = p

    def search(self, text: str, limit: int = 8) -> list[dict]:
        words = text.lower().replace(".", "").replace(",", " ").split()
        if not words or self.places.empty:
            return []
        p = self.places
        mask = np.ones(len(p), dtype=bool)
        context = p["_key"] + " " + p["near"].str.lower()
        for word in words:
            mask &= context.str.contains(word, regex=False).to_numpy()
        hit = p[mask].copy()
        if hit.empty:
            return []
        phrase = " ".join(words)
        name = hit["name"].str.lower().str.replace(".", "", regex=False)
        hit["_score"] = (np.where(name == phrase, -14, 0) + np.where(name.str.startswith(phrase), -3, 0)
                         + np.where(hit["_key"].str.contains(" " + words[0], regex=False), -3, 0)
                         + np.where(name.str.contains(words[0], regex=False), -2, 0)
                         + hit["_rank"] * 4 + name.str.len() / 40)
        out, seen = [], []
        for r in hit.sort_values("_score").head(60).itertuples():
            if any(r.name == n and abs(r.lon - x) < 0.03 and abs(r.lat - y) < 0.03 for n, x, y in seen):
                continue
            seen.append((r.name, r.lon, r.lat))
            near = r.near if isinstance(r.near, str) else ""
            sub = r.kind + (f" · {near}" if near and near != r.name else "")
            out.append({"name": r.name, "detail": sub, "kind": r.kind, "lon": float(r.lon), "lat": float(r.lat)})
            if len(out) >= limit:
                break
        return out

    def describe(self, lon: float, lat: float) -> str:
        """A readable label for a clicked point: the road there and the neighbourhood."""
        coords = f"{lat:.5f}, {lon:.5f}"
        q = self._xy([lon], [lat])[0]
        dist, j = self._tree_all.query(q, k=min(12, len(self._snap_all)), distance_upper_bound=150)
        road = ""
        for d, i in zip(np.atleast_1d(dist), np.atleast_1d(j)):
            if not np.isfinite(d):
                break
            node = int(self._snap_all[i])
            road = next((b.road.name for b in self.branches(node) if b.road.name), "")
            if road:
                break
        area, p = "", self.places
        if len(p):
            areas = p[p["kind"] == "area"]
            if len(areas):
                d = np.hypot(*(self._xy(areas["lon"], areas["lat"]) - q).T)
                if d.min() < 3000:
                    area = areas["name"].iat[int(np.argmin(d))]
        if road:
            return f"{road}, {area}" if area and area != road else road
        return f"Near {area} ({coords})" if area else coords

    # ------------------------------------------------------------------ time-dependent inputs
    def live_readings(self, now: pd.Timestamp | None = None) -> pd.DataFrame:
        """Newest fresh, successful, open-road reading per monitored location (may be empty)."""
        now = pd.Timestamp.now(tz="UTC") if now is None else now
        files = H.run_files(self.live_root or H.live_root())[-6:]
        cols = ["location_id", "location", "status", "fetched_at_utc", "current_speed_kmph", "free_flow_speed_kmph",
                "speed_ratio", "road_closure"]
        if not files:
            return pd.DataFrame(columns=cols)
        d = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
        d = d[d["status"] == "ok"].copy()
        d["fetched_at_utc"] = pd.to_datetime(d["fetched_at_utc"], utc=True, errors="coerce")
        age = (now - d["fetched_at_utc"]).dt.total_seconds() / 60
        d = d[(age <= LIVE_MAX_AGE_MIN) & (age >= -5) & ~d["road_closure"].fillna(False).astype(bool)]
        return d.sort_values("fetched_at_utc").drop_duplicates("location_id", keep="last")

    def congestion(self, rows: np.ndarray, departure: pd.Timestamp) -> np.ndarray:
        """Predicted speed ratio (1 = free flow) for the way rows ``rows``."""
        if self.speed_model is None:
            return np.ones(len(rows))
        t = traffic_models.time_features(departure)
        w = self.ways

        def frame(r, cls, free):
            return pd.DataFrame({"hour_sin": t["hour_sin"], "hour_cos": t["hour_cos"], "dow": t["dow"],
                                 "is_weekend": t["is_weekend"], "road_class": cls, "free_flow_speed_kmph": free,
                                 "lat": w["lat"].to_numpy()[r], "lon": w["lon"].to_numpy()[r]})

        cls = self.road_class[rows]
        out = np.ones(len(rows))
        major = cls > 0
        if major.any():
            r = rows[major]
            out[major] = traffic_models.predict_ratio(self.speed_model, frame(r, cls[major], self.free_kmh[r]))
        if (~major).any():                              # minor roads: city-wide average over the monitored points
            if len(self.monitored):
                m = self.monitored
                ref = pd.DataFrame({"hour_sin": t["hour_sin"], "hour_cos": t["hour_cos"], "dow": t["dow"],
                                    "is_weekend": t["is_weekend"],
                                    "road_class": m["highway"].map(traffic_models.ROAD_CLASS).fillna(1).astype(int),
                                    "free_flow_speed_kmph": m["free_flow"], "lat": m["lat"], "lon": m["lon"]})
                out[~major] = float(traffic_models.predict_ratio(self.speed_model, ref).mean())
            else:
                out[~major] = out[major].mean() if major.any() else 1.0
        return out

    def _ved_rate(self, speeds: np.ndarray, vehicle: Vehicle, departure: pd.Timestamp) -> np.ndarray:
        profile = ved_inference.get_vehicle_profile(vehicle.vehicle_id)
        f = sf.estimate_window_features(speeds)
        hour, dow, month = sf._departure_parts(departure)
        f["oat_c"] = np.nan
        f["hour"], f["dow"], f["month"] = float(hour), int(dow), int(month)
        return ved_inference.predict_rate(ved_inference.with_vehicle_profile(f, profile))

    def fuel_curve(self, vehicle: Vehicle, departure: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
        """(speeds km/h, fuel L/h): the model evaluated once on a fine speed grid, then interpolated per road."""
        key = (vehicle.vehicle_id, departure.hour, departure.dayofweek, departure.month)
        if key not in self._rate_cache:
            speeds = np.arange(0.0, 120.5, 0.5)
            if len(self._rate_cache) > 200:
                self._rate_cache.clear()
            self._rate_cache[key] = (speeds, np.asarray(self.rate_function(speeds, vehicle, departure), "float64"))
        return self._rate_cache[key]

    # ------------------------------------------------------------------ geometry helpers
    def snap(self, lon: float, lat: float) -> tuple[int, float]:
        if not (np.isfinite(lon) and np.isfinite(lat)):
            raise RouteError("invalid location")
        q = self._xy([lon], [lat])[0]
        d, j = self._tree_all.query(q)
        node, dist = int(self._snap_all[j]), float(d)
        if self._tree_street is not None:
            ds, js = self._tree_street.query(q)
            if ds <= d + 60:
                node, dist = int(self._snap_street[js]), float(ds)
        if dist > MAX_SNAP_M:
            raise RouteError(f"no road within {MAX_SNAP_M:.0f} m of that point. The map covers Bengaluru and its surroundings.")
        return node, dist

    def access_nodes(self, lon: float, lat: float, node: int, dist: float) -> list[int]:
        """The snapped node plus others about as close, so a trip may start or end on either side of a divided road."""
        q = self._xy([lon], [lat])[0]
        tree, ids = ((self._tree_street, self._snap_street) if self._tree_street is not None else
                     (self._tree_all, self._snap_all))
        near = [int(ids[j]) for j in tree.query_ball_point(q, dist + SIDE_REACH_M)]
        return sorted({node, *near})

    def _subgraph(self, starts: list[int], ends: list[int], margin_deg: float | None) -> _Query:
        src, dst = starts[0], ends[0]
        if margin_deg is None:
            keep = np.ones(self.n_nodes, dtype=bool)
        else:
            x0, x1 = sorted((self.lon[src], self.lon[dst]))
            y0, y1 = sorted((self.lat[src], self.lat[dst]))
            keep = ((self.lon >= x0 - margin_deg) & (self.lon <= x1 + margin_deg)
                    & (self.lat >= y0 - margin_deg) & (self.lat <= y1 + margin_deg))
        edges = np.flatnonzero(keep[self.u] & keep[self.v])
        m = len(edges)
        gu, gv = self.u[edges].astype("int64"), self.v[edges].astype("int64")
        order = np.argsort(gu, kind="stable")
        su = gu[order]
        lo = np.searchsorted(su, gv, side="left")
        count = np.searchsorted(su, gv, side="right") - lo
        pf = np.repeat(np.arange(m), count)
        offset = np.arange(len(pf)) - np.repeat(np.cumsum(count) - count, count)
        pt = order[np.repeat(lo, count) + offset]

        a, b = edges[pf], edges[pt]
        corner = self.base[self.v[a]]
        reverse = self.base[self.v[b]] == self.base[self.u[a]]
        junction = self.degree[corner] >= 3
        angle = (self.heading[b] - self.heading[a] + 180.0) % 360.0 - 180.0
        uturn = reverse | (junction & (np.abs(angle) > 150))
        right = junction & ~uturn & (angle > 45)
        left = junction & ~uturn & (angle < -45)
        delay = (TURN_DELAY_S["left"] * left + TURN_DELAY_S["right"] * right + TURN_DELAY_S["uturn"] * uturn)
        deter = np.where(reverse, REVERSE_DETERRENT_S, UTURN_DETERRENT_S * uturn)

        first = np.flatnonzero(np.isin(gu, starts))
        last = np.flatnonzero(np.isin(gv, ends + [c for d in ends for c in self._clones.get(d, [])]))
        rows = np.concatenate([pf, np.full(len(first), m), last])
        cols = np.concatenate([pt, first, np.full(len(last), m + 1)])
        perm = np.argsort(rows, kind="stable")
        indptr = np.searchsorted(rows[perm], np.arange(m + 3))
        return _Query(edges, m, pf, pt, pf * m + pt, delay, deter, first, last, cols[perm], indptr, perm)

    def _shortest(self, q: _Query, cost: Cost) -> np.ndarray | None:
        """Cheapest path from the origin to the destination as local segment positions."""
        data = np.concatenate([cost.segment[q.pt] + cost.turn, cost.segment[q.first], np.zeros(len(q.last))])
        data = np.maximum(data, 1e-9)[q.perm]
        graph = csr_matrix((data, q.indices, q.indptr), shape=(q.m + 2, q.m + 2))
        dist, pred = dijkstra(graph, directed=True, indices=q.m, return_predecessors=True)
        if not np.isfinite(dist[q.m + 1]):
            return None
        path = []
        s = int(pred[q.m + 1])
        while s != q.m:
            path.append(s)
            s = int(pred[s])
        return np.array(path[::-1], dtype="int64")

    def _metrics(self, q: _Query, c: dict, p: np.ndarray) -> tuple[float, float]:
        """(seconds, litres) of a path, turn delays included."""
        wait = float(q.delay[q.turns(p)].sum())
        return float(c["time"][p].sum()) + wait, float(c["fuel"][p].sum()) + c["idle_lph"] * wait / 3600.0

    # ------------------------------------------------------------------ planning
    def _departure(self, departure, now: pd.Timestamp) -> pd.Timestamp:
        try:
            dep = now.tz_convert("Asia/Kolkata") if departure in (None, "") else pd.Timestamp(departure)
        except (ValueError, TypeError):
            raise RouteError(f"cannot read the departure time {departure!r}") from None
        if pd.isna(dep):
            raise RouteError("cannot read the departure time")
        return dep.tz_localize("Asia/Kolkata") if dep.tzinfo is None else dep.tz_convert("Asia/Kolkata")

    def _trip(self, origin, destination, vehicle: str, dep: pd.Timestamp, now: pd.Timestamp):
        """Search graph and costs of one trip: (vehicle, query, costs, origin node, dest node, snap m, snap m)."""
        car = next((v for v in VEHICLES if v.key == vehicle), None)
        if car is None:
            raise RouteError(f"unknown vehicle {vehicle!r}")
        src, snap_a = self.snap(*origin)
        dst, snap_b = self.snap(*destination)
        if src == dst:
            raise RouteError("the start and destination are at the same place")
        starts = [src] + [n for n in self.access_nodes(*origin, src, snap_a) if n != src]
        ends = [dst] + [n for n in self.access_nodes(*destination, dst, snap_b) if n != dst]
        if set(starts) & set(ends):                       # very short trip: keep to the exact snapped points
            starts, ends = [src], [dst]
        span = float(np.hypot(self.lon[src] - self.lon[dst], self.lat[src] - self.lat[dst]))
        for margin in (max(0.025, 0.3 * span), max(0.08, 0.8 * span), None):
            q = self._subgraph(starts, ends, margin)
            costs = self._costs(q, car, dep, now)
            if self._shortest(q, costs["route_time"]) is not None:
                return car, q, costs, src, dst, snap_a, snap_b
        raise RouteError("there is no drivable route between these two places")

    def plan(self, origin: tuple[float, float], destination: tuple[float, float], vehicle: str = "small",
             departure=None, now: pd.Timestamp | None = None) -> dict:
        """Routes between two (lon, lat) points. Returns a JSON-ready dict."""
        t0 = time.time()
        now = pd.Timestamp.now(tz="UTC") if now is None else now
        dep = self._departure(departure, now)
        car, q, costs, src, dst, snap_a, snap_b = self._trip(origin, destination, vehicle, dep, now)
        chosen, candidates = self._three_routes(q, costs)
        routes = [self._describe_route(pref, p, q, costs, destination, dep) for pref, p in chosen.items()]
        self._explain(routes, chosen, q, costs)
        su.score_routes(routes)
        for r in routes:
            r["impact"] = tm.equivalents(r["co2_kg"])
        live = costs["live"]
        fast = routes[0]
        return {
            "routes": routes,
            "origin": {"lon": float(self.lon[src]), "lat": float(self.lat[src]), "snap_m": round(snap_a)},
            "destination": {"lon": float(self.lon[dst]), "lat": float(self.lat[dst]), "snap_m": round(snap_b)},
            "vehicle": {"key": car.key, "label": car.label, "note": car.note},
            "departure": dep.isoformat(timespec="minutes"),
            "traffic": {"source": "live + model" if live else "model", "live_locations": live,
                        "model": None if self.speed_model is None else self.speed_model["name"]},
            "modes": tm.compare_modes(fast["distance_m"], fast["duration_s"], fast["co2_kg"], car.label,
                                      self.metro_access(origin, destination)),
            "candidates_considered": candidates,
            "message": "" if len(routes) == 3 else
                       f"Only {len(routes)} different drivable route{'s' if len(routes) != 1 else ''} exist between these points.",
            "elapsed_s": round(time.time() - t0, 2),
        }

    def departure_profile(self, origin, destination, vehicle: str = "small", departure=None,
                          now: pd.Timestamp | None = None, hours=range(24)) -> dict:
        """Travel time and CO2 of this trip's routes for every departure hour of the day.

        The routes are the ones planned for ``departure``; each is then re-costed with the traffic predicted for every
        hour of that day (model only, no live readings, so the hours compare like with like).
        """
        now = pd.Timestamp.now(tz="UTC") if now is None else now
        dep = self._departure(departure, now)
        far = dep.tz_convert("UTC") + pd.Timedelta(days=3650)           # disables live readings
        car, q, costs, *_ = self._trip(origin, destination, vehicle, dep, far)
        chosen, _ = self._three_routes(q, costs)
        day = dep.normalize()
        out = {pref: {"duration_s": [], "co2_kg": [], "fuel_l": []} for pref in chosen}
        for h in hours:
            c = self._costs(q, car, day + pd.Timedelta(hours=int(h)), far)
            for pref, p in chosen.items():
                secs, fuel = self._metrics(q, c, p)
                out[pref]["duration_s"].append(round(secs, 1))
                out[pref]["fuel_l"].append(round(fuel, 4))
                out[pref]["co2_kg"].append(round(fuel * CO2_G_PER_L_GASOLINE / 1000, 4))
        hours = [int(h) for h in hours]
        best = {pref: hours[int(np.argmin(v["co2_kg"]))] for pref, v in out.items()}
        worst = {pref: hours[int(np.argmax(v["co2_kg"]))] for pref, v in out.items()}
        return {"date": day.date().isoformat(), "hours": hours, "departure_hour": dep.hour, "routes": out,
                "best_hour": best, "worst_hour": worst, "vehicle": car.label}

    def metro_access(self, origin, destination, reach_m: float = tm.METRO_REACH_M) -> dict:
        """Nearest metro station to each end of the trip (from OpenStreetMap places)."""
        p = self.places
        st = p[(p["kind"] == "metro station") & ~p["name"].str.contains("propos|construction", case=False, na=False)] \
            if len(p) else p
        if st.empty:
            return {"available": False, "from": None, "to": None}
        xy = self._xy(st["lon"], st["lat"])
        ends = []
        for lon, lat in (origin, destination):
            d = np.hypot(*(xy - self._xy([lon], [lat])[0]).T)
            i = int(np.argmin(d))
            name = re.sub(r"^[A-Z]\d?\s*:\s*", "", str(st["name"].iat[i]))       # "D: Cubbon Park side" (an entrance)
            ends.append({"name": name, "distance_m": round(float(d[i])),
                         "lon": float(st["lon"].iat[i]), "lat": float(st["lat"].iat[i])})
        ride = float(np.hypot(*(self._xy([ends[0]["lon"]], [ends[0]["lat"]])[0]
                               - self._xy([ends[1]["lon"]], [ends[1]["lat"]])[0])))
        ok = all(e["distance_m"] <= reach_m for e in ends) and ride > 500
        return {"available": ok, "from": ends[0], "to": ends[1], "ride_straight_m": round(ride)}

    def _costs(self, q: _Query, car: Vehicle, dep: pd.Timestamp, now: pd.Timestamp) -> dict:
        ways = self.way[q.edges]
        used, back = np.unique(ways, return_inverse=True)
        ratio = self.congestion(used, dep)
        speed = self.free_kmh[used] * ratio
        live_used = []
        if abs((dep.tz_convert("UTC") - now).total_seconds()) <= LIVE_MAX_AGE_MIN * 60:
            for r in self.live_readings(now).itertuples():
                rows = self.corridor.get(r.location_id)
                if rows is None:
                    continue
                m = np.isin(used, rows)
                if m.any():
                    speed[m], ratio[m] = r.current_speed_kmph, r.speed_ratio
                    live_used.append(r.location)
        speed = np.maximum(speed, MIN_SPEED_KMH)
        e_speed, e_ratio = speed[back], ratio[back]
        length = self.length[q.edges].astype("float64")
        gu, gv = self.u[q.edges], self.v[q.edges]
        signal = (self.zone[gv] >= 0) & (self.zone[gu] != self.zone[gv])
        moving = length / (e_speed / 3.6)
        # signals cost less on empty roads: full delay once typical traffic is 30 % below free flow
        busy = float(np.clip((1.0 - np.median(ratio)) / 0.3, 0.0, 1.0))
        delay = signal * SIGNAL_DELAY_S * (QUIET_SIGNAL_SHARE + (1.0 - QUIET_SIGNAL_SHARE) * busy)
        t = moving + delay
        sp, rate = self.fuel_curve(car, dep)
        fuel = (np.interp(e_speed, sp, rate) * moving + rate[0] * delay) / 3600.0
        if self.exposure is not None:
            dens = self.exposure.lookup(self.ways["lon"].to_numpy()[used], self.ways["lat"].to_numpy()[used],
                                        dep.month, dep.dayofweek)[back]
        else:
            dens = np.zeros(len(q.edges))
        pen = self.penalty[ways]
        # 0 near the trip's ends, 1 in between: where alternative routes are asked to differ
        mid = self._xy((self.lon[gu] + self.lon[gv]) / 2, (self.lat[gu] + self.lat[gv]) / 2)
        ends = [self._xy([self.lon[n]], [self.lat[n]])[0] for n in (self.base[gu[q.first[0]]], self.base[gv[q.last[0]]])]
        reach = min(END_REACH_M, 0.3 * float(np.hypot(*(ends[0] - ends[1]))))
        near = np.minimum(*(np.hypot(*(mid - e).T) for e in ends))
        spread = np.clip((near - 0.25 * reach) / max(0.75 * reach, 1.0), 0.0, 1.0)
        idle = float(rate[0])
        wait = q.delay + q.deter
        burnt = idle * wait / 3600.0
        return {"time": t, "fuel": fuel, "density": dens, "length": length, "ratio": e_ratio, "signal": signal,
                "idle_lph": idle, "spread": spread, "route_time": Cost(t * pen, wait),
                "route_eco": Cost(fuel * (1 + EXPOSURE_WEIGHT * dens) * pen, burnt),
                "route_fuel": Cost(fuel * pen, burnt), "live": sorted(live_used), "measured": self.measured_way[ways]}

    def _share(self, a: np.ndarray, b: np.ndarray, q: _Query, length: np.ndarray) -> float:
        """Part of path ``a``'s length that also lies on path ``b`` (compared on real road segments)."""
        def seg(p):
            e = q.edges[p]
            return self.base[self.u[e]].astype("int64") * self.n_nodes + self.base[self.v[e]]

        total = length[a].sum()
        return float(length[a][np.isin(seg(a), seg(b))].sum() / total) if total > 0 else 1.0

    def _three_routes(self, q: _Query, c: dict) -> tuple[dict, int]:
        length = c["length"]
        by_time, by_eco = c["route_time"], c["route_eco"]
        best_t = self._shortest(q, by_time)
        best_e = self._shortest(q, by_eco)
        t_star, e_star = by_time.total(q, best_t), by_eco.total(q, best_e)
        bal = Cost(0.5 * by_time.segment / t_star + 0.5 * by_eco.segment / e_star,
                   0.5 * by_time.turn / t_star + 0.5 * by_eco.turn / e_star)

        pool: list[np.ndarray] = []
        metric: list[tuple[float, float]] = []           # (seconds, litres) per pooled path

        def add(p) -> None:
            if p is not None and not any(np.array_equal(p, o) for o in pool):
                pool.append(p)
                metric.append(self._metrics(q, c, p))

        for p in (best_t, best_e, self._shortest(q, bal), self._shortest(q, c["route_fuel"])):
            add(p)

        def distinct(p, others, limit) -> bool:
            return all(self._share(p, o, q, length) <= limit and not np.array_equal(p, o) for o in others)

        def quickest() -> int:
            return min(range(len(pool)), key=lambda i: metric[i])

        def pick(limit, detour):
            f = quickest()
            fast, (t_fast, f_fast) = pool[f], metric[f]
            within = [i for i, (t, fu) in enumerate(metric) if t <= detour * t_fast and fu <= detour * f_fast]
            ok = [i for i in within if distinct(pool[i], [fast], limit)]
            if not ok:
                return None
            eco_score = lambda i: by_eco.total(q, pool[i])  # noqa: E731
            # Eco: a route that really burns less than the fastest one, if any clearly different one does
            savers = [i for i in within if metric[i][1] < SAVING * f_fast
                      and distinct(pool[i], [fast], max(limit, SAVER_SHARE))]
            strict = [i for i in savers if i in ok]
            eco = min(strict or savers or ok, key=eco_score)
            rest = [i for i in ok if distinct(pool[i], [pool[eco]], limit)]
            if not rest:
                return None
            balanced = min(rest, key=lambda i: bal.total(q, pool[i]))
            if metric[balanced][1] < metric[eco][1]:                       # "Eco" is the thriftier of the two
                eco, balanced = balanced, eco
            return {"fastest": fast, "eco": pool[eco], "balanced": pool[balanced]}

        # push repeated searches away from roads already used, until three clearly different routes exist. The first
        # and last stretches are not penalised: routes naturally share them, and avoiding them only causes loops.
        for limit, detour, factor, rounds in ((MAX_SHARE, MAX_DETOUR, 0.4, 4), (MAX_SHARE, MAX_DETOUR, 1.0, 3),
                                              (0.90, 2.0, 2.0, 3), (0.97, 3.0, 6.0, 4)):
            used = np.zeros(q.m)
            for p in pool:
                used[p] = 1
            for k in range(rounds):
                goal = (by_time, by_eco, bal, c["route_fuel"])[k % 4]
                p = self._shortest(q, Cost(goal.segment * (1 + factor * used * c["spread"]), goal.turn))
                add(p)
                used[p] += 1
            result = pick(limit, detour)
            if result:
                return result, len(pool)

        # the road network offers fewer than three different ways: show what really exists
        f = quickest()
        out = {"fastest": pool[f]}
        others = [i for i in range(len(pool)) if distinct(pool[i], [pool[f]], 0.97) and metric[i][0] <= 3 * metric[f][0]]
        if others:
            out["eco"] = pool[min(others, key=lambda i: by_eco.total(q, pool[i]))]
        return out, len(pool)

    def _describe_route(self, pref: str, p: np.ndarray, q: _Query, c: dict, destination, dep) -> dict:
        e = q.edges[p]
        nodes = np.concatenate([[self.base[self.u[e[0]]]], self.base[self.v[e]]]).astype(int)
        lon, lat = self.lon[nodes], self.lat[nodes]
        roads = [self.roads[w] for w in self.way[e]]
        length = c["length"][p]
        t = c["time"][p] + np.concatenate([[0.0], q.delay[q.turns(p)]])      # a turn's wait belongs to the road entered
        dist, (secs, fuel) = float(length.sum()), self._metrics(q, c, p)
        steps = dr.build_steps(lon, lat, roads, nodes.tolist(), self.branches, destination, t)
        level = np.where(c["ratio"][p] >= 0.85, 0, np.where(c["ratio"][p] >= 0.65, 1, 2))
        ratio = np.clip(c["ratio"][p], 0.0, 1.0)
        bucket = np.round(ratio * 20) / 20                          # 5 % steps
        cut = np.flatnonzero(np.diff(bucket)) + 1
        traffic = [[int(a), int(b), int(level[a]), round(float(bucket[a]), 2)]
                   for a, b in zip(np.r_[0, cut], np.r_[cut, len(bucket)])]
        # congestion along the route by distance: [start fraction, end fraction, speed ratio]
        edge_end = np.cumsum(length) / max(float(length.sum()), 1e-9)
        edge_start = np.r_[0.0, edge_end[:-1]]
        profile = [[round(float(edge_start[a]), 4), round(float(edge_end[b - 1]), 4),
                    round(float((ratio[a:b] * length[a:b]).sum() / max(length[a:b].sum(), 1e-9)), 2)]
                   for a, b in zip(np.r_[0, cut], np.r_[cut, len(bucket)])]
        main: dict[str, float] = {}
        for road, d in zip(roads, length):
            if road.label:
                main[road.label] = main.get(road.label, 0.0) + float(d)
        via = [n for n, _ in sorted(main.items(), key=lambda kv: -kv[1])[:2]]
        return {
            "id": pref, "distance_m": round(dist, 1), "duration_s": round(secs, 1), "fuel_l": round(fuel, 4),
            "co2_kg": round(fuel * CO2_G_PER_L_GASOLINE / 1000, 4),
            "exposure": round(float((c["density"][p] * t).sum() / secs * 100), 1) if secs else 0.0,
            "signals": int(c["signal"][p].sum()),
            "delay_s": round(float((length / np.maximum(self.free_kmh[self.way[e]], MIN_SPEED_KMH) * 3.6
                                    * (1 / np.clip(c["ratio"][p], 0.1, 1) - 1)).sum()), 1),
            "measured_share": round(float(length[c["measured"][p]].sum() / dist), 3) if dist else 0.0,
            "arrival": (dep + pd.Timedelta(seconds=secs)).isoformat(timespec="minutes"),
            "via": ", ".join(via),
            "coords": [[round(float(x), 6), round(float(y), 6)] for x, y in zip(lon, lat)],
            "traffic": traffic, "congestion_profile": profile,
            "speed_ratio": round(float((ratio * length).sum() / dist), 3) if dist else 1.0,
            "steps": steps,
        }

    def _explain(self, routes: list[dict], chosen: dict, q: _Query, c: dict) -> None:
        """Plain-language comparison with the fastest route, computed from the route totals."""
        fast = routes[0]
        low_fuel = min(r["fuel_l"] for r in routes)
        for r in routes:
            r["shared_with_fastest"] = round(self._share(chosen[r["id"]], chosen["fastest"], q, c["length"]), 3)
            r["lowest_fuel"] = r["fuel_l"] == low_fuel
            if r is fast:
                r["note"] = ("Quickest, and also uses the least fuel of these routes." if r["lowest_fuel"] and len(routes) > 1
                             else "Quickest estimated travel time.")
                continue
            dt = (r["duration_s"] - fast["duration_s"]) / 60
            df = (r["fuel_l"] - fast["fuel_l"]) / fast["fuel_l"] * 100 if fast["fuel_l"] else 0.0
            fuel = (f"{-df:.1f}% less fuel" if df <= -0.05 else f"{df:.1f}% more fuel" if df >= 0.05
                    else "the same fuel")
            when = "same time" if abs(dt) < 0.5 else f"{abs(dt):.0f} min {'slower' if dt > 0 else 'faster'}"
            extra = []
            if r["exposure"] < fast["exposure"] - 1:
                extra.append("passes through lower-emission areas")
            if r["signals"] < fast["signals"]:
                extra.append(f"{fast['signals'] - r['signals']} fewer signals")
            r["note"] = f"{when.capitalize()}, {fuel} than the fastest route" + (f"; {', '.join(extra)}" if extra else "") + "."
            if r["id"] == "eco" and r["fuel_l"] >= fast["fuel_l"]:
                r["note"] = ("None of the other routes found saves fuel here: the fastest is also the most efficient. "
                             "This lower-emission-area alternative is " + r["note"][0].lower() + r["note"][1:]
                             if r["exposure"] < fast["exposure"] - 1 else
                             "None of the other routes found saves fuel here: the fastest is also the most efficient. "
                             "Best alternative: " + r["note"][0].lower() + r["note"][1:])
            elif r["shared_with_fastest"] > MAX_SHARE:
                r["note"] += f" Follows the fastest route for {r['shared_with_fastest']:.0%} of the way."
        # display labels: "Eco" only goes on a route that really burns the least fuel. When the fastest route is
        # also the thriftiest, it carries both labels and the runner-up is called "Second Best". The balanced route
        # then cannot sit between the two (the ideal mix is the fastest route itself, already shown), so it is the
        # third-best path; when its one real merit is the cleanest air of the three, it is named for that.
        labels = {"fastest": "Fastest", "eco": "Eco", "balanced": "Balanced"}
        for r in routes:
            r["label"] = labels.get(r["id"], r["id"].capitalize())
        eco = next((r for r in routes if r["id"] == "eco"), None)
        bal = next((r for r in routes if r["id"] == "balanced"), None)
        if eco is not None and eco["fuel_l"] >= fast["fuel_l"]:
            fast["label"], eco["label"] = "Fastest · Eco", "Second Best"
            if bal is not None and bal["exposure"] < min(fast["exposure"], eco["exposure"]) - 1:
                bal["label"] = "Cleaner Air"
