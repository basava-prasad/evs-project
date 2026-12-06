"""Directed road graph built from OSM ways (``node_refs`` + WKB LineString geometry). No route optimisation here.

Model
-----
* Nodes are OSM node ids with (lon, lat). Ways connect wherever they SHARE a node, including mid-way, so every way
  is split into one directed edge per consecutive node pair. This is what makes junctions real.
* Edges are kept in a multigraph: two roads between the same two nodes stay as two edges (distinct ``osm_way_id``).
* Each edge has: ``u, v, osm_way_id, seq, direction, highway, name, length_m`` (haversine on the stored coordinates),
  ``maxspeed_kmh``, ``lanes`` and live-traffic columns (NaN unless a valid reading exists - never invented).

One-way handling (``oneway_mode``)
----------------------------------
  oneway = yes / true / 1                -> forward edges only (in node_refs order)
  oneway = -1 / reverse                  -> reverse edges only
  oneway = no / false / 0                -> both directions (overrides every implied rule)
  oneway missing: junction = roundabout / circular, or highway = motorway / motorway_link -> forward only (OSM
                  implied one-way); everything else -> both directions
  oneway = alternating / reversible      -> way EXCLUDED (direction depends on time of day and is not in the data;
                  omitting it is safe, assuming a direction could route the wrong way). Counted in ``stats``.
Other exclusions (counted by reason in ``stats['skipped']``): non-drivable ``highway`` values, ``access`` = no /
private, duplicate way id, geometry_status != 'complete', missing/undecodable geometry, fewer than 2 nodes,
node_refs / coordinate count mismatch, non-finite or out-of-range coordinates. Self-loop pairs (same node twice in
a row) are dropped. Turn restrictions (OSM relations) are NOT modelled.

Paths: ``find_connected_path`` is a breadth-first search (fewest edges). It answers "are these two places connected
by drivable, direction-respecting roads, and via which edges?" - it is NOT a shortest/fastest/eco route.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from src.routing.segment_features import DRIVABLE_HIGHWAYS, _tag, parse_maxspeed, usable_live_speeds
from src.utils.paths import INTERIM_DIR

DEFAULT_WAYS_DIR = INTERIM_DIR / "road_network" / "osm_highways"
EARTH_RADIUS_M = 6_371_008.8
EXCLUDED_ACCESS = frozenset({"no", "private"})
IMPLIED_ONEWAY_HIGHWAYS = frozenset({"motorway", "motorway_link"})
IMPLIED_ONEWAY_JUNCTIONS = frozenset({"roundabout", "circular"})
WAY_COLUMNS = ["osm_way_id", "highway", "oneway", "access", "lanes", "name", "tags", "node_refs", "geometry",
               "geometry_status", "bbox"]


class RoadGraphError(ValueError):
    """Invalid input to the graph builder or a query that cannot be answered."""


# ----------------------------------------------------------------------------- geometry helpers
def haversine_m(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(a, dtype="float64")) for a in (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def oneway_mode(oneway, highway, tags=None) -> str:
    """'forward' | 'reverse' | 'both' | 'excluded' (see module docstring)."""
    v = None if oneway is None or (isinstance(oneway, float) and np.isnan(oneway)) else str(oneway).strip().lower()
    if v in ("yes", "true", "1"):
        return "forward"
    if v in ("-1", "reverse"):
        return "reverse"
    if v in ("no", "false", "0"):
        return "both"
    if v in ("alternating", "reversible"):
        return "excluded"
    junction = _tag(tags, "junction")
    if (junction is not None and str(junction).lower() in IMPLIED_ONEWAY_JUNCTIONS) or highway in IMPLIED_ONEWAY_HIGHWAYS:
        return "forward"
    return "both"


def _decode_coords(geometry, n_nodes: int):
    """(coords (n,2) lon/lat, None) or (None, reason)."""
    if geometry is None or (isinstance(geometry, float) and np.isnan(geometry)):
        return None, "missing_geometry"
    try:
        geom = shapely.from_wkb(geometry) if isinstance(geometry, (bytes, bytearray)) else geometry
        coords = shapely.get_coordinates(geom)
    except Exception:
        return None, "undecodable_geometry"
    if coords.shape[0] != n_nodes:
        return None, "node_geometry_mismatch"
    if not np.isfinite(coords).all() or (np.abs(coords[:, 0]) > 180).any() or (np.abs(coords[:, 1]) > 90).any():
        return None, "invalid_coordinates"
    return coords, None


# ----------------------------------------------------------------------------- the graph
@dataclass
class ConnectedPath:
    nodes: list[int]
    edge_index: list[int]          # row positions in RoadGraph.edges
    length_m: float


class RoadGraph:
    def __init__(self, node_ids: np.ndarray, lon: np.ndarray, lat: np.ndarray, edges: pd.DataFrame, stats: dict):
        self.node_ids = node_ids
        self.lon, self.lat = lon, lat
        self.edges = edges.reset_index(drop=True)
        self.stats = stats
        self._idx = {int(n): i for i, n in enumerate(node_ids)}
        out: dict[int, list[int]] = {}
        for i, u in enumerate(self.edges["u"].to_numpy()):
            out.setdefault(int(u), []).append(i)
        self._out = out
        self._trees: dict[str, tuple] = {}
        self._ref_lat = float(np.mean(lat)) if len(lat) else 0.0

    # -- basic info
    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def has_node(self, node: int) -> bool:
        return int(node) in self._idx

    def node_xy(self, node: int) -> tuple[float, float]:
        i = self._idx[int(node)]
        return float(self.lon[i]), float(self.lat[i])

    def out_edges(self, node: int) -> list[int]:
        return list(self._out.get(int(node), ()))

    def successors(self, node: int) -> list[tuple[int, int]]:
        """[(neighbour node, edge row)] for every directed edge leaving ``node`` (parallel edges listed separately)."""
        v = self.edges["v"].to_numpy()
        return [(int(v[i]), i) for i in self._out.get(int(node), ())]

    def edges_between(self, u: int, v: int) -> list[int]:
        return [i for n, i in self.successors(u) if n == int(v)]

    # -- locations
    def nearest_node(self, lon: float, lat: float, max_distance_m: float = 250.0, direction: str = "out") -> tuple[int, float]:
        """Closest graph node to a location, restricted to nodes a trip can actually start from / end at.

        ``direction="out"``: nodes with an outgoing edge (use for an origin); ``"in"``: nodes with an incoming edge
        (use for a destination - the end of a dead-end one-way road has no outgoing edge); ``"any"``: either.
        Raises ``RoadGraphError`` if nothing qualifies within ``max_distance_m``.
        """
        if direction not in ("out", "in", "any"):
            raise RoadGraphError("direction must be 'out', 'in' or 'any'")
        if not (np.isfinite(lon) and np.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
            raise RoadGraphError(f"invalid location ({lon}, {lat})")
        if direction not in self._trees:
            has_out = set(int(x) for x in self.edges["u"].unique()) if self.n_edges else set()
            has_in = set(int(x) for x in self.edges["v"].unique()) if self.n_edges else set()
            ok = {"out": has_out, "in": has_in, "any": has_out | has_in}[direction]
            ids = np.array([n for n in self.node_ids if int(n) in ok], dtype="int64")
            ix = np.array([self._idx[int(n)] for n in ids], dtype="int64")
            self._trees[direction] = (ids, cKDTree(self._to_xy(self.lon[ix], self.lat[ix])) if len(ix) else None)
        ids, tree = self._trees[direction]
        if tree is None:
            raise RoadGraphError("graph has no routable nodes")
        d, j = tree.query(self._to_xy(np.array([lon]), np.array([lat]))[0])
        if d > max_distance_m:
            raise RoadGraphError(f"no road node within {max_distance_m:.0f} m of ({lon}, {lat}); nearest is {d:.0f} m away")
        return int(ids[j]), float(d)

    def _to_xy(self, lon, lat):
        k = 111_320.0
        return np.column_stack([np.asarray(lon) * k * np.cos(np.radians(self._ref_lat)), np.asarray(lat) * k])

    # -- connectivity
    def reachable_from(self, node: int) -> set[int]:
        if not self.has_node(node):
            raise RoadGraphError(f"unknown node {node}")
        seen, queue = {int(node)}, deque([int(node)])
        while queue:
            for v, _ in self.successors(queue.popleft()):
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        return seen

    def find_connected_path(self, source: int, target: int) -> ConnectedPath | None:
        """Fewest-edges directed path, or None if ``target`` cannot be reached from ``source``."""
        for n in (source, target):
            if not self.has_node(n):
                raise RoadGraphError(f"unknown node {n}")
        source, target = int(source), int(target)
        if source == target:
            return ConnectedPath([source], [], 0.0)
        parent: dict[int, tuple[int, int]] = {}
        queue = deque([source])
        seen = {source}
        while queue:
            u = queue.popleft()
            for v, e in self.successors(u):
                if v in seen:
                    continue
                seen.add(v)
                parent[v] = (u, e)
                if v == target:
                    nodes, eds, cur = [v], [], v
                    while cur != source:
                        pu, pe = parent[cur]
                        eds.append(pe)
                        nodes.append(pu)
                        cur = pu
                    nodes.reverse()
                    eds.reverse()
                    return ConnectedPath(nodes, eds, float(self.edges["length_m"].to_numpy()[eds].sum()))
                queue.append(v)
        return None

    def find_connected_path_between_locations(self, origin: tuple[float, float], destination: tuple[float, float],
                                              max_snap_m: float = 250.0) -> ConnectedPath | None:
        """Snap (lon, lat) pairs to the nearest road nodes, then ``find_connected_path``."""
        a, _ = self.nearest_node(*origin, max_distance_m=max_snap_m, direction="out")
        b, _ = self.nearest_node(*destination, max_distance_m=max_snap_m, direction="in")
        return self.find_connected_path(a, b)

    def strongly_connected_components(self) -> np.ndarray:
        """Component label per node (aligned with ``node_ids``): mutually reachable node sets."""
        if self.n_edges == 0:
            return np.arange(self.n_nodes)
        u = self.edges["u"].map(self._idx).to_numpy()
        v = self.edges["v"].map(self._idx).to_numpy()
        m = coo_matrix((np.ones(len(u), dtype="int8"), (u, v)), shape=(self.n_nodes, self.n_nodes))
        return connected_components(m, directed=True, connection="strong")[1]

    def largest_scc_share(self) -> float:
        if self.n_nodes == 0:
            return 0.0
        labels = self.strongly_connected_components()
        return float(np.bincount(labels).max() / self.n_nodes)

    # -- attributes
    def attach_live(self, live: pd.DataFrame | None, now=None, max_age_s: float | None = None) -> int:
        """Attach valid TomTom readings (by osm_way_id) to every edge of that way; returns edges that got one.

        Uses ``segment_features.usable_live_speeds`` (status ok, no closure, finite speed, fresh). Edges with no
        valid reading keep NaN - nothing is estimated or filled. Replaces earlier live columns.
        """
        kw = {} if max_age_s is None else {"max_age_s": max_age_s}
        lv = usable_live_speeds(live, now=now, **kw)
        e = self.edges
        for c in ("current_speed_kmph", "free_flow_speed_kmph", "speed_ratio", "live_age_s"):
            e[c] = e["osm_way_id"].map(lv[c]) if len(lv) else np.nan
        e["live_available"] = e["current_speed_kmph"].notna()
        return int(e["live_available"].sum())

    def path_edges(self, path: ConnectedPath) -> pd.DataFrame:
        """Edge table for a path, in order (one row per directed edge)."""
        return self.edges.iloc[path.edge_index].copy()


# ----------------------------------------------------------------------------- builder
def build_road_graph(ways: pd.DataFrame, live: pd.DataFrame | None = None, now=None,
                     drivable: frozenset[str] | set[str] = DRIVABLE_HIGHWAYS) -> RoadGraph:
    """Build the directed graph from an OSM ways table (columns as in data/interim/road_network/osm_highways)."""
    if not isinstance(ways, pd.DataFrame):
        raise RoadGraphError(f"ways must be a DataFrame, got {type(ways).__name__}")
    need = [c for c in ("osm_way_id", "highway", "node_refs", "geometry") if c not in ways.columns]
    if need:
        raise RoadGraphError(f"ways table lacks required columns: {need}")
    skipped: Counter = Counter()
    seen_ways: set[int] = set()
    node_xy: dict[int, tuple[float, float]] = {}
    conflicts = 0
    cols: dict[str, list] = {k: [] for k in ("u", "v", "osm_way_id", "seq", "direction", "highway", "name", "length_m",
                                              "maxspeed_kmh", "lanes", "oneway_mode")}
    getcol = lambda name: ways[name].to_numpy() if name in ways.columns else [None] * len(ways)  # noqa: E731
    for wid, hw, ow, acc, lanes, name, tags, refs, geom, status in zip(
            getcol("osm_way_id"), getcol("highway"), getcol("oneway"), getcol("access"), getcol("lanes"),
            getcol("name"), getcol("tags"), getcol("node_refs"), getcol("geometry"), getcol("geometry_status")):
        if hw not in drivable:
            skipped["not_drivable_highway"] += 1
            continue
        if acc is not None and str(acc).lower() in EXCLUDED_ACCESS:
            skipped["access_restricted"] += 1
            continue
        try:
            wid = int(wid)
        except (TypeError, ValueError):
            skipped["invalid_way_id"] += 1
            continue
        if wid in seen_ways:
            skipped["duplicate_way_id"] += 1
            continue
        mode = oneway_mode(ow, hw, tags)
        if mode == "excluded":
            skipped["time_dependent_oneway"] += 1
            continue
        if status is not None and str(status) != "complete":
            skipped["incomplete_geometry"] += 1
            continue
        refs = np.asarray(refs if refs is not None else [], dtype="int64") if not (isinstance(refs, float) and np.isnan(refs)) else np.array([], dtype="int64")
        if len(refs) < 2:
            skipped["fewer_than_2_nodes"] += 1
            continue
        coords, reason = _decode_coords(geom, len(refs))
        if reason:
            skipped[reason] += 1
            continue
        seen_ways.add(wid)
        ms = parse_maxspeed(_tag(tags, "maxspeed"))
        ln = pd.to_numeric(pd.Series([lanes]), errors="coerce").iloc[0]
        nm = _tag(tags, "name") if name is None or (isinstance(name, float) and np.isnan(name)) else name
        for n, (x, y) in zip(refs, coords):
            old = node_xy.setdefault(int(n), (float(x), float(y)))
            if old != (float(x), float(y)) and haversine_m(old[0], old[1], x, y) > 1.0:
                conflicts += 1
        seg_len = haversine_m(coords[:-1, 0], coords[:-1, 1], coords[1:, 0], coords[1:, 1])
        for i in range(len(refs) - 1):
            a, b = int(refs[i]), int(refs[i + 1])
            if a == b:
                skipped["self_loop_edge"] += 1
                continue
            dirs = []
            if mode in ("forward", "both"):
                dirs.append((a, b, "forward"))
            if mode in ("reverse", "both"):
                dirs.append((b, a, "reverse"))
            for u, v, d in dirs:
                for k, val in zip(cols, (u, v, wid, i, d, hw, nm, float(seg_len[i]), ms, ln, mode)):
                    cols[k].append(val)
    edges = pd.DataFrame(cols)
    edges["u"] = edges["u"].astype("int64")
    edges["v"] = edges["v"].astype("int64")
    for c in ("length_m", "maxspeed_kmh", "lanes"):
        edges[c] = edges[c].astype("float64")
    ids = np.array(sorted(node_xy), dtype="int64")
    used = set(edges["u"]).union(edges["v"])
    ids = np.array([n for n in ids if int(n) in used], dtype="int64")
    lonlat = np.array([node_xy[int(n)] for n in ids], dtype="float64").reshape(-1, 2)
    stats = {"ways_in": int(len(ways)), "ways_used": len(seen_ways), "skipped": dict(skipped),
             "edges": int(len(edges)), "nodes": int(len(ids)), "node_coordinate_conflicts": int(conflicts),
             "zero_length_edges": int((edges["length_m"] == 0).sum()) if len(edges) else 0}
    g = RoadGraph(ids, lonlat[:, 0], lonlat[:, 1], edges, stats)
    g.attach_live(live, now=now)
    return g


def load_osm_ways(path: str | Path | None = None, bbox: tuple[float, float, float, float] | None = None,
                  highways: frozenset[str] | set[str] | None = DRIVABLE_HIGHWAYS) -> pd.DataFrame:
    """Read the extracted OSM highway GeoParquet parts (read-only), optionally clipped to a (min_lon, min_lat,
    max_lon, max_lat) box (ways whose bounding box intersects it) and to drivable highway classes."""
    import pyarrow.parquet as pq
    root = Path(path) if path is not None else DEFAULT_WAYS_DIR
    parts = sorted(root.glob("part-*.parquet")) if root.is_dir() else ([root] if root.is_file() else [])
    if not parts:
        raise FileNotFoundError(f"no OSM way parquet parts found at {root}")
    frames = []
    for p in parts:
        avail = set(pq.ParquetFile(p).schema_arrow.names)
        df = pq.read_table(p, columns=[c for c in WAY_COLUMNS if c in avail]).to_pandas()
        if highways is not None:
            df = df[df["highway"].isin(highways)]
        if bbox is not None and len(df):
            x0, y0, x1, y1 = bbox
            # ways with a NULL bbox (incomplete geometry) cannot be placed, so a bbox query leaves them out
            b = pd.DataFrame([x if isinstance(x, dict) else {} for x in df["bbox"]], index=df.index,
                             columns=["xmin", "ymin", "xmax", "ymax"]).astype("float64")
            df = df[(b["xmax"] >= x0) & (b["xmin"] <= x1) & (b["ymax"] >= y0) & (b["ymin"] <= y1)]
        if len(df):
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=WAY_COLUMNS)


__all__ = ["ConnectedPath", "RoadGraph", "RoadGraphError", "build_road_graph", "haversine_m", "load_osm_ways",
           "oneway_mode"]
