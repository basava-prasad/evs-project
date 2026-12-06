"""City-wide routing data: OSM extras (signals, turn restrictions, places) and the compact road graph.

Everything here is derived from data/raw (read-only) and written to data/processed/road_network/bengaluru/.

Graph model
-----------
Built with ``road_graph.build_road_graph`` (one-ways respected), then:

* **Turn restrictions** (OSM ``type=restriction`` relations with a single *node* as ``via``) are applied by node
  splitting: an incoming edge that is subject to a rule is redirected to a private copy of the junction that only has
  the permitted exits. ``base`` maps every node back to its original junction. Way-via restrictions are not modelled.
* **Traffic signals**: signal nodes closer than ``SIGNAL_CLUSTER_M`` are one junction. An edge that *enters* such a
  zone is flagged once, so a junction with four mapped signal heads is not counted four times.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from src.routing import road_graph as rg
from src.routing.segment_features import _tag
from src.utils.paths import INTERIM_DIR, PROCESSED_DIR

STUDY_BBOX = (77.30, 12.70, 77.95, 13.30)        # min_lon, min_lat, max_lon, max_lat (configs/settings.yaml)
CITY_DIR = PROCESSED_DIR / "road_network" / "bengaluru"
GRAPH_FILE = CITY_DIR / "graph.npz"
WAYS_FILE = CITY_DIR / "ways.parquet"
SIGNALS_FILE = CITY_DIR / "signals.parquet"
RESTRICTIONS_FILE = CITY_DIR / "turn_restrictions.parquet"
POIS_FILE = CITY_DIR / "pois.parquet"
PLACES_FILE = CITY_DIR / "places.parquet"
NAMED_CACHE = INTERIM_DIR / "osm_named_nodes_relations_cache.parquet"
SIGNAL_CLUSTER_M = 50.0
SIGNAL_ZONE_M = 25.0
M_PER_DEG = 111_320.0

AREA_PLACES = {"suburb", "neighbourhood", "quarter", "locality", "village", "hamlet", "town"}
POI_KEYS = ("amenity", "shop", "leisure", "tourism", "office", "railway", "aeroway", "public_transport",
            "building", "historic", "man_made", "landuse", "healthcare")


def _in_bbox(lon: float, lat: float, bbox=STUDY_BBOX) -> bool:
    return bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]


def poi_kind(tags: dict) -> str | None:
    """A short category for a named OSM object, or None when it is not something people search for."""
    place, hw, rail, amen = (tags.get(k) for k in ("place", "highway", "railway", "amenity"))
    if place in AREA_PLACES:
        return "area"
    if place:
        return None if place in ("county", "city", "state", "district") else "place"
    if tags.get("station") == "subway" or rail == "subway_entrance":
        return "metro station"
    if rail in ("station", "halt"):
        return "metro station" if tags.get("subway") == "yes" or "metro" in str(tags.get("network", "")).lower() else "railway station"
    if tags.get("aeroway") in ("aerodrome", "terminal"):
        return "airport"
    if amen == "bus_station":
        return "bus station"
    if hw == "bus_stop" or tags.get("public_transport") in ("platform", "stop_position") and tags.get("bus") == "yes":
        return "bus stop"
    if amen in ("hospital", "university", "college", "school", "police", "fuel", "bank", "restaurant", "cafe", "cinema",
                "pharmacy", "place_of_worship", "library", "marketplace", "charging_station", "fast_food", "clinic"):
        return amen.replace("_", " ")
    if tags.get("shop"):
        return "mall" if tags["shop"] == "mall" else "shop"
    if tags.get("tourism") in ("hotel", "attraction", "museum", "zoo", "viewpoint", "guest_house"):
        return tags["tourism"].replace("_", " ")
    if tags.get("leisure") in ("park", "stadium", "garden", "sports_centre"):
        return tags["leisure"].replace("_", " ")
    if tags.get("office"):
        return "office"
    if amen or tags.get("historic") or tags.get("building") or tags.get("landuse") or tags.get("man_made"):
        return "place"
    return None


def _names(tags: dict) -> tuple[str, str]:
    """(display name, other searchable names)."""
    name = (tags.get("name:en") or tags.get("name") or "").strip()
    others = [tags.get(k) for k in ("name", "alt_name", "short_name", "old_name", "official_name", "loc_name", "brand")]
    alt = sorted({o.strip() for o in others if o and o.strip() and o.strip() != name})
    return name, ";".join(alt)


# ----------------------------------------------------------------------------- PBF extras
def extract_osm_extras(source: Path, out_dir: Path = CITY_DIR, bbox=STUDY_BBOX, log: Callable[[str], None] = print) -> dict:
    """Signals, turn restrictions and named places inside ``bbox``. The PBF is only read."""
    import osmium

    out_dir.mkdir(parents=True, exist_ok=True)
    way_pois: dict[int, tuple[str, str, str]] = {}      # first node id -> (name, alt, kind)
    restrictions: list[tuple[int, str, int, int, int]] = []
    log("scanning ways and relations for place names and turn restrictions ...")
    fp = osmium.FileProcessor(str(source), osmium.osm.WAY | osmium.osm.RELATION).with_filter(
        osmium.filter.KeyFilter("name", "restriction"))
    for obj in fp:
        tags = dict(obj.tags)
        if obj.is_relation():
            rule = tags.get("restriction") or tags.get("restriction:motorcar")
            if tags.get("type") != "restriction" or not rule or "motorcar" in tags.get("except", ""):
                continue
            frm, via, to = [], [], []
            for m in obj.members:
                if m.role == "from" and m.type == "w":
                    frm.append(m.ref)
                elif m.role == "to" and m.type == "w":
                    to.append(m.ref)
                elif m.role == "via":
                    via.append((m.type, m.ref))
            if len(via) == 1 and via[0][0] == "n" and rule.startswith(("no_", "only_")):
                restrictions += [(obj.id, rule, f, via[0][1], t) for f in frm for t in to]
        elif "highway" not in tags and "name" in tags and any(k in tags for k in POI_KEYS) and len(obj.nodes):
            kind = poi_kind(tags)
            name, alt = _names(tags)
            if kind and name:
                way_pois[obj.nodes[0].ref] = (name, alt, kind)

    signals, pois = [], []
    log(f"found {len(restrictions):,} turn rules (India); scanning nodes for signals and places ...")
    fp = osmium.FileProcessor(str(source), osmium.osm.NODE).with_filter(
        osmium.filter.KeyFilter("name", "highway", "crossing"))
    for n in fp:
        if not n.location.valid():
            continue
        lon, lat = n.location.lon, n.location.lat
        if not _in_bbox(lon, lat, bbox):
            continue
        tags = dict(n.tags)
        if tags.get("highway") == "traffic_signals" or tags.get("crossing") == "traffic_signals":
            signals.append((n.id, lon, lat))
        if "name" in tags:
            kind = poi_kind(tags)
            name, alt = _names(tags)
            if kind and name:
                pois.append((name, alt, kind, lon, lat))

    log(f"locating {len(way_pois):,} named areas/buildings ...")
    if way_pois:
        fp = osmium.FileProcessor(str(source), osmium.osm.NODE).with_filter(osmium.filter.IdFilter(way_pois.keys()))
        for n in fp:
            if n.location.valid() and _in_bbox(n.location.lon, n.location.lat, bbox):
                name, alt, kind = way_pois[n.id]
                pois.append((name, alt, kind, n.location.lon, n.location.lat))

    pd.DataFrame(signals, columns=["node_id", "lon", "lat"]).to_parquet(out_dir / SIGNALS_FILE.name, index=False)
    pd.DataFrame(restrictions, columns=["relation_id", "rule", "from_way", "via_node", "to_way"]).to_parquet(
        out_dir / RESTRICTIONS_FILE.name, index=False)
    pd.DataFrame(pois, columns=["name", "alt", "kind", "lon", "lat"]).to_parquet(out_dir / POIS_FILE.name, index=False)
    log(f"extras: {len(signals):,} signal nodes, {len(pois):,} named places in the study area")
    return {"signals": len(signals), "restrictions": len(restrictions), "pois": len(pois)}


# ----------------------------------------------------------------------------- turn restrictions / signals
def apply_turn_restrictions(u: np.ndarray, v: np.ndarray, way_id: np.ndarray, node_ids: np.ndarray,
                            rules: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Node splitting. ``u``/``v`` are node *indices* into ``node_ids``; ``way_id`` is the OSM way id per edge.

    Returns (u, v, source_edge, base, n_applied): the new edge arrays, for every new edge the original edge row it
    copies, and for every node its original node index.
    """
    n_nodes = len(node_ids)
    idx = pd.Series(np.arange(n_nodes), index=node_ids)
    v_new = v.copy()
    base = list(range(n_nodes))
    copies: list[tuple[int, list[int]]] = []
    applied = 0
    if len(rules):
        rules = rules[rules["via_node"].isin(idx.index)]
    if len(rules):
        via = idx.loc[rules["via_node"]].to_numpy()
        interesting = set(via.tolist())
        out_of: dict[int, list[int]] = {}
        into: dict[int, list[int]] = {}
        for e in np.flatnonzero(np.isin(u, list(interesting))):
            out_of.setdefault(int(u[e]), []).append(int(e))
        for e in np.flatnonzero(np.isin(v, list(interesting))):
            into.setdefault(int(v[e]), []).append(int(e))
        by_incoming: dict[int, set[int]] = {}          # incoming edge -> permitted exits
        for node, rule, frm, to in zip(via, rules["rule"], rules["from_way"], rules["to_way"]):
            node = int(node)
            exits = out_of.get(node, [])
            for e in into.get(node, []):
                if way_id[e] != frm:
                    continue
                if frm == to:                           # U-turn rules: the exit that goes straight back
                    target = {x for x in exits if way_id[x] == to and base[v[x]] == u[e]}
                    if rule.startswith("only_"):        # "only straight on" along the same way
                        target = {x for x in exits if way_id[x] == to and v[x] != u[e]}
                else:
                    target = {x for x in exits if way_id[x] == to}
                if not target:
                    continue
                allowed = by_incoming.get(e, set(exits))
                new = allowed & target if rule.startswith("only_") else allowed - target
                if new and new != set(exits):           # never create a dead end out of a mapping error
                    by_incoming[e] = new
                    applied += 1
        for e, allowed in by_incoming.items():
            clone = len(base)
            base.append(int(v[e]))
            v_new[e] = clone
            copies.append((clone, sorted(allowed)))
    extra_u = np.array([c for c, ex in copies for _ in ex], dtype="int64")
    extra_src = np.array([x for _, ex in copies for x in ex], dtype="int64")
    src = np.concatenate([np.arange(len(u)), extra_src]).astype("int64")
    u_all = np.concatenate([u, extra_u]).astype("int64")
    v_all = np.concatenate([v_new, v_new[extra_src]]).astype("int64")
    return u_all, v_all, src, np.array(base, dtype="int64"), applied


def signal_zones(node_lon: np.ndarray, node_lat: np.ndarray, sig_lon: np.ndarray, sig_lat: np.ndarray) -> np.ndarray:
    """Junction id of the signal zone each node belongs to, or -1."""
    zone = np.full(len(node_lon), -1, dtype="int32")
    if len(sig_lon) == 0 or len(node_lon) == 0:
        return zone
    k = M_PER_DEG * np.cos(np.radians(float(np.mean(node_lat))))
    sxy = np.column_stack([sig_lon * k, sig_lat * M_PER_DEG])
    tree = cKDTree(sxy)
    pairs = tree.query_pairs(SIGNAL_CLUSTER_M, output_type="ndarray")
    m = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(sxy), len(sxy)))
    cluster = connected_components(m, directed=False)[1]
    d, j = tree.query(np.column_stack([node_lon * k, node_lat * M_PER_DEG]), distance_upper_bound=SIGNAL_ZONE_M)
    near = np.isfinite(d)
    zone[near] = cluster[j[near]]
    return zone


# ----------------------------------------------------------------------------- graph build
def build_city_graph(ways: pd.DataFrame | None = None, out_dir: Path = CITY_DIR, bbox=STUDY_BBOX) -> dict:
    if ways is None:
        ways = rg.load_osm_ways(bbox=bbox)
    banned = ways["tags"].map(lambda t: any(str(_tag(t, k)).lower() in ("no", "private")
                                            for k in ("motor_vehicle", "motorcar", "vehicle")))
    ways = ways[~banned].reset_index(drop=True)
    g = rg.build_road_graph(ways)
    e = g.edges
    if len(e) == 0:
        raise FileNotFoundError("no drivable roads in the study area")

    idx = pd.Series(np.arange(g.n_nodes), index=g.node_ids)
    u = idx.loc[e["u"]].to_numpy()
    v = idx.loc[e["v"]].to_numpy()
    way_id = e["osm_way_id"].to_numpy()

    # one row per way used by the graph
    first = e.drop_duplicates("osm_way_id")
    meta = ways.drop_duplicates("osm_way_id").set_index("osm_way_id")
    wt = pd.DataFrame({"osm_way_id": first["osm_way_id"].to_numpy(), "highway": first["highway"].to_numpy(),
                       "maxspeed_kmh": first["maxspeed_kmh"].to_numpy()})
    tags = meta.loc[wt["osm_way_id"], "tags"]
    raw_name = meta.loc[wt["osm_way_id"], "name"] if "name" in meta else pd.Series([None] * len(wt))
    wt["name"] = [str(_tag(t, "name:en") or _tag(t, "name") or (n if isinstance(n, str) else "") or "")
                  for t, n in zip(tags, raw_name)]
    wt["ref"] = [str(_tag(t, "ref") or "") for t in tags]
    wt["roundabout"] = [str(_tag(t, "junction") or "") in ("roundabout", "circular") for t in tags]
    way_index = pd.Series(np.arange(len(wt)), index=wt["osm_way_id"].to_numpy())
    eway = way_index.loc[way_id].to_numpy()
    mid = pd.DataFrame({"w": eway, "lon": (g.lon[u] + g.lon[v]) / 2, "lat": (g.lat[u] + g.lat[v]) / 2,
                        "len": e["length_m"].to_numpy()})
    grp = mid.assign(x=mid["lon"] * mid["len"], y=mid["lat"] * mid["len"]).groupby("w")[["x", "y", "len", "lon", "lat"]]
    s, m = grp.sum(), grp.mean()
    ok = s["len"] > 0
    wt["lon"] = np.where(ok, s["x"] / s["len"].where(ok, 1), m["lon"])
    wt["lat"] = np.where(ok, s["y"] / s["len"].where(ok, 1), m["lat"])
    wt["length_m"] = mid.drop_duplicates(["w", "lon", "lat"]).groupby("w")["len"].sum().reindex(range(len(wt))).to_numpy()

    sig = pd.read_parquet(out_dir / SIGNALS_FILE.name) if (out_dir / SIGNALS_FILE.name).is_file() else pd.DataFrame(
        columns=["node_id", "lon", "lat"])
    rules = pd.read_parquet(out_dir / RESTRICTIONS_FILE.name) if (out_dir / RESTRICTIONS_FILE.name).is_file() else pd.DataFrame(
        columns=["relation_id", "rule", "from_way", "via_node", "to_way"])
    u2, v2, src, base, applied = apply_turn_restrictions(u, v, way_id, g.node_ids, rules)
    lon, lat = g.lon[base], g.lat[base]
    zone = signal_zones(lon, lat, sig["lon"].to_numpy(dtype="float64"), sig["lat"].to_numpy(dtype="float64"))

    m_ = coo_matrix((np.ones(len(u2), dtype="int8"), (u2, v2)), shape=(len(base), len(base)))
    scc = connected_components(m_, directed=True, connection="strong")[1]
    main = scc == np.bincount(scc).argmax()

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / GRAPH_FILE.name, lon=lon, lat=lat, base=base.astype("int32"), n_original=np.int64(g.n_nodes),
             u=u2.astype("int32"), v=v2.astype("int32"), length=e["length_m"].to_numpy()[src].astype("float32"),
             way=eway[src].astype("int32"), zone=zone, main=main, original_edge=(np.arange(len(src)) < len(u)))
    wt.to_parquet(out_dir / WAYS_FILE.name, index=False)
    build_places(wt, out_dir, bbox)
    return {"nodes": int(g.n_nodes), "edges": int(len(u2)), "ways": int(len(wt)),
            "signal_nodes": int(len(sig)), "turn_restrictions_applied": int(applied),
            "main_component_share": float(main.mean())}


def build_places(wt: pd.DataFrame, out_dir: Path = CITY_DIR, bbox=STUDY_BBOX) -> pd.DataFrame:
    """Search index: named places (extras scan + earlier named-node cache) and named roads."""
    frames = []
    if (out_dir / POIS_FILE.name).is_file():
        frames.append(pd.read_parquet(out_dir / POIS_FILE.name))
    elif NAMED_CACHE.is_file():                     # fallback when the PBF extras were not extracted
        n = pd.read_parquet(NAMED_CACHE)
        n = n[n["lon"].between(bbox[0], bbox[2]) & n["lat"].between(bbox[1], bbox[3])]
        kinds = [poi_kind({"place": p, "highway": h}) or "place" for p, h in zip(n["place"].fillna(""), n["highway"].fillna(""))]
        frames.append(pd.DataFrame({"name": n["name"], "alt": "", "kind": kinds, "lon": n["lon"], "lat": n["lat"]}))
    roads = wt[wt["name"].ne("")].sort_values("length_m", ascending=False).copy()
    roads["cell"] = list(zip((roads["lon"] / 0.03).round(), (roads["lat"] / 0.03).round()))
    roads = roads.drop_duplicates(["name", "cell"])
    frames.append(pd.DataFrame({"name": roads["name"], "alt": roads["ref"], "kind": "road",
                                "lon": roads["lon"], "lat": roads["lat"]}))
    places = pd.concat(frames, ignore_index=True)
    places = places[places["name"].fillna("").str.strip().ne("")]
    places = places.assign(_k=places["name"].str.lower().str.strip(), _x=places["lon"].round(3), _y=places["lat"].round(3))
    places = places.drop_duplicates(["_k", "_x", "_y"]).drop(columns=["_k", "_x", "_y"]).reset_index(drop=True)
    places.to_parquet(out_dir / PLACES_FILE.name, index=False)
    return places
