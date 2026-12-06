"""Choose query points for the live-traffic API from the traffic-to-OSM mapping.

One point per mapped traffic location, each lying on a real OSM road geometry:
- road locations (matched ways): the midpoint of the longest main-class way (>= MIN_WAY_M) closest to the
  traffic area's OSM place node (falls back to the longest way);
- junction / circle locations (matched nodes): the junction position (signals if present, else the median of
  the named nodes) projected onto the best OSM road within NEAR_M (highest road class, then nearest);
- locality-only matches (a place node, no road) are skipped: there is no road geometry to query.

Read-only on the mapping CSV, the extracted OSM parquet and the OSM node cache. Never touches data/raw.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from shapely import wkb
from shapely.geometry import Point

from src.utils.paths import INTERIM_DIR

MAPPING = INTERIM_DIR / "traffic_osm_road_mapping.csv"
NODE_CACHE = INTERIM_DIR / "osm_named_nodes_relations_cache.parquet"
PARQUET_GLOB = str(INTERIM_DIR / "road_network" / "osm_highways" / "*.parquet")
M_PER_DEG = np.array([105000.0, 111000.0])   # lon, lat at ~13N
NEAR_M = 150.0
MIN_WAY_M = 150.0
CLASS_RANK = {"motorway": 0, "trunk": 1, "primary": 2, "secondary": 3, "tertiary": 4}
MAIN_CLASSES = ("motorway", "trunk", "primary", "secondary")
NOT_ROAD_NODE_TAGS = {"bus_stop", "quarter", "suburb", "neighbourhood", "stop", "station"}
COLUMNS = ["location", "area", "kind", "mapping_status", "osm_way_id", "osm_name", "highway", "lat", "lon", "note"]


def _m(g):
    from shapely.affinity import scale
    return scale(g, M_PER_DEG[0], M_PER_DEG[1], origin=(0, 0))


def _loose(name: object) -> str:
    """Tolerant name key for matching place names across OSM spellings (Yeshwanthpur / Yeswanthpur)."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum() and ch != "h")


def _area_anchor(nr: pd.DataFrame, area: str):
    key = _loose(area)
    p = nr[(nr.kind == "node") & (nr.place != "")]
    names = p["all_names"] if "all_names" in p.columns else p["name"].map(lambda n: [n])
    p = p[[any(_loose(n) == key for n in ns) for ns in names]]
    if p.empty:
        return None
    rank = {"suburb": 0, "town": 1, "city": 1}
    return p.assign(r=p.place.map(lambda x: rank.get(x, 9))).sort_values("r").iloc[0]


def select_points(mapping: pd.DataFrame, nodes: pd.DataFrame, ways: dict[int, dict], near_ways: list[dict],
                  max_points: int = 20) -> pd.DataFrame:
    """Pure selection logic (no file access) so it can be unit-tested.

    ``ways``: {osm_way_id: {"highway", "name", "geom"}} for the matched road ways;
    ``near_ways``: candidate ways around junctions, same shape plus "id".
    """
    nodes_i = nodes.set_index("id") if "id" in nodes.columns else nodes
    out: list[dict] = []
    for road, g in mapping.groupby("traffic_road_name", sort=True):
        area = g.traffic_area.iloc[0]
        wrows = g[(g.osm_feature_type == "way") & (g.match_status == "MATCHED")]
        better = wrows[wrows.match_basis.isin(["exact_name", "name_spelling_variant"])]
        wrows = better if len(better) else wrows
        nrows = g[g.osm_feature_type == "node"]
        status = "MATCHED" if (g.match_status == "MATCHED").any() else g.match_status.iloc[0]
        if len(wrows):
            ids = [int(i) for s in wrows.osm_ids for i in s.split(";") if i]
            cand = [(i, ways[i]) for i in ids if i in ways and ways[i]["highway"] in MAIN_CLASSES]
            cand = [(i, w) for i, w in cand if _m(w["geom"]).length >= MIN_WAY_M] or cand
            if not cand:
                continue
            anchor = _area_anchor(nodes, area)
            if anchor is not None:
                a = np.array([anchor.lon, anchor.lat]) * M_PER_DEG
                key = lambda iw: float(_m(iw[1]["geom"]).distance(Point(*a)))
                i, w = min(cand, key=key)
            else:
                i, w = max(cand, key=lambda iw: _m(iw[1]["geom"]).length)
            p = w["geom"].interpolate(0.5, normalized=True)
            out.append(dict(location=road, area=area, kind="road", mapping_status=status, osm_way_id=i, osm_name=w["name"],
                            highway=w["highway"], lat=round(p.y, 6), lon=round(p.x, 6),
                            note="midpoint of the matched way nearest the area's OSM place node"))
        elif len(nrows):
            nid = [int(i) for s in nrows.osm_ids for i in s.split(";") if i]
            nn = nodes_i.loc[[i for i in nid if i in nodes_i.index]]
            exact_ids = [int(i) for s in nrows[nrows.match_basis == "exact_name"].osm_ids for i in s.split(";") if i]
            ex = nodes_i.loc[[i for i in exact_ids if i in nodes_i.index]]
            if len(ex) and (ex.place != "").all():
                continue  # the traffic name is a locality: no road to query
            sig = nn[nn.highway == "traffic_signals"]
            use = sig if len(sig) else nn
            pos = np.array([use.lon.median(), use.lat.median()]) * M_PER_DEG
            best = None
            for w in near_ways:
                if w["highway"] not in CLASS_RANK:
                    continue
                d = float(_m(w["geom"]).distance(Point(*pos)))
                if d <= NEAR_M and (best is None or (CLASS_RANK[w["highway"]], d) < (CLASS_RANK[best[1]["highway"]], best[0])):
                    best = (d, w)
            if best is None:
                continue
            d, w = best
            line = _m(w["geom"])
            q = line.interpolate(line.project(Point(*pos)))
            out.append(dict(location=road, area=area, kind="junction", mapping_status=status, osm_way_id=w["id"], osm_name=w["name"],
                            highway=w["highway"], lat=round(q.y / M_PER_DEG[1], 6), lon=round(q.x / M_PER_DEG[0], 6),
                            note=f"junction position projected onto the best nearby road ({d:.0f} m away)"))
    df = pd.DataFrame(out, columns=COLUMNS)
    return df.head(max_points).reset_index(drop=True)


def load_points(max_points: int = 20, mapping_csv: Path = MAPPING) -> pd.DataFrame:
    """Read the mapping + OSM geometry from disk and return the query points."""
    mp = pd.read_csv(mapping_csv, dtype=str, keep_default_na=False)
    nr = pd.read_parquet(NODE_CACHE)
    nodes = nr[nr.kind == "node"]
    road_ids = {int(i) for s in mp[(mp.osm_feature_type == "way") & (mp.match_status == "MATCHED")].osm_ids for i in s.split(";") if i}

    # junction positions (to find nearby ways in one pass)
    jpos = []
    for _, g in mp[mp.osm_feature_type == "node"].groupby("traffic_road_name"):
        ids = [int(i) for s in g.osm_ids for i in s.split(";") if i]
        nn = nodes[nodes.id.isin(ids)]
        if len(nn):
            sig = nn[nn.highway == "traffic_signals"]
            u = sig if len(sig) else nn
            jpos.append((float(u.lon.median()), float(u.lat.median())))
    boxes = [(x - 0.0025, y - 0.0025, x + 0.0025, y + 0.0025) for x, y in jpos]

    want = pa.array(sorted(road_ids), pa.int64())
    ways: dict[int, dict] = {}
    near: dict[int, dict] = {}
    for f in sorted(glob.glob(PARQUET_GLOB)):
        t = pq.read_table(f, columns=["osm_way_id", "highway", "name", "bbox", "geometry"])
        m = pc.is_in(t["osm_way_id"], value_set=want)
        x0, y0 = pc.struct_field(t["bbox"], "xmin"), pc.struct_field(t["bbox"], "ymin")
        x1, y1 = pc.struct_field(t["bbox"], "xmax"), pc.struct_field(t["bbox"], "ymax")
        cls = pc.is_in(t["highway"], value_set=pa.array(list(CLASS_RANK)))
        for b in boxes:
            hit = pc.and_(pc.and_(pc.less_equal(x0, b[2]), pc.greater_equal(x1, b[0])),
                          pc.and_(pc.less_equal(y0, b[3]), pc.greater_equal(y1, b[1])))
            m = pc.or_(m, pc.and_(hit, cls))
        for r in t.filter(m).to_pylist():
            if r["geometry"] is None:
                continue
            rec = {"id": r["osm_way_id"], "highway": r["highway"] or "", "name": r["name"] or "", "geom": wkb.loads(r["geometry"])}
            if r["osm_way_id"] in road_ids:
                ways[r["osm_way_id"]] = rec
            near[r["osm_way_id"]] = rec
    return select_points(mp, nodes, ways, list(near.values()), max_points=max_points)
