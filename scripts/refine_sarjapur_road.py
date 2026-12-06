"""Narrow the 'Sarjapur Road' mapping to the continuous Koramangala section.

Run after scripts/map_traffic_roads_to_osm.py (which maps the whole road, ~104 ways, Madiwala to Sarjapur town).
Read-only on data/raw and on the extracted OSM parquet. Writes derived files only:
  data/interim/traffic_osm_sarjapur_road_section.csv   every one of the mapped ways, kept or excluded, with the reason
  data/interim/traffic_osm_road_mapping.csv            the Sarjapur Road way rows get the kept ids (everything else unchanged)

Method (all from OSM data already on disk):
 1. Take every way named 'Sarjapur Road' or 'Sarjapura Road' in the study box (the first mapping pass held 104 of them).
 2. Group them into connected pieces by shared OSM node ids.
 3. Koramangala zone = convex hull of the OSM place nodes 'Koramangala' (suburb) and 'Koramangala 1st..8th Block',
    buffered by ZONE_BUFFER_M (block nodes are block centres, so the zone must reach their edges).
 4. Keep the highest-class connected piece that runs through the zone, restricted to the ways touching the zone.
    Parallel lower-class lanes that are not connected to it, and stretches outside the zone, are excluded.
 5. Check the kept set: one connected piece, and its open ends (where it meets other roads) are reported.
"""
import collections
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from shapely import wkb
from shapely.affinity import scale
from shapely.geometry import MultiPoint
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
MAPPING = ROOT / "data/interim/traffic_osm_road_mapping.csv"
CACHE = ROOT / "data/interim/osm_named_nodes_relations_cache.parquet"
PARQUET = sorted(glob.glob(str(ROOT / "data/interim/road_network/osm_highways/*.parquet")))
OUT = ROOT / "data/interim/traffic_osm_sarjapur_road_section.csv"
ROAD, ZONE_BUFFER_M = "Sarjapur Road", 500.0
MAIN_CLASSES = {"primary", "primary_link", "trunk", "trunk_link"}
MARK = "KORAMANGALA SECTION:"
sc = lambda g: scale(g, 105000.0, 111000.0, origin=(0, 0))  # lon/lat degrees -> approx metres at 13N


def main() -> int:
    mp = pd.read_csv(MAPPING, dtype=str, keep_default_na=False)
    m = (mp.traffic_road_name == ROAD) & (mp.osm_feature_type == "way")
    # Always start from every way named Sarjapur/Sarjapura Road in the study box, so reruns give the same result
    # (the first mapping pass held 104 of these: it had already dropped ways more than 3 km from Koramangala).
    ids = None

    want = pa.array(ids, pa.int64()) if ids else None
    rows = []
    for f in PARQUET:
        t = pq.read_table(f, columns=["osm_way_id", "highway", "name", "oneway", "tags", "node_refs", "geometry", "bbox"])
        x0, y0 = pc.struct_field(t["bbox"], "xmin"), pc.struct_field(t["bbox"], "ymin")
        inbox = pc.and_(pc.and_(pc.greater_equal(x0, 77.3), pc.less_equal(x0, 77.95)),
                        pc.and_(pc.greater_equal(y0, 12.7), pc.less_equal(y0, 13.3)))
        if want is not None:
            sel = pc.is_in(t["osm_way_id"], value_set=want)
        else:
            sel = pc.match_substring_regex(pc.utf8_lower(pc.fill_null(t["name"], "")), r"^sarjapura? road$")
        rows += t.filter(pc.and_(sel, inbox)).to_pylist()
    ways = {r["osm_way_id"]: r for r in rows}
    ids = sorted(ways)
    geo = {i: wkb.loads(ways[i]["geometry"]) for i in ids}

    # ---- connected pieces by shared node ids
    par = {}

    def find(a):
        while par.setdefault(a, a) != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for i in ids:
        r = ways[i]["node_refs"]
        for n in r[1:]:
            par[find(n)] = find(r[0])
    piece = {i: find(ways[i]["node_refs"][0]) for i in ids}

    # ---- Koramangala zone from OSM place nodes
    nr = pd.read_parquet(CACHE)
    k = nr[(nr.kind == "node") & nr.place.isin(["suburb", "neighbourhood"]) & nr.name.fillna("").str.match(r"^Koramangala( \d+(st|nd|rd|th) Block)?$")
           & nr.lon.between(77.5, 77.7)]
    zone = sc(MultiPoint(list(zip(k.lon, k.lat)))).convex_hull.buffer(ZONE_BUFFER_M)
    in_zone = {i: bool(sc(geo[i]).intersects(zone)) for i in ids}

    # ---- choose the piece: main-class ways, in the zone; the piece holding most zone length
    zone_len = collections.Counter()
    for i in ids:
        if in_zone[i] and ways[i]["highway"] in MAIN_CLASSES:
            zone_len[piece[i]] += sc(geo[i]).length
    main_piece = zone_len.most_common(1)[0][0]
    keep = [i for i in ids if piece[i] == main_piece and in_zone[i] and ways[i]["highway"] in MAIN_CLASSES]

    # ---- check the kept set
    par2 = {}

    def find2(a):
        while par2.setdefault(a, a) != a:
            par2[a] = par2[par2[a]]
            a = par2[a]
        return a

    for i in keep:
        r = ways[i]["node_refs"]
        for n in r[1:]:
            par2[find2(n)] = find2(r[0])
    n_pieces = len({find2(ways[i]["node_refs"][0]) for i in keep})
    ends = collections.Counter(n for i in keep for n in (ways[i]["node_refs"][0], ways[i]["node_refs"][-1]))
    open_nodes = {n for n, c in ends.items() if c == 1}
    # what the open ends connect to (other OSM ways touching those nodes)
    touch = collections.defaultdict(set)
    for f in PARQUET:
        t = pq.read_table(f, columns=["osm_way_id", "highway", "name", "node_refs", "bbox"])
        x0, y0 = pc.struct_field(t["bbox"], "xmin"), pc.struct_field(t["bbox"], "ymin")
        t = t.filter(pc.and_(pc.and_(pc.greater_equal(x0, 77.60), pc.less_equal(x0, 77.66)),
                             pc.and_(pc.greater_equal(y0, 12.91), pc.less_equal(y0, 12.94))))
        for r in t.to_pylist():
            if r["osm_way_id"] in keep:
                continue
            for n in set(r["node_refs"]) & open_nodes:
                touch[n].add(f"{r['name'] or '(unnamed)'} [{r['highway']}]")

    def reason(i):
        r = ways[i]
        if i in keep:
            return "kept: main-class carriageway of the connected Sarjapur Road chain inside the Koramangala zone"
        if piece[i] != main_piece:
            return f"excluded: not connected to the main chain ({r['highway']}, {round(sc(geo[i]).distance(unary_union([sc(geo[j]) for j in keep])))} m from it)"
        if not in_zone[i]:
            return "excluded: connected to the chain but outside the Koramangala zone"
        return "excluded: lower-class way inside the zone"

    out = pd.DataFrame([{"osm_way_id": i, "name": ways[i]["name"], "highway": ways[i]["highway"], "oneway": ways[i]["oneway"],
                         "length_m": round(float(sc(geo[i]).length), 1), "centroid_lon": round(geo[i].centroid.x, 5),
                         "centroid_lat": round(geo[i].centroid.y, 5), "in_koramangala_zone": in_zone[i],
                         "connected_piece": piece[i] == main_piece, "kept": i in keep, "reason": reason(i)} for i in ids]).sort_values("centroid_lon")
    out.to_csv(OUT, index=False)
    kk = out[out.kept]
    lat0, lat1, lon0, lon1 = kk.centroid_lat.min(), kk.centroid_lat.max(), kk.centroid_lon.min(), kk.centroid_lon.max()
    print(out.groupby(["kept", "reason"]).agg(ways=("osm_way_id", "size"), lon0=("centroid_lon", "min"), lon1=("centroid_lon", "max")).to_string())
    print(f"kept {len(keep)} of {len(ids)}; pieces in kept set: {n_pieces}; open ends: {sorted(open_nodes)}")
    for n in sorted(open_nodes):
        print("  open end", n, "meets:", sorted(touch[n]) or "nothing else (dead end / data edge)")
    # zone-size sensitivity (reported, not used)
    sens = {}
    for b in (300.0, 500.0, 800.0):
        z = sc(MultiPoint(list(zip(k.lon, k.lat)))).convex_hull.buffer(b)
        sens[int(b)] = sum(1 for i in ids if piece[i] == main_piece and ways[i]["highway"] in MAIN_CLASSES and sc(geo[i]).intersects(z))
    print("ways kept for a zone buffer of 300/500/800 m:", sens)
    if n_pieces != 1:
        print("CHECK FAILED: kept ways are not one connected chain; mapping not updated")
        return 1

    summary = (f"{MARK} kept {len(keep)} of the {len(ids)} ways named Sarjapur/Sarjapura Road in the study box: the main-class (primary) carriageways of the one connected chain that "
               f"runs through Koramangala (lon {lon0:.4f}-{lon1:.4f}, lat {lat0:.4f}-{lat1:.4f}, ~{kk.length_m.sum() / 2 / 1000:.1f} km per direction; zone = "
               f"hull of the 'Koramangala' and block 1-8 OSM place nodes + {ZONE_BUFFER_M:g} m; 300/500/800 m would keep {sens[300]}/{sens[500]}/{sens[800]}). "
               f"Excluded: {int((~out.connected_piece).sum())} way(s) in other, unconnected pieces (incl. {int(((~out.connected_piece) & out.in_koramangala_zone).sum())} parallel "
               f"service lanes inside the zone) and {int((out.connected_piece & ~out.kept).sum())} way(s) of the connected road outside the zone.")
    mp2 = mp.copy()
    # rebuild the two Sarjapur way rows (exact name / spelling variant) from the kept ways
    base = mp2[m].iloc[0].to_dict()
    new_rows = []
    for basis in ("exact_name", "name_spelling_variant"):
        sub = [i for i in keep if (ways[i]["name"] or "").strip().lower() == ROAD.lower()] if basis == "exact_name" else \
              [i for i in keep if (ways[i]["name"] or "").strip().lower() != ROAD.lower()]
        if not sub:
            continue
        gs = [geo[i] for i in sub]
        row = dict(base, match_basis=basis, matching_osm_name="; ".join(sorted({ways[i]["name"] for i in sub})),
                   osm_ids=";".join(map(str, sorted(sub))), osm_feature_count=str(len(sub)), match_status="MATCHED",
                   osm_tags=";".join(sorted({ways[i]["highway"] for i in sub})),
                   centroid_lon=str(round(float(np.mean([g.centroid.x for g in gs])), 5)),
                   centroid_lat=str(round(float(np.mean([g.centroid.y for g in gs])), 5)),
                   notes=("Exact name match; belongs to the same Koramangala chain as the Sarjapura Road row (section summary is on that row)."
                          if basis == "exact_name" else
                          "Name matches after normalising a transliteration variant (Sarjapura/Sarjapur). " + summary))
        new_rows.append(row)
    first = mp2.index[m][0]
    mp2 = pd.concat([mp2.loc[:first - 1], pd.DataFrame(new_rows), mp2.loc[mp2.index[m][-1] + 1:]], ignore_index=True)[mp.columns]
    mp2.to_csv(MAPPING, index=False, encoding="utf-8")
    print("mapping updated:", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
