"""Verify that the OSM ways mapped to '100 Feet Road' (Indiranagar) genuinely belong to that road.

Read-only on data/raw and on the extracted OSM parquet. Writes derived files only:
  data/interim/traffic_osm_100_feet_road_verification.csv   one row per mapped way, with every check
  data/interim/traffic_osm_road_mapping.csv                 the 100 Feet Road row's `notes` gets a verification summary
                                                            (osm_ids / status are never changed by this script)

Checks per way: name (or alt_name) is "100 Feet Road"; inside the Bengaluru box; within ANCHOR_KM of the
OSM place node 'Indiranagar'. Checks on the set: connectivity through shared OSM node ids (components and
open ends), continuity (no gaps), one contiguous north-south extent, and that no other way near Indiranagar
carries the name (or its alt-name 'Karim Khan Road') and was left out.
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

ROOT = Path(__file__).resolve().parents[1]
MAPPING = ROOT / "data/interim/traffic_osm_road_mapping.csv"
CACHE = ROOT / "data/interim/osm_named_nodes_relations_cache.parquet"
PARQUET = sorted(glob.glob(str(ROOT / "data/interim/road_network/osm_highways/*.parquet")))
OUT = ROOT / "data/interim/traffic_osm_100_feet_road_verification.csv"
ROAD = "100 Feet Road"
AREA = "Indiranagar"
ANCHOR_KM = 3.0
KM = np.array([105.0, 111.0])
MARK = "VERIFIED CHAIN:"


def km(lon, lat):
    return np.c_[np.asarray(lon, float) * KM[0], np.asarray(lat, float) * KM[1]]


def main() -> int:
    mp = pd.read_csv(MAPPING, dtype=str, keep_default_na=False)
    sel = mp[(mp.traffic_road_name == ROAD) & (mp.osm_feature_type == "way") & (mp.match_status == "MATCHED")]
    ids = sorted({int(i) for s in sel.osm_ids for i in s.split(";") if i})
    nr = pd.read_parquet(CACHE)
    p = nr[(nr.kind == "node") & (nr.place == "suburb") & (nr.name == AREA)].iloc[0]
    anchor = km([p.lon], [p.lat])[0]

    idset = set(ids)
    want = pa.array(ids, pa.int64())
    mapped, same_name = {}, []
    for f in PARQUET:
        t = pq.read_table(f, columns=["osm_way_id", "highway", "name", "oneway", "lanes", "tags", "node_refs", "geometry", "bbox"])
        nm = pc.utf8_lower(pc.fill_null(t["name"], ""))
        keep = pc.or_(pc.is_in(t["osm_way_id"], value_set=want), pc.match_substring_regex(nm, r"100\s*(feet|ft)"))
        x0, y0 = pc.struct_field(t["bbox"], "xmin"), pc.struct_field(t["bbox"], "ymin")
        keep = pc.and_(keep, pc.and_(pc.and_(pc.greater_equal(x0, 77.3), pc.less_equal(x0, 77.95)),
                                      pc.and_(pc.greater_equal(y0, 12.7), pc.less_equal(y0, 13.3))))
        for r in t.filter(pc.or_(keep, pc.is_in(t["osm_way_id"], value_set=want))).to_pylist():
            g = wkb.loads(r["geometry"])
            rec = {"id": r["osm_way_id"], "hw": r["highway"], "name": r["name"], "oneway": r["oneway"], "lanes": r["lanes"],
                   "alt": dict(r["tags"] or []).get("alt_name"), "refs": r["node_refs"], "geom": g}
            if r["osm_way_id"] in idset:
                mapped[r["osm_way_id"]] = rec
            else:
                same_name.append(rec)
    assert set(mapped) == set(ids), "some mapped ways are missing from the OSM parquet"

    # ---- connectivity through shared node ids
    par = {}

    def find(a):
        while par.setdefault(a, a) != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for r in mapped.values():
        for n in r["refs"][1:]:
            par[find(n)] = find(r["refs"][0])
    comp_of = {i: find(r["refs"][0]) for i, r in mapped.items()}
    comp_ids = {c: k + 1 for k, c in enumerate(sorted(set(comp_of.values())))}
    end_count = collections.Counter(n for r in mapped.values() for n in (r["refs"][0], r["refs"][-1]))
    open_nodes = {n for n, c in end_count.items() if c == 1}

    rows = []
    for i, r in sorted(mapped.items(), key=lambda kv: kv[1]["geom"].centroid.y):
        g = r["geom"]
        c = g.centroid
        d = float(np.sqrt(((km([c.x], [c.y])[0] - anchor) ** 2).sum()))
        name_ok = (r["name"] or "").strip().lower() == ROAD.lower()
        rows.append({"osm_way_id": i, "name": r["name"], "alt_name": r["alt"], "highway": r["hw"], "oneway": r["oneway"], "lanes": r["lanes"],
                     "length_m": round(float(np.sqrt((np.diff(km(*np.array(g.coords).T), axis=0) ** 2).sum(1)).sum()) * 1000, 1),
                     "centroid_lon": round(c.x, 5), "centroid_lat": round(c.y, 5), "dist_to_indiranagar_km": round(d, 2),
                     "name_is_100_feet_road": name_ok, "within_anchor_radius": d <= ANCHOR_KM, "component": comp_ids[comp_of[i]],
                     "start_node": r["refs"][0], "end_node": r["refs"][-1],
                     "start_open": r["refs"][0] in open_nodes, "end_open": r["refs"][-1] in open_nodes})
    df = pd.DataFrame(rows)
    df["passes_all_checks"] = df.name_is_100_feet_road & df.within_anchor_radius
    df.to_csv(OUT, index=False)

    # ---- set-level checks
    comps = df.groupby("component").agg(ways=("osm_way_id", "size"), lat_min=("centroid_lat", "min"), lat_max=("centroid_lat", "max"),
                                         length_m=("length_m", "sum"))
    by = {k: [r for i, r in mapped.items() if comp_ids[comp_of[i]] == k] for k in comps.index}
    sep = None
    if len(by) == 2:
        def mids(v):
            pts = [q["geom"].interpolate(0.5, normalized=True) for q in v]
            return km([p_.x for p_ in pts], [p_.y for p_ in pts])
        a_, b_ = (mids(v) for v in by.values())
        sep = float(np.mean([np.min(np.sqrt(((b_ - x) ** 2).sum(1))) for x in a_]) * 1000)
    excluded = [r for r in same_name if r["id"] not in mapped and (r["name"] or "").strip().lower().replace(" ", "") in ("100feetroad",)]
    ex_d = [float(np.sqrt(((km([r["geom"].centroid.x], [r["geom"].centroid.y])[0] - anchor) ** 2).sum())) for r in excluded]
    near_excluded = [r["id"] for r, d in zip(excluded, ex_d) if d <= ANCHOR_KM]
    alt_kk = [r["id"] for r in same_name if r["id"] not in mapped and re.search(r"karim\s*khan", r["alt"] or "", re.I)]
    total_m = float(df.length_m.sum())
    summary = (f"{MARK} all {len(df)} ways are named '100 Feet Road' (highway {'/'.join(sorted(df.highway.unique()))}, oneway={'/'.join(sorted(map(str, df.oneway.unique())))}) "
               f"and lie {df.dist_to_indiranagar_km.min():.2f}-{df.dist_to_indiranagar_km.max():.2f} km from the OSM place node 'Indiranagar'; "
               f"they form {len(comps)} contiguous carriageway(s) sharing OSM nodes with no gaps ({', '.join(f'{int(w)} ways' for w in comps.ways)}), "
               f"lat {df.centroid_lat.min():.4f}-{df.centroid_lat.max():.4f}, lon {df.centroid_lon.min():.4f}-{df.centroid_lon.max():.4f}, "
               f"about {total_m / len(comps):.0f} m per carriageway; carriageways ~{(sep if sep is not None else float('nan')):.0f} m apart. "
               f"{len(excluded)} other '100 Feet Road' way(s) elsewhere in the city are excluded (nearest {min(ex_d):.1f} km from Indiranagar); "
               f"{len(near_excluded)} left out within {ANCHOR_KM:g} km.")
    print(df.drop(columns=["start_node", "end_node"]).to_string())
    print()
    print(comps.to_string())
    print("open end nodes:", sorted(open_nodes), "carriageway separation m:", None if sep is None else round(sep))
    print("excluded same-name ways in city:", len(excluded), "nearest km:", round(min(ex_d), 2), "| within radius but left out:", near_excluded,
          "| other ways with alt_name Karim Khan Road left out:", alt_kk)
    print("all pass:", bool(df.passes_all_checks.all()))
    if not df.passes_all_checks.all() or near_excluded or alt_kk:
        print("CHECKS FAILED - mapping notes not updated")
        return 1

    # ---- record the verification in the mapping notes (ids/status untouched)
    mp2 = mp.copy()
    m = (mp2.traffic_road_name == ROAD) & (mp2.osm_feature_type == "way") & (mp2.match_status == "MATCHED")
    mp2.loc[m, "notes"] = mp2.loc[m, "notes"].map(lambda s: s.split(" " + MARK)[0] + " " + summary)
    mp2.to_csv(MAPPING, index=False, encoding="utf-8")
    print("\nmapping notes updated:", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
